"""The ablation job's launch list (Dec 13, approved by Larris: "Do A", plus the opt-overlap arm the parent asked for).

Every entry is one kit `compare.py measure` launch of ced0053d at one point, with one switch off (an arm) or nothing
set (head). Point by point: head, the point's arms, head, so a stop anywhere keeps what finished. The first entry is a
discarded head warm-up at 1024x1 (the kit's own warm-up), which takes the container's cold compiles.
"""

from __future__ import annotations

# arm key -> (number in the writeup brief, what it measures, env, point, coupling note)
ARMS: dict[str, dict] = {
    "a01": {"n": 1, "what": "Mamba-2 kernels (Triton + Gluon)", "env": {"HALO_MAMBA2_KERNELS": "0"}, "point": "8192x1"},
    "a02": {"n": 2, "what": "Scan outputs kept for the recompute", "env": {"HALO_MAMBA2_SCAN_OUTPUT_REPLAY": "0"},
            "point": "8192x1"},
    "a03": {"n": 3, "what": "quack grouped GEMMs for the expert FFN", "env": {"HALO_EP_QUACK_EXPERT_FFN": "0"},
            "point": "8192x6",
            "coupled": "also turns off expert MXFP8 and the MXFP8 dispatch (both need the quack expert FFN)"},
    "a04": {"n": 4, "what": "Fused top-k router", "env": {"HALO_EP_ROUTER_FUSED_TOPK": "0"}, "point": "1024x1"},
    "a05": {"n": 5, "what": "Sync-free dispatch itself", "env": {"HALO_EP_SYNC_FREE_DISPATCH": "0"},
            "point": "4096x1",
            "coupled": "MoE blocks then cannot replay as CUDA graphs (their graphs need the device-side counts)"},
    "a06": {"n": 6, "what": "Expert FFN GEMMs in MXFP8", "env": {"HALO_EP_QUACK_EXPERT_FFN_MXFP8": "0"},
            "point": "32768x1",
            "coupled": "also turns off the forward and backward MXFP8 dispatch (they need MXFP8 experts)"},
    "a07": {"n": 7, "what": "Forward dispatch in MXFP8", "env": {"HALO_EP_MXFP8_DISPATCH": "0"}, "point": "32768x1",
            "coupled": "also turns off the backward MXFP8 dispatch (it follows the forward dispatch)"},
    "a08": {"n": 8, "what": "CUDA graphs (all block graphs off)",
            "env": {"HALO_CHECKPOINT_GRAPH_TOKENS": "0", "HALO_UNCHECKED_GRAPH_TOKENS": "0",
                    "HALO_EP_CHECKPOINT_GRAPHS": "0"},
            "point": "1024x1", "refuse": ["as CUDA graphs at hidden state"]},
    "a09": {"n": 9, "what": "Recompute plan (adaptive checkpointing)", "env": {"HALO_RECOMPUTE_PLAN": "0"},
            "point": "16384x3"},
    "a10": {"n": 10, "what": "LM head on labelled rows only", "env": {"HALO_FUSED_LOSS_SKIP_UNLABELLED": "0"},
            "point": "8192x6"},
    "a11": {"n": 11, "what": "FSDP2 forward prefetch (+ the optimizer overlap that needs it)",
            "env": {"HALO_FSDP_FORWARD_PREFETCH": "0"}, "point": "1024x1",
            "coupled": "also turns off HALO_FSDP_OPT_OVERLAP, which gathers the groups the prefetch queues"},
    "a12": {"n": 12, "what": "Optimizer-step all-gather overlap alone", "env": {"HALO_FSDP_OPT_OVERLAP": "0"},
            "point": "1024x1"},
}

POINT_ORDER = ["1024x1", "4096x1", "8192x1", "8192x6", "16384x3", "32768x1"]


def entries() -> list[str]:
    out = ["warm:1024x1"]
    for point in POINT_ORDER:
        out.append(f"head:{point}")
        out += [f"{key}:{point}" for key, arm in ARMS.items() if arm["point"] == point]
        out.append(f"head:{point}")
    return out


def env_of(kind: str) -> dict:
    return {} if kind in ("head", "warm") else dict(ARMS[kind]["env"])


# Minutes per launch from run2's measured times (first launch at a point, a later one), the job's first launch carrying
# the container's cold compiles. Arms that may run much slower get more.
FIRST = {"1024x1": 2.09, "4096x1": 2.30, "8192x1": 2.63, "8192x6": 2.35, "16384x3": 2.85, "32768x1": 2.34}
REPEAT = {"1024x1": 1.73, "4096x1": 1.88, "8192x1": 2.19, "8192x6": 2.23, "16384x3": 2.70, "32768x1": 2.05}
JOB_START = 3.5
SLOW_ARM_EXTRA = {"a01": 1.5, "a03": 0.8, "a08": 0.3, "a09": 0.5, "a06": 0.4}
RATE_PER_MIN = 158.18 / 146.2  # the final run's bill per function minute (8x B200, cpu=64)
COLD_START_MIN = 9.0


def minutes(entry_list: list[str]) -> list[float]:
    seen, out = set(), []
    for i, entry in enumerate(entry_list):
        kind, point = entry.split(":")
        m = (REPEAT if point in seen else FIRST)[point] + SLOW_ARM_EXTRA.get(kind, 0.0) + (JOB_START if i == 0 else 0)
        # an arm compiles its own variant kernels: priced as a first launch
        if kind.startswith("a"):
            m = max(m, FIRST[point] + SLOW_ARM_EXTRA.get(kind, 0.0))
        seen.add(point)
        out.append(round(m, 2))
    return out


def need_min(entry_list: list[str]) -> list[float]:
    return [round(m * 1.1 + 1.0, 2) for m in minutes(entry_list)]


if __name__ == "__main__":
    e = entries()
    m = minutes(e)
    for x, y in zip(e, m):
        print(f"{x:20s} {y:5.2f}")
    total = sum(m)
    print(f"{len(e)} launches, {total:.1f} function min, ~${total * RATE_PER_MIN:.0f} "
          f"(+10%: ${total * 1.1 * RATE_PER_MIN:.0f})")
