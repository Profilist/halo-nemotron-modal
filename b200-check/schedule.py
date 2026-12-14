"""The Dec 10 B200 check before the freeze: sides, launch order and price, shared by check_modal.py and launch.py.

Trees (trees.json): "code" = cleanup/merged 7b9fbb11 (cleaned), "ref" = submit/prep 2ffdad7c run with
HALO_FLCE_MXFP8=0 HALO_EP_CPU_AGREE=0, which should run exactly what cleaned runs by default.

Minutes are run3's measured per-launch minutes (results/run2/r3/summary.jsonl, second attempt, candidate launches),
the bill per function minute run3's own (~$286 over 106 + 156 = 262 function minutes = $1.09).
"""

from __future__ import annotations

POINTS = ("1024x1", "2048x1", "4096x1", "8192x1", "8192x6", "32768x1")

SIDES: dict[str, dict] = {
    "clean": {"tree": "code", "env": {}},
    "ref": {"tree": "ref", "env": {"HALO_FLCE_MXFP8": "0", "HALO_EP_CPU_AGREE": "0"}},
    "cramp0": {"tree": "code", "env": {"HALO_FSDP_SHORT_FORWARD_UNIT_RAMP": "0"}},
    "cmx8k": {"tree": "code", "env": {"HALO_DENSE_MXFP8_MIN_TOKENS": "8192"}},
}
PROBES: dict = {}

# run3's repeat minutes per point (candidate launches), and the extra for a tree's first launch at a point.
REPEAT_MIN = {"1024x1": 1.81, "2048x1": 1.89, "4096x1": 2.00, "8192x1": 2.36, "8192x6": 2.23, "32768x1": 2.15}
TREE_FIRST_EXTRA = 0.25
JOB_START_MIN = 3.0  # run3's first launch carried ~3 minutes of cold caches (base 5.34 against ~2.4)
RATE_PER_MIN = 286.0 / 262.0
GPU_RATE_PER_MIN = 1.083  # for the function timeout from a cap
COLD_START_MIN = (6.0, 9.0)


def parse(entry: str) -> tuple[str, str]:
    kind, point = entry.split(":")
    return kind, point


def minutes(entries: list[str]) -> list[float]:
    seen: set[tuple[str, str]] = set()
    out = []
    for index, entry in enumerate(entries):
        kind, point = parse(entry)
        tree = SIDES[kind]["tree"]
        m = REPEAT_MIN[point] + (TREE_FIRST_EXTRA if (tree, point) not in seen else 0.0)
        seen.add((tree, point))
        if index == 0:
            m += JOB_START_MIN
        out.append(round(m, 2))
    return out


def need_min(entries: list[str]) -> dict[int, float]:
    return {i: round(m * 1.1, 2) for i, m in enumerate(minutes(entries))}


def plan(optional: bool = False) -> list[str]:
    """Interleaved per point, highest priority first: 1024x1 and 4096x1 carry items 2-4 together, then item 2's
    batch-max and long points, then item 3's 2048x1, then (optional) 8192x1."""
    out: list[str] = []
    for _ in range(2):
        out += ["ref:1024x1", "clean:1024x1", "cramp0:1024x1"]
    for _ in range(2):
        out += ["ref:4096x1", "clean:4096x1", "cramp0:4096x1", "cmx8k:4096x1"]
    out += ["ref:8192x6", "clean:8192x6", "ref:32768x1", "clean:32768x1"]
    for _ in range(2):
        out += ["clean:2048x1", "cramp0:2048x1"]
    if optional:
        for _ in range(2):
            out += ["clean:8192x1", "cramp0:8192x1"]
    return out


def price(entries: list[str]) -> dict:
    total = sum(minutes(entries))
    return {"launches": len(entries), "function_min": round(total, 1), "bill_usd": round(total * RATE_PER_MIN, 2),
            "wall_min": (round(total + COLD_START_MIN[0]), round(total + COLD_START_MIN[1])),
            "cap_usd": int((1.1 * total + COLD_START_MIN[1]) * GPU_RATE_PER_MIN) + 1}


if __name__ == "__main__":
    for opt in (False, True):
        e = plan(opt)
        print("optional" if opt else "core", price(e))
