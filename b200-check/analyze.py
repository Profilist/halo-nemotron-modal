"""Analyse the Dec 10 check from a fetched results tree: per launch speed, memory and losses; per point the pairs
(clean vs ref, cramp0 vs clean, cmx8k vs clean); loss identity; kit loss checks against earlier base recordings; and
the normalised log lines (recompute plan, graphs, fallback summary, warnings) compared between arms.

  PYTHONPATH=<clean tree> python analyze.py <results dir> <bases dir> [--md out.md] [--json out.json]
"""

import argparse
import json
import re
import statistics
import sys
import types
from pathlib import Path

sys.modules["scripts.benchmarks.reference.rl_metrics"] = types.ModuleType("rl_metrics")
_l = types.ModuleType("launching")
_l.DOES_NOT_FIT = "does not fit"
sys.modules["scripts.benchmarks.reference.launching"] = _l
from scripts.benchmarks.reference.judging import (  # noqa: E402
    LOSS_BAND_FROM_STEP,
    LOSS_BAND_LATE_SPREADS,
    LOSS_MEAN_FLOOR,
    LOSS_SERIES_FLOOR,
    LOSS_SPREAD_FACTOR,
    _relative_band,
    check_loss_band,
    check_loss_mean,
    check_step1_loss,
)

PAIRS = [("clean", "ref"), ("cramp0", "clean"), ("cmx8k", "clean")]
ORDER = ["1024x1", "2048x1", "4096x1", "8192x1", "8192x6", "32768x1"]


def share(value, low, high):
    centre, half = (low + high) / 2, (high - low) / 2
    return abs(value - centre) / half if half else float("inf")


def loss_checks(run, base):
    s1 = check_step1_loss([r["losses"][0] for r in base], [run["losses"][0]])
    band = check_loss_band([r["losses"] for r in base], run["losses"], None)
    worst = 0.0
    for index in range(LOSS_BAND_FROM_STEP - 1, len(run["losses"])):
        values = [r["losses"][index] for r in base]
        first = index == LOSS_BAND_FROM_STEP - 1
        low, high = _relative_band(values, LOSS_SERIES_FLOOR, LOSS_SPREAD_FACTOR if first else LOSS_BAND_LATE_SPREADS)
        worst = max(worst, share(run["losses"][index], low, high))
    bmean = statistics.fmean(statistics.fmean(r["losses"][LOSS_BAND_FROM_STEP - 1:]) for r in base)
    hmean = statistics.fmean(run["losses"][LOSS_BAND_FROM_STEP - 1:])
    allowed = LOSS_MEAN_FLOOR * abs(bmean)
    return {"step1_used": share(run["losses"][0], *s1["band"]), "band_used": worst,
            "mean_used": abs(hmean - bmean) / allowed, "mean_rel": (hmean - bmean) / bmean,
            "pass": bool(s1["pass"] and band["pass"] and abs(hmean - bmean) <= allowed)}


_TS = re.compile(r"^\S+ \S+ - (INFO|WARNING|ERROR) - ")
_RANK = re.compile(r"\[rank\d+\]:?|on rank \d+")


def log_facts(launch_log: Path) -> dict:
    """Rank 0's (or rank-free) lines worth comparing, normalised: the recompute plan, graph lines, the fallback
    summary (with counts), warnings and errors, minus timestamps."""
    facts = {"plan": set(), "graphs": set(), "fallback_summary": set(), "warnings": set()}
    if not launch_log.exists():
        return {k: [] for k in facts}
    for raw in launch_log.read_text(errors="replace").splitlines():
        line = raw.split("] ", 1)[-1] if raw.startswith("[") else raw
        if re.search(r"on rank [1-7]\b", line):
            continue
        level = _TS.match(line)
        body = _TS.sub("", line).strip()
        if "Recompute plan" in body and "[halo-fallback]" not in body:
            facts["plan"].add(body)
        elif "[halo-fallback] summary" in body:
            facts["fallback_summary"].add(body.split("[halo-fallback] ", 1)[1])
        elif "checkpoint_graphs" in body or "CUDA graph" in body or "as CUDA graphs" in body:
            facts["graphs"].add(re.sub(r"\d+\.\d+ ?(s|ms)\b", "<t>", body))
        elif (level and level.group(1) in ("WARNING", "ERROR")) or "Warning" in body or "Traceback" in body:
            facts["warnings"].add(re.sub(r"\d+\.\d+", "<n>", _RANK.sub("", body))[:300])
    return {k: sorted(v) for k, v in facts.items()}


def load(results: Path):
    runs = {}
    for rec in sorted(results.glob("*_*_*/recording.json"), key=lambda p: int(p.parent.name.split("_")[0])):
        _, side, point = rec.parent.name.split("_", 2)
        run = json.loads(rec.read_text())
        window = run["step_times_s"][run.get("measured_from_step", 1) - 1:]
        fb = rec.parent / "fallback.json"
        fallback = json.loads(fb.read_text()) if fb.exists() else {}
        runs.setdefault((side, point), []).append({
            "dir": rec.parent.name, "rate": run["tokens_per_second_per_gpu"],
            "median_ms": statistics.median(window) * 1e3, "mean_ms": statistics.fmean(window) * 1e3,
            "losses": run["losses"], "grad_norms": run.get("grad_norms"),
            "peak_reserved": run.get("peak_mem_reserved_gib"), "peak_alloc": run.get("peak_mem_allocated_gib"),
            "ttfs": run.get("time_to_first_step_s"),
            "fallback_kinds": fallback.get("kinds"), "unexpected": fallback.get("unexpected_kinds") or [],
            "summary_found": fallback.get("summary") is not None,
            "logs": log_facts(rec.parent / "launch.log"),
        })
    return runs


def bases(dirs):
    out = {}
    for rec in Path(dirs).glob("*/recording.json"):
        point = re.findall(r"\d+x\d+", rec.parent.name)[-1]
        out.setdefault(point, []).append(json.loads(rec.read_text()))
    return out


def spread(values):
    return (max(values) - min(values)) / statistics.fmean(values) if len(values) > 1 else None


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i + 1
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def max_rel(a, b):
    return max(abs(x - y) / abs(y) for x, y in zip(a, b))


def summarize(results: Path, base_dir: str) -> dict:
    runs = load(results)
    base = bases(base_dir)
    sides = []
    for (side, point), launches in sorted(runs.items(), key=lambda kv: (ORDER.index(kv[0][1]), kv[0][0])):
        row = {"side": side, "point": point, "n": len(launches), "dirs": [l["dir"] for l in launches],
               "median_ms": [round(l["median_ms"], 2) for l in launches],
               "median_ms_med": statistics.median(l["median_ms"] for l in launches),
               "mean_ms": statistics.fmean(l["mean_ms"] for l in launches),
               "rate": statistics.fmean(l["rate"] for l in launches), "rate_spread": spread([l["rate"] for l in launches]),
               "ms_spread": spread([l["median_ms"] for l in launches]),
               "peak_reserved": sorted({l["peak_reserved"] for l in launches}),
               "peak_alloc": sorted({round(l["peak_alloc"], 3) for l in launches}),
               "unexpected": sorted({k for l in launches for k in l["unexpected"]}),
               "summary_found": all(l["summary_found"] for l in launches),
               "self_identical": (all(l["losses"] == launches[0]["losses"] for l in launches) if len(launches) > 1 else None),
               "self_max_rel": max(max_rel(l["losses"], launches[0]["losses"]) for l in launches) if len(launches) > 1 else None}
        if base.get(point):
            checks = [loss_checks(l, base[point]) for l in launches]
            row["kit"] = {"bases": len(base[point]), "pass": all(c["pass"] for c in checks),
                          **{k: max(c[k] for c in checks) for k in ("step1_used", "band_used", "mean_used")},
                          "mean_rel": statistics.fmean(c["mean_rel"] for c in checks)}
            n = min(len(launches), len(base[point]))
            if n >= 3:
                kit = check_loss_mean([r["losses"] for r in base[point][:n]], [l["losses"] for l in launches[:n]])
                row["kit"]["loss_mean"] = {"n": n, "pass": kit["pass"]}
        sides.append(row)
    pairs = []
    for arm, ref in PAIRS:
        for point in ORDER:
            a, b = runs.get((arm, point)), runs.get((ref, point))
            if not a or not b:
                continue
            am, bm = statistics.median(l["median_ms"] for l in a), statistics.median(l["median_ms"] for l in b)
            ar, br = statistics.fmean(l["rate"] for l in a), statistics.fmean(l["rate"] for l in b)
            # Paired by round (launch k of each side ran back to back).
            rounds = [y["median_ms"] / x["median_ms"] - 1 for x, y in zip(a, b)]
            identical = [x["losses"] == y["losses"] for x in a for y in b]
            logs = {}
            for key in ("plan", "graphs", "fallback_summary", "warnings"):
                sa = set().union(*(set(l["logs"][key]) for l in a))
                sb = set().union(*(set(l["logs"][key]) for l in b))
                if sa != sb:
                    logs[key] = {"only_" + arm: sorted(sa - sb), "only_" + ref: sorted(sb - sa)}
            kinds_a = [l["fallback_kinds"] for l in a]
            kinds_b = [l["fallback_kinds"] for l in b]
            pairs.append({
                "arm": arm, "ref": ref, "point": point, "n": len(a), "ref_n": len(b),
                "speedup_median_ms": bm / am - 1, "speedup_rate": ar / br - 1, "per_round": rounds,
                "arm_ms_spread": spread([l["median_ms"] for l in a]), "ref_ms_spread": spread([l["median_ms"] for l in b]),
                "losses_identical_all": all(identical), "losses_identical_any": any(identical),
                "first_diff_step": first_diff(a[0]["losses"], b[0]["losses"]),
                "max_rel_loss_diff": max(max_rel(x["losses"], y["losses"]) for x in a for y in b),
                "mean_loss_rel": statistics.fmean(statistics.fmean(x["losses"][1:]) for x in a)
                / statistics.fmean(statistics.fmean(y["losses"][1:]) for y in b) - 1,
                "grad_norms_identical": all(x["grad_norms"] == y["grad_norms"] for x in a for y in b),
                "peak_reserved": (sorted({l["peak_reserved"] for l in a}), sorted({l["peak_reserved"] for l in b})),
                "peak_alloc": (sorted({round(l["peak_alloc"], 3) for l in a}), sorted({round(l["peak_alloc"], 3) for l in b})),
                "fallback_kinds_equal": all(k == kinds_b[0] for k in kinds_a + kinds_b),
                "log_differences": logs,
            })
    return {"sides": sides, "pairs": pairs}


def pct(x, d=2):
    return "-" if x is None else f"{x * 100:+.{d}f}%"


def markdown(s):
    out = ["## Per side", "", "| point | side | n | median step ms (per launch) | tok/s/GPU | spread | peak reserved GiB | "
           "losses identical across own launches | kit vs base (step1/band/mean used, mean rel) | flags |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["sides"]:
        kit = r.get("kit")
        kit_s = (f"{'pass' if kit['pass'] else 'FAIL'} {kit['step1_used']:.2f}/{kit['band_used']:.2f}/{kit['mean_used']:.2f}, "
                 f"{pct(kit['mean_rel'], 3)} ({kit['bases']} bases)") if kit else "-"
        ident = "-" if r["self_identical"] is None else ("yes" if r["self_identical"] else f"no (max rel {r['self_max_rel']:.2e})")
        flags = ", ".join(r["unexpected"]) + ("" if r["summary_found"] else " no train-end summary")
        out.append(f"| {r['point']} | {r['side']} | {r['n']} | {', '.join(f'{m:.1f}' for m in r['median_ms'])} | "
                   f"{r['rate']:.0f} | {pct(r['ms_spread'], 1)} | {r['peak_reserved']} | {ident} | {kit_s} | {flags} |")
    out += ["", "## Pairs (arm faster than ref by, from median step ms; per round)", "",
            "| arm vs ref | point | n/n | speedup (median ms) | (tok/s) | per round | spreads arm/ref | losses identical | "
            "first diff step | max rel loss diff | mean loss rel | peak reserved arm / ref | fallback kinds equal | log diffs |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in s["pairs"]:
        ident = "all" if p["losses_identical_all"] else ("some" if p["losses_identical_any"] else "none")
        out.append(f"| {p['arm']} vs {p['ref']} | {p['point']} | {p['n']}/{p['ref_n']} | {pct(p['speedup_median_ms'])} | "
                   f"{pct(p['speedup_rate'])} | {', '.join(pct(x, 1) for x in p['per_round'])} | "
                   f"{pct(p['arm_ms_spread'], 1)}/{pct(p['ref_ms_spread'], 1)} | {ident} | {p['first_diff_step']} | "
                   f"{p['max_rel_loss_diff']:.2e} | {pct(p['mean_loss_rel'], 3)} | {p['peak_reserved'][0]} / {p['peak_reserved'][1]} | "
                   f"{p['fallback_kinds_equal']} | {', '.join(p['log_differences']) or 'none'} |")
    diffs = [p for p in s["pairs"] if p["log_differences"]]
    if diffs:
        out += ["", "## Log differences", ""]
        for p in diffs:
            out.append(f"### {p['arm']} vs {p['ref']} at {p['point']}")
            for key, d in p["log_differences"].items():
                for side, lines in d.items():
                    for line in lines[:8]:
                        out.append(f"- {key}, {side}: `{line[:260]}`")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("bases")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    s = summarize(Path(a.results), a.bases)
    text = markdown(s)
    print(text)
    if a.md:
        Path(a.md).write_text(text)
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1, default=list))
