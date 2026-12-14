"""run2's analysis: speed against the head and the base in the same job, and the kit's loss checks against base
recordings (this job's and the earlier jobs', whose losses are host-independent), for every side and point.

  python compare_run2.py <results dir> [--md out.md] [--json out.json] [--base-dir DIR ...]

Run in the image with the head tree on PYTHONPATH (the checks are scripts/benchmarks/reference/judging.py's):
- step 1 within the base band (1% floor), each step from 2 within the base band (5% floor), the mean from step 2
  within 0.5% of the base's; each as the share of its margin used, worst over a side's launches;
- with 3 or more launches a side and as many base recordings, the kit's own check_loss_mean (k standard errors);
- speed: a side's mean tok/s/GPU against the head's mean at that point in this job, with each side's spread
  (max - min over mean), and the head's against the base's (the speedup; their geomean over the points with both).
A launch's expect.json (a knob's log line missing, or a refusal logged) is flagged beside it.
"""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from scripts.benchmarks.reference.judging import (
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

EARLIER_BASES = ["/mnt/halo/results/check/c2aaa54e", "/mnt/halo/results/check11/run1",
                 "/mnt/halo/results/check11/run2", "/mnt/halo/results/next8/run1",
                 "/mnt/halo/results/run2/b"]  # fmt: skip
# Comparisons besides each arm against the head: the connections with lazy on, the dispatch half of expert MXFP8
# against the sync-free budget it needs, and the connections' effect with and without lazy.
PAIRS = [("lazycdmc32", "lazy"), ("mx2kd8k", "sf4k"), ("lazycdmc32", "cdmc32"), ("candramp0", "cand"),
         ("candagree0", "cand"), ("candvpe4k", "cand"), ("candvpe16k", "cand"), ("candflce0", "cand")]
POINT_ORDER = ["1024x1", "2048x1", "4096x1", "8192x1", "16384x1", "32768x1",
               "1024x32", "2048x20", "4096x11", "8192x6", "16384x3"]  # fmt: skip


def share(value: float, low: float, high: float) -> float:
    centre, half = (low + high) / 2, (high - low) / 2
    return abs(value - centre) / half if half else float("inf")


def load(results: Path) -> tuple[dict, dict]:
    runs: dict[tuple[str, str], list[dict]] = {}
    flags: dict[tuple[str, str], list[str]] = {}
    for rec in sorted(results.glob("*_*_*/recording.json"), key=lambda p: int(p.parent.name.split("_")[0])):
        _, side, point = rec.parent.name.split("_", 2)
        runs.setdefault((side, point), []).append(json.loads(rec.read_text()))
        fallback = rec.parent / "fallback.json"
        if fallback.exists():
            f = json.loads(fallback.read_text())
            if f.get("unexpected"):
                flags.setdefault((side, point), []).append(f"{rec.parent.name}: UNEXPECTED fallback {f['unexpected_kinds']}")
        expect = rec.parent / "expect.json"
        if expect.exists():
            e = json.loads(expect.read_text())
            if not e.get("ok", True):
                flags.setdefault((side, point), []).append(f"{rec.parent.name}: missing {e['missing']} refused {e['refused']}")
    return runs, flags


def base_losses(results: Path, runs: dict, dirs: list[str]) -> dict[str, list[dict]]:
    bases = {point: list(r) for (side, point), r in runs.items() if side == "base"}
    for d in map(Path, dirs):
        if not d.exists() or d.resolve() == results.resolve():
            continue
        for rec in sorted(d.glob("**/recording.json")):
            name = rec.parent.name
            if "base" not in name or "warm-up" in name:
                continue
            found = re.findall(r"\d+x\d+", str(rec.parent.relative_to(d)))
            if found:
                bases.setdefault(found[-1], []).append(json.loads(rec.read_text()))
    return bases


def loss_checks(run: dict, base: list[dict]) -> dict:
    b1 = [r["losses"][0] for r in base]
    s1 = check_step1_loss(b1, [run["losses"][0]])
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
    return {"step1_used": share(run["losses"][0], *s1["band"]), "step1_pass": s1["pass"],
            "band_used": worst, "band_pass": band["pass"],
            "mean_used": abs(hmean - bmean) / allowed, "mean_rel": (hmean - bmean) / bmean,
            "mean_pass": abs(hmean - bmean) <= allowed}


def summarize(results: Path, base_dirs: list[str]) -> dict:
    runs, flags = load(results)
    bases = base_losses(results, runs, base_dirs)
    rows = []
    for (side, point), launches in runs.items():
        speeds = [r["tokens_per_second_per_gpu"] for r in launches]
        mean = statistics.fmean(speeds)
        row = {"side": side, "point": point, "n": len(speeds), "tok_s_gpu": mean,
               "spread": (max(speeds) - min(speeds)) / mean if len(speeds) > 1 else None,
               "peak_reserved": max(r.get("peak_mem_reserved_gib") or 0 for r in launches),
               "flags": flags.get((side, point), [])}
        head = runs.get(("head", point))
        if side != "head" and head:
            hs = [r["tokens_per_second_per_gpu"] for r in head]
            row["head_n"] = len(hs)
            row["head_spread"] = (max(hs) - min(hs)) / statistics.fmean(hs) if len(hs) > 1 else None
            row["vs_head"] = mean / statistics.fmean(hs) - 1
        if side not in ("head", "base") and ("base", point) in runs:
            row["vs_base"] = mean / statistics.fmean(r["tokens_per_second_per_gpu"] for r in runs[("base", point)])
        if side == "head" and ("base", point) in runs:
            row["base_tok_s_gpu"] = statistics.fmean(r["tokens_per_second_per_gpu"] for r in runs[("base", point)])
            row["speedup"] = mean / row["base_tok_s_gpu"]
        base = bases.get(point)
        if side != "base" and base:
            checks = [loss_checks(r, base) for r in launches]
            row["base_recordings"] = len(base)
            row["loss"] = {key: max(c[key] for c in checks) for key in ("step1_used", "band_used", "mean_used")}
            row["loss"]["mean_rel"] = statistics.fmean(c["mean_rel"] for c in checks)
            row["loss"]["pass"] = all(c["step1_pass"] and c["band_pass"] and c["mean_pass"] for c in checks)
            n = min(len(launches), len(base))
            if n >= 3:
                kit = check_loss_mean([r["losses"] for r in base[:n]], [r["losses"] for r in launches[:n]])
                row["kit_mean"] = {"n": n, "pass": kit["pass"], "allowed": kit["allowed"],
                                   "diff": kit["head_mean"] - kit["base_mean"]}
        rows.append(row)
    order = {p: i for i, p in enumerate(POINT_ORDER)}
    rows.sort(key=lambda r: (r["side"] not in ("head", "base"), r["side"] != "head", order.get(r["point"], 99), r["side"]))
    speedups = [r["speedup"] for r in rows if "speedup" in r]
    cand = [r["vs_base"] for r in rows if r["side"] == "cand" and "vs_base" in r]
    pairs = []
    for arm, ref in PAIRS:
        for (side, point), launches in runs.items():
            if side == arm and (ref, point) in runs:
                a = statistics.fmean(r["tokens_per_second_per_gpu"] for r in launches)
                b = statistics.fmean(r["tokens_per_second_per_gpu"] for r in runs[(ref, point)])
                pairs.append({"arm": arm, "ref": ref, "point": point, "n": len(launches),
                              "ref_n": len(runs[(ref, point)]), "vs_ref": a / b - 1})
    return {"rows": rows, "pairs": pairs,
            "cand_geomean": math.exp(statistics.fmean(map(math.log, cand))) if cand else None, "cand_points": len(cand), "geomean_speedup": math.exp(statistics.fmean(map(math.log, speedups))) if speedups else None,
            "points_with_speedup": len(speedups)}


def _pct(x, digits=2):
    return "" if x is None else f"{x * 100:+.{digits}f}%"


def markdown(summary: dict) -> str:
    rows = summary["rows"]
    out = ["## Head against base (same job)", "",
           "| point | head tok/s/GPU (n) | base (n) | speedup | step 1 used | band worst | mean used | loss | flags |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["side"] != "head":
            continue
        loss = r.get("loss", {})
        base = f"{r['base_tok_s_gpu']:.0f} | {r['speedup']:.3f}" if "speedup" in r else "- | -"
        used = (f"{loss['step1_used']:.2f} | {loss['band_used']:.2f} | {loss['mean_used']:.2f} | "
                f"{'pass' if loss['pass'] else 'FAIL'} ({r['base_recordings']} base)") if loss else "- | - | - | -"
        out.append(f"| {r['point']} | {r['tok_s_gpu']:.0f} ({r['n']}) | {base} | {used} | {'; '.join(r['flags'])} |")
    if summary["geomean_speedup"]:
        out += ["", f"Geomean speedup over {summary['points_with_speedup']} points: {summary['geomean_speedup']:.3f}"]
    cand = [r for r in rows if r["side"] == "cand"]
    if cand:
        out += ["", "## Candidate against base and head (same job)", "",
                "| point | cand tok/s/GPU (n) | vs base | vs head (head n) | step 1 / band / mean used (worst) | mean vs base | kit mean (n) | flags |",
                "|---|---|---|---|---|---|---|---|"]
        for r in cand:
            loss = r.get("loss", {})
            kit = r.get("kit_mean")
            out.append(
                f"| {r['point']} | {r['tok_s_gpu']:.0f} ({r['n']}) | "
                + (f"{r['vs_base']:.3f}" if "vs_base" in r else "-") + f" | {_pct(r.get('vs_head'))} ({r.get('head_n', 0)}) | "
                + (f"{loss['step1_used']:.2f} / {loss['band_used']:.2f} / {loss['mean_used']:.2f}"
                   f"{'' if loss['pass'] else ' FAIL'}" if loss else "-")
                + f" | {_pct(loss.get('mean_rel'), 3)} | "
                + (f"{'pass' if kit['pass'] else 'FAIL'} ({kit['n']}; allowed {kit['allowed']:.5f}, diff {kit['diff']:+.5f})" if kit else "-")
                + f" | {'; '.join(r['flags']) or ''} |")
        if summary.get("cand_geomean"):
            out += ["", f"Candidate geomean speedup over {summary['cand_points']} points: {summary['cand_geomean']:.3f}"]
    out += ["", "## Arms against the head (same job)", "",
            "| side | point | n | tok/s/GPU | vs head (head n) | spreads arm / head | step 1 / band / mean used | "
            "mean vs base | kit mean (n) | flags |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["side"] in ("head", "base"):
            continue
        loss = r.get("loss", {})
        kit = r.get("kit_mean")
        out.append(
            f"| {r['side']} | {r['point']} | {r['n']} | {r['tok_s_gpu']:.0f} | {_pct(r.get('vs_head'))} "
            f"({r.get('head_n', 0)}) | {_pct(r.get('spread'), 1)} / {_pct(r.get('head_spread'), 1)} | "
            + (f"{loss['step1_used']:.2f} / {loss['band_used']:.2f} / {loss['mean_used']:.2f}"
               f"{'' if loss['pass'] else ' FAIL'}" if loss else "-")
            + f" | {_pct(loss.get('mean_rel'), 3)} | "
            + (f"{'pass' if kit['pass'] else 'FAIL'} ({kit['n']})" if kit else "-")
            + f" | {'; '.join(r['flags']) or ''} |")
    if summary.get("pairs"):
        out += ["", "## Other pairs (same job)", "", "| arm | against | point | n / n | vs |", "|---|---|---|---|---|"]
        for p in summary["pairs"]:
            out.append(f"| {p['arm']} | {p['ref']} | {p['point']} | {p['n']} / {p['ref_n']} | {_pct(p['vs_ref'])} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("--md")
    parser.add_argument("--json")
    parser.add_argument("--base-dir", action="append", default=None)
    args = parser.parse_args()
    summary = summarize(Path(args.results), args.base_dir if args.base_dir is not None else EARLIER_BASES)
    text = markdown(summary)
    print(text)
    if args.md:
        Path(args.md).write_text(text)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1))
