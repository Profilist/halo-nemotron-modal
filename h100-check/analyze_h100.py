"""Analyse the H100 check from a fetched results dir: per point base and head step times, tokens/s/GPU, speedup, peak
memory, the kit's loss checks with this job's one base launch (step-1 band, per-step band, and the mean shift against
the 0.5% floor, as n=1 can't run check_loss_mean's standard-error test), batch digests, and the head's fallback and
grep lines.

  PYTHONPATH=<head tree> python analyze_h100.py <results dir> --md out.md --json out.json
"""

import argparse
import json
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
    check_step1_loss,
    compare_digests,
)

GIB80 = 80.0  # H100 80 GB is 79.6 GiB usable (81559 MiB)
DEC8 = {"8192x1": 63.0, "1024x16": 61.1}


def share(value, low, high):
    centre, half = (low + high) / 2, (high - low) / 2
    return abs(value - centre) / half if half else float("inf")


def loss_checks(run, base):
    s1 = check_step1_loss([base["losses"][0]], [run["losses"][0]])
    band = check_loss_band([base["losses"]], run["losses"], None)
    worst = 0.0
    for index in range(LOSS_BAND_FROM_STEP - 1, len(run["losses"])):
        first = index == LOSS_BAND_FROM_STEP - 1
        low, high = _relative_band([base["losses"][index]], LOSS_SERIES_FLOOR,
                                   LOSS_SPREAD_FACTOR if first else LOSS_BAND_LATE_SPREADS)
        worst = max(worst, share(run["losses"][index], low, high))
    bmean = statistics.fmean(base["losses"][LOSS_BAND_FROM_STEP - 1:])
    hmean = statistics.fmean(run["losses"][LOSS_BAND_FROM_STEP - 1:])
    allowed = LOSS_MEAN_FLOOR * abs(bmean)
    digests = None
    if base.get("batch_digests") and run.get("batch_digests"):
        problems = list(compare_digests(base["batch_digests"], run["batch_digests"]))
        digests = {"pass": not problems, "problems": problems[:5]}
    return {"step1_pass": s1["pass"], "step1_used": share(run["losses"][0], *s1["band"]),
            "band_pass": band["pass"], "band_used": worst, "band_outside": band.get("outside", [])[:5],
            "mean_rel": (hmean - bmean) / bmean, "mean_used": abs(hmean - bmean) / allowed,
            "mean_pass": abs(hmean - bmean) <= allowed, "digests": digests}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--md")
    ap.add_argument("--json")
    args = ap.parse_args()
    root = Path(args.results)
    lines = [json.loads(x) for x in (root / "summary.jsonl").read_text().splitlines()] if (root / "summary.jsonl").exists() else []
    launches = {}
    for line in lines:
        kind, point = line["entry"].split(":")
        d = root / line["dir"]
        rec = json.loads((d / "recording.json").read_text()) if (d / "recording.json").exists() else None
        launches[(kind, point)] = {"line": line, "rec": rec, "dir": d}
    points = []
    for line in lines:
        p = line["entry"].split(":")[1]
        if p not in points:
            points.append(p)
    out = {"points": {}}
    md = ["| point | base median / mean ms | head median / mean ms | head 1st measured ms | base tok/s/GPU | head tok/s/GPU | speedup (median) | base peak alloc / reserved GiB | head peak alloc / reserved GiB | head smi max MiB | head rc |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    checks_md = ["| point | step-1 (used) | per-step band (worst used) | mean shift (used of 0.5%) | batch digests |", "|---|---|---|---|---|"]
    for p in points:
        b, h = launches.get(("base", p)), launches.get(("head", p))
        row = {}
        def g(x, k):
            return x["line"].get(k) if x else None
        bl, hl = (b or {}).get("line", {}), (h or {}).get("line", {})
        sp = (bl.get("median_step_ms") / hl.get("median_step_ms")) if bl.get("median_step_ms") and hl.get("median_step_ms") else None
        row.update(base=bl, head=hl, speedup=sp)
        md.append(f"| {p} | {g(b,'median_step_ms')} / {g(b,'mean_step_ms')} | {g(h,'median_step_ms')} / {g(h,'mean_step_ms')} | "
                  f"{g(h,'first_measured_step_ms')} | {g(b,'tok_s_gpu')} | {g(h,'tok_s_gpu')} | {f'{sp:.2f}x' if sp else '-'} | "
                  f"{g(b,'peak_allocated')} / {g(b,'peak_reserved')} | {g(h,'peak_allocated')} / {g(h,'peak_reserved')} | "
                  f"{(hl.get('smi') or {}).get('max_used_mib')} | {hl.get('rc', '-')} |")
        if b and h and b["rec"] and h["rec"]:
            c = loss_checks(h["rec"], b["rec"])
            row["checks"] = c
            dg = "-" if c["digests"] is None else ("pass" if c["digests"]["pass"] else f"FAIL {c['digests']['problems']}")
            checks_md.append(f"| {p} | {'pass' if c['step1_pass'] else 'FAIL'} ({c['step1_used']:.2f}) | "
                             f"{'pass' if c['band_pass'] else 'FAIL'} ({c['band_used']:.2f}) | "
                             f"{'pass' if c['mean_pass'] else 'FAIL'} ({c['mean_rel']:+.3%}, {c['mean_used']:.2f}) | {dg} |")
        out["points"][p] = row
    fb_md = []
    for (kind, p), x in launches.items():
        if kind != "head":
            continue
        fb = json.loads((x["dir"] / "fallback.json").read_text()) if (x["dir"] / "fallback.json").exists() else {}
        gr = json.loads((x["dir"] / "greps.json").read_text()) if (x["dir"] / "greps.json").exists() else {}
        fb_md.append(f"**{p}**: fallback kinds {fb.get('kinds')}; UNEXPECTED {fb.get('unexpected_kinds')}; "
                     f"summary found {fb.get('summary') is not None}; greps " +
                     json.dumps({k: v['count'] for k, v in gr.items()}))
    text = "\n".join(md) + "\n\n" + "\n".join(checks_md) + "\n\n" + "\n\n".join(fb_md) + "\n"
    print(text)
    if args.md:
        Path(args.md).write_text(text)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
