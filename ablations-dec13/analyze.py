"""python analyze.py <results dir>: the ablation tables (tables.md, results.json in that dir).

Run in the image with ced0053d on PYTHONPATH: loss checks are scripts/benchmarks/reference/judging.py's, against base
recordings of the final run (/mnt/halo/results/final/ced0053d-pv1) and run2 (/mnt/halo/results/run2/b), whose losses
don't depend on the host (same base commit db5cca3f, same row and data).
"""

import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/job")
import plan  # noqa: E402
from scripts.benchmarks.reference.judging import (  # noqa: E402
    LOSS_BAND_FROM_STEP,
    LOSS_BAND_LATE_SPREADS,
    LOSS_MEAN_FLOOR,
    LOSS_SERIES_FLOOR,
    LOSS_SPREAD_FACTOR,
    _relative_band,
    check_loss_band,
    check_step1_loss,
)

BASE_DIRS = ["/mnt/halo/results/final/ced0053d-pv1", "/mnt/halo/results/run2/b"]


def share(value, low, high):
    centre, half = (low + high) / 2, (high - low) / 2
    return abs(value - centre) / half if half else float("inf")


def base_losses() -> dict[str, list[dict]]:
    bases: dict[str, list[dict]] = {}
    for d in map(Path, BASE_DIRS):
        for rec in sorted(d.glob("**/recording.json")):
            rel = str(rec.parent.relative_to(d))
            if "base" not in rec.parent.name or "warm-up" in rel or "max-batch" in rel:
                continue
            found = re.findall(r"\d+x\d+", rel)
            if found:
                bases.setdefault(found[-1], []).append(json.loads(rec.read_text()))
    return bases


def loss_checks(run: dict, base: list[dict]) -> dict:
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
    finite = all(x == x and abs(x) != float("inf") for x in run["losses"])
    return {"n_base": len(base), "finite": finite, "step1_used": share(run["losses"][0], *s1["band"]),
            "step1_pass": s1["pass"], "band_used": worst, "band_pass": band["pass"],
            "mean_used": abs(hmean - bmean) / allowed, "mean_rel": (hmean - bmean) / bmean,
            "mean_pass": abs(hmean - bmean) <= allowed}


def main(results: Path) -> None:
    lines = [json.loads(x) for x in (results / "summary.jsonl").read_text().splitlines()]
    good = {}  # entry dir (without ~retry) -> line of its successful try
    tries: dict[str, list[dict]] = {}
    for line in lines:
        key = line["dir"].split("~")[0]
        tries.setdefault(key, []).append(line)
        if line.get("rc") == 0 and line.get("tok_s_gpu"):
            good[key] = line
    bases = base_losses()
    rows = {}
    for key, line in good.items():
        index, kind, point = key.split("_", 2)
        rec = json.loads((results / line["dir"] / "recording.json").read_text())
        rows[key] = {**line, "kind": kind, "point": point, "index": int(index),
                     "loss": loss_checks(rec, bases.get(point, [])) if bases.get(point) else None}
    heads = {}
    for key, r in sorted(rows.items(), key=lambda kv: kv[1]["index"]):
        if r["kind"] == "head":
            heads.setdefault(r["point"], []).append(r)
    out = {"points": {}, "arms": {}, "extra": {}, "launches": rows,
           "failed": {k: v for k, v in tries.items() if k not in good}}
    md = ["## Head launches per point", "", "| point | head 1 tok/s/GPU (step ms) | head 2 tok/s/GPU (step ms) | mean | spread |",
          "|---|---|---|---|---|"]
    for point in plan.POINT_ORDER:
        h = heads.get(point, [])
        if not h:
            md.append(f"| {point} | - | - | - | - |")
            continue
        mean = statistics.fmean(x["tok_s_gpu"] for x in h)
        spread = (h[-1]["tok_s_gpu"] - h[0]["tok_s_gpu"]) / mean if len(h) > 1 else None
        out["points"][point] = {"heads": [x["tok_s_gpu"] for x in h], "step_ms": [x["step_ms"] for x in h],
                                "mean": mean, "spread": spread}
        cells = [f"{x['tok_s_gpu']:.0f} ({x['step_ms']:.1f})" for x in h] + ["-"] * (2 - len(h))
        md.append(f"| {point} | {cells[0]} | {cells[1]} | {mean:.0f} | "
                  f"{'-' if spread is None else f'{spread * 100:+.2f}%'} |")
    md += ["", "## Arms against the mean of the point's two heads", "",
           "| # | piece | env | point | arm step ms | arm tok/s/GPU | heads tok/s/GPU | delta (off vs on) | gain from on | "
           "step1 / band / mean used | loss | fallback kinds (UNEXPECTED) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for akey, arm in plan.ARMS.items():
        r = next((x for x in rows.values() if x["kind"] == akey), None)
        env = " ".join(f"{k}={v}" for k, v in arm["env"].items())
        if r is None:
            md.append(f"| {arm['n']} | {arm['what']} | `{env}` | {arm['point']} | no result | | | | | | | |")
            continue
        p = out["points"].get(arm["point"])
        delta = r["tok_s_gpu"] / p["mean"] - 1 if p else None
        gain = 1 / (1 + delta) - 1 if delta is not None else None
        loss = r["loss"]
        loss_ok = loss and loss["finite"] and loss["step1_pass"] and loss["band_pass"] and loss["mean_pass"]
        unexpected = r["fallback"].get("unexpected_kinds") or []
        out["arms"][akey] = {**{k: arm[k] for k in ("n", "what", "point")}, "env": arm["env"],
                             "step_ms": r["step_ms"], "tok_s_gpu": r["tok_s_gpu"],
                             "heads": p["heads"] if p else None, "delta": delta, "gain": gain, "loss": loss,
                             "fallback_kinds": r["fallback"].get("kinds"), "unexpected": unexpected,
                             "coupled": arm.get("coupled"), "expect": r.get("expect")}
        heads_txt = " / ".join(f"{x:.0f}" for x in p["heads"]) if p else "-"
        loss_txt = (f"{loss['step1_used']:.2f} / {loss['band_used']:.2f} / {loss['mean_used']:.2f} "
                    f"({loss['mean_rel'] * 100:+.3f}%)") if loss else "-"
        md.append(f"| {arm['n']} | {arm['what']} | `{env}` | {arm['point']} | {r['step_ms']:.1f} | "
                  f"{r['tok_s_gpu']:.0f} | {heads_txt} | {'-' if delta is None else f'{delta * 100:+.2f}%'} | "
                  f"{'-' if gain is None else f'{gain * 100:+.2f}%'} | {loss_txt} | "
                  f"{'pass' if loss_ok else 'FAIL' if loss else '-'} (n_base {loss['n_base'] if loss else 0}) | "
                  f"{', '.join(unexpected) or 'none'} |")
    a11, a12 = out["arms"].get("a11"), out["arms"].get("a12")
    if a11 and a12:
        d = a11["tok_s_gpu"] / a12["tok_s_gpu"] - 1
        out["extra"]["prefetch_alone"] = {"delta": d, "gain": 1 / (1 + d) - 1}
        md += ["", f"Prefetch alone (arm 11 vs arm 12, both without the optimizer overlap): delta {d * 100:+.2f}%, "
                   f"gain from on {(1 / (1 + d) - 1) * 100:+.2f}%. Optimizer overlap alone: arm 12's row above."]
    md += ["", "## Every launch", "", "| dir | rc | minutes | tok/s/GPU | step ms | TTFS s | peak alloc / reserved GiB | "
           "loss1 | fallback kinds | summary found |", "|---|---|---|---|---|---|---|---|---|---|"]
    for line in lines:
        fb = line.get("fallback", {})
        kinds = ", ".join(f"{k}{'!' if v == 'UNEXPECTED' else ''}" for k, v in (fb.get("kinds") or {}).items())
        tok = line.get("tok_s_gpu")
        md.append(f"| {line['dir']} | {line['rc']} | {line['minutes']} | {f'{tok:.0f}' if tok else '-'} | "
                  f"{line.get('step_ms', 0):.1f} | {line.get('ttfs_s') or 0:.0f} | "
                  f"{line.get('peak_alloc') or 0:.1f} / {line.get('peak_reserved') or 0:.1f} | "
                  f"{line.get('loss1', 0):.4f} | {kinds} | {fb.get('summary_found')} |")
    (results / "tables.md").write_text("\n".join(md) + "\n")
    (results / "results.json").write_text(json.dumps(out, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
