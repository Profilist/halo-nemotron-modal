"""Tabulate the cold check from a fetched r1/ tree: per arm x point x phase the kit's clocks, the warm-up share lines,
step 1, steady median, DeepEP precompile lines and UNEXPECTED fallbacks; loss checks of before/after vs this job's
base launches (plus earlier base recordings given as extra dirs).

  PYTHONPATH=<after tree> python analyze_cold.py r1 [extra base recording dirs...]
"""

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
from scripts.benchmarks.reference.judging import check_loss_band, check_loss_mean, check_step1_loss  # noqa: E402

root = Path(sys.argv[1])
extra = [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in sys.argv[2:]]  # point=recording dir
ARMS, POINTS = ("base", "before", "after"), ("1024x1", "8192x6")


def rec(d: Path):
    f = d / "recording.json"
    return json.loads(f.read_text()) if f.exists() else None


def facts(d: Path) -> dict:
    r = rec(d)
    if r is None:
        return {"missing": True}
    st = r["step_times_s"]
    window = st[r.get("measured_from_step", 6) - 1:]
    log = (d / "launch.log").read_text(errors="replace") if (d / "launch.log").exists() else ""
    shares = sorted(set(re.findall(r"Kernel warm-up share (\d+/\d+): (.*?); waited ([\d.]+) s", log)))
    pre = sorted(set(m.strip() for m in re.findall(r"(?:DeepEP|deepep)[^\n]*precompil[^\n]*", log)))[:6]
    unexpected = sorted(set(re.findall(r"UNEXPECTED[^\n]*?([a-z0-9_-]+:[\w:.-]+)", log)))
    missed = log.count("deepep-precompile-missed")
    fb = {}
    if (d / "fallback.json").exists():
        try:
            fb = json.loads((d / "fallback.json").read_text().strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            fb = {}
    return {"ttfs": r["time_to_first_step_s"], "ttw": r["time_to_window_s"], "step1": st[0],
            "steps2_5": sum(st[1:5]), "median_ms": statistics.median(window) * 1e3,
            "tok_s_gpu": r["tokens_per_second_per_gpu"], "losses": r["losses"], "shares": shares,
            "share_max": max((float(x) for _, parts, _ in shares for x in re.findall(r"([\d.]+) s", parts)), default=0.0),
            "precompile_lines": pre, "missed": missed, "unexpected_scan": fb.get("unexpected"),
            "unexpected_kinds": [k["kind"] for k in fb.get("kinds", []) if k.get("verdict") == "UNEXPECTED"],
            "unexpected_log": unexpected}


data = {(a, p, ph): facts(root / f"{a}_{p}" / ph) for a in ARMS for p in POINTS for ph in ("cold", "warm")}
lines = ["| arm | point | phase | TTFS s | TTW s | step 1 s | steps 2-5 s | median step ms | tok/s/GPU | longest share part s | "
         "UNEXPECTED | precompile missed |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for (a, p, ph), f in data.items():
    if f.get("missing"):
        lines.append(f"| {a} | {p} | {ph} | missing | | | | | | | | |")
        continue
    unexp = ", ".join(f["unexpected_kinds"]) or ("0" if f["unexpected_scan"] in (0, None) else str(f["unexpected_scan"]))
    lines.append(f"| {a} | {p} | {ph} | {f['ttfs']:.1f} | {f['ttw']:.1f} | {f['step1']:.1f} | {f['steps2_5']:.1f} | "
                 f"{f['median_ms']:.2f} | {f['tok_s_gpu']:.0f} | {f['share_max'] or '-'} | {unexp} | {f['missed']} |")
print("\n".join(lines))
print()
for (a, p, ph), f in data.items():
    if f.get("shares"):
        print(f"{a} {p} {ph} shares:")
        for rank, parts, waited in f["shares"]:
            print(f"  {rank}: {parts}; waited {waited} s")
    if f.get("precompile_lines"):
        print(f"{a} {p} {ph} precompile: {f['precompile_lines']}")
print()
for p in POINTS:
    bases = [data[("base", p, ph)]["losses"] for ph in ("cold", "warm") if not data[("base", p, ph)].get("missing")]
    for pt, d in extra:
        r = rec(d)
        if pt == p and r and r.get("losses"):
            bases.append(r["losses"])
    if not bases:
        print(f"{p}: no base losses")
        continue
    for a in ("before", "after"):
        for ph in ("cold", "warm"):
            f = data[(a, p, ph)]
            if f.get("missing"):
                continue
            s1 = check_step1_loss([b[0] for b in bases], [f["losses"][0]])
            band = check_loss_band(bases, f["losses"], None)
            tail = statistics.fmean(f["losses"][5:])
            btail = statistics.fmean(statistics.fmean(b[5:]) for b in bases)
            print(f"loss {a} {p} {ph} vs {len(bases)} base: step1 {s1['pass']} band {band['pass']} "
                  f"mean from step 6 {tail:.4f} vs base {btail:.4f} ({(tail - btail) / btail:+.2%})")
