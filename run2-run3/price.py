"""Print run2's tier prices, each tier's launches by arm and point, and the ordered list with cumulative minutes and
dollars (writes runs-<tier>.txt and order.md beside it).

  python price.py
"""

from collections import Counter, OrderedDict
from pathlib import Path

import schedule as s

HERE = Path(__file__).resolve().parent


def env_text(side: str) -> str:
    if side == "prof":
        return "torch profiler, step 7 of 8, labels"
    if side == "probe":
        return "script"
    spec = s.SIDES[side]
    env = " ".join(f"{k}={v}" for k, v in spec["env"].items()) or "(defaults)"
    return f"{env}" + ("" if spec["tree"] == "code" else f" on run2/{s.TREES[spec['tree']]}")


def by_arm(entries: list[str]) -> str:
    counts: "OrderedDict[str, Counter]" = OrderedDict()
    for entry in entries:
        side, point = s.parse(entry)
        counts.setdefault(side, Counter())[point] += 1
    rows = ["| arm | environment | point x launches |", "|---|---|---|"]
    for side, points in counts.items():
        order = {p: i for i, p in enumerate(s.POINTS)}
        cells = ", ".join(f"{p} x{n}" for p, n in sorted(points.items(), key=lambda kv: order.get(kv[0], 99)))
        rows.append(f"| {side} | {env_text(side)} | {cells} |")
    return "\n".join(rows)


def main() -> None:
    out = []
    out.append("| tier | launches | function min | wall min (6-9 min cold start + function) | expected bill | cap (timeout) |")
    out.append("|---|---|---|---|---|---|")
    for lean in (False, True):
        for name in "ABC":
            p = s.price(s.tier(name, lean))
            timeout = p["cap_usd"] / s.GPU_RATE_PER_MIN - s.COLD_START_MIN[1]
            out.append(f"| {name}{' lean' if lean else ''} | {p['launches']} | {p['function_min']} | "
                       f"{p['wall_min'][0]}-{p['wall_min'][1]} | ${p['bill_usd']:.0f} | ${p['cap_usd']} "
                       f"({timeout:.0f} min) |")
    print("\n".join(out))
    for lean in (False, True):
        full, cuts = (s.lean_master if lean else s.master)()
        tag = "-lean" if lean else ""
        prev = 0
        for name in "ABC":
            tier = full[: cuts[name]]
            (HERE / f"runs-{name}{tag}.txt").write_text(",".join(tier) + "\n")
            print(f"\n### Tier {name}{tag}: launches added to the tier before\n")
            print(by_arm(full[prev: cuts[name]]))
            prev = cuts[name]
    # The ordered list, cumulative.
    lines = ["# run2 launch order (full plan), with cumulative function minutes and expected dollars", "",
             "A stop after any line keeps every line above it. Tier A ends at the first rule, B at the second.", "",
             "| # | entry | environment | min | cum min | cum $ |", "|---|---|---|---|---|---|"]
    full, cuts = s.master()
    mins = s.minutes(full)
    total = 0.0
    for index, (entry, m) in enumerate(zip(full, mins)):
        total += m
        side, _ = s.parse(entry)
        lines.append(f"| {index} | {entry} | {env_text(side)} | {m:.2f} | {total:.1f} | {total * s.RATE_PER_MIN:.0f} |")
        if index + 1 in (cuts["A"], cuts["B"]):
            lines.append(f"| | **end of tier {'A' if index + 1 == cuts['A'] else 'B'}** | | | | |")
    (HERE / "order.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
