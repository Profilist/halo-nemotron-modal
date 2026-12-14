"""Step-1 expert co-selection from pair_counts.py's files: per MoE layer, how many EP ranks a token's top-k reaches,
under today's placement and under two placements chosen from step 1's own routing.

    python pair_summary.py <dir with pairs_rank*_pid*.pt> [--ep 8] [--cap 1.05] [--json out.json] [--no-holdout]
                           [--counts <the same launch's counts dir>]

Per rank, one file is read: the one closed by an optimizer step, with the most optimizer steps, latest last. A
launch that probes or retries leaves more than one; the measured launch runs the most steps. Pairs, counts and tokens
are summed over ranks per layer. The token samples (each rank's strided step-1 rows) are concatenated.

Placements, each with experts_per_rank = E / ep slots per rank:
- contiguous: today's, expert e on rank e // (E / ep);
- load-only: longest-processing-time greedy on the step-1 counts, then pairwise swaps off the busiest rank;
- co-selection: steepest-ascent pairwise swaps that maximize the number of same-rank expert pairs, subject to every
  rank's slot load <= cap x the mean. The cap is relaxed to the load-only placement's busiest rank when that is
  higher. It starts from the load-only result, from a clustering seed (each rank seeded with the hottest remaining
  expert and filled with the experts most co-selected with its members, within the cap, then repaired to the cap)
  and from today's placement when that meets the cap. The best of the three is kept.

Columns (per layer, then the mean over layers):
- r/tok: distinct destination ranks per token, exact on the sample (DeepEP sends a token once per rank holding any of
  its experts, so this is the dispatch's copies per token). Pairs alone cannot give it for k > 2.
- indep: the same for today's placement if picks were independent given the per-expert counts (the earlier
  counts-only model).
- same: same-rank expert pairs per token, exact over every step-1 token (what the co-selection search maximizes).
- busy: the busiest rank's slot load (rows routed to its experts) over the mean, exact over every token.
- recv: the busiest rank's received tokens per token a rank routes, on the sample: its DeepEP receive volume in units
  of one rank's own tokens. The mean over ranks equals r/tok, so recv / r/tok is the receive imbalance.
- held-out: the co-selection placement fit on the even ranks' pairs and counts, then judged on the odd ranks' samples
  and counts, beside today's placement on the same odd-rank sample. This checks that it transfers to tokens it was not
  chosen on.

--counts: on a launch that also ran the counts recorder (job_driver.install_counts, NEXT8_COUNTS), each rank's step-1
per-expert counts are compared with that recorder's step-1 row. Both count the same window under the same guard, so
they should match exactly, unless tree-packing token weights are on.

Writes placements.json beside the files (or --json): each placement's expert -> rank list and metrics per layer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover
    raise SystemExit("pair_summary.py needs torch (CPU is enough): pip install torch --index-url "
                     "https://download.pytorch.org/whl/cpu, or run it in the Halo image") from None

FORMAT = "pair_counts/v1"


# -- loading ------------------------------------------------------------------------------------------------------
def load_runs(directory: Path) -> dict[int, dict]:
    files = sorted(directory.glob("pairs_rank*_pid*.pt"))
    if not files:
        raise SystemExit(f"no pairs_rank*_pid*.pt in {directory}")
    chosen: dict[int, tuple[tuple, Path, dict]] = {}
    for path in files:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != FORMAT:
            print(f"skip {path.name}: format {data.get('format')!r}")
            continue
        key = (bool(data["closed"]), int(data["optimizer_steps"]), float(data["time"]))
        if data["rank"] not in chosen or key > chosen[data["rank"]][0]:
            chosen[data["rank"]] = (key, path, data)
    for rank, (key, path, data) in sorted(chosen.items()):
        note = "" if key[0] else "  NOT CLOSED by an optimizer step (the process ended inside step 1?)"
        if data.get("error"):
            note += f"  ERROR: {data['error']}"
        print(f"rank {rank}: {path.name} ({data['num_layers']} layers, {data['optimizer_steps']} optimizer steps, "
              f"skipped {data['skipped']}){note}")
    ignored = len(files) - len(chosen)
    if ignored:
        print(f"{ignored} other file(s) ignored (an earlier or shorter launch of the same rank)")
    return {rank: data for rank, (_, _, data) in sorted(chosen.items())}


def combine(runs: dict[int, dict], layer: int, ranks: list[int] | None = None) -> dict:
    """Layer ``layer`` summed over ``ranks`` (default all)."""
    ranks = sorted(runs) if ranks is None else ranks
    parts = [runs[r]["layers"][layer] for r in ranks]
    num_experts, top_k = parts[0]["num_experts"], parts[0]["top_k"]
    pairs = torch.stack([p["pairs"] for p in parts]).sum(0)
    counts = torch.stack([p["counts"] for p in parts]).sum(0)
    samples = [p["sample"].long() for p in parts if p["sample"].numel()]
    sample = torch.cat(samples) if samples else torch.empty((0, top_k), dtype=torch.long)
    sample = sample[(sample < num_experts).all(1) & (sample >= 0).all(1)]  # rows with an out-of-range id dropped
    return {
        "num_experts": num_experts,
        "top_k": top_k,
        "pairs": pairs,
        "counts": counts,
        "tokens": sum(int(p["tokens"]) for p in parts),
        "invalid": sum(int(p["invalid"]) for p in parts),
        "sample": sample,
    }


def check(layer: int, data: dict) -> list[str]:
    pairs, counts, tokens, k = data["pairs"], data["counts"], data["tokens"], data["top_k"]
    problems = []
    if int(torch.tril(pairs).sum()):
        problems.append(f"layer {layer}: {int(torch.tril(pairs).sum())} pair counts on or below the diagonal")
    if int(counts.sum()) + data["invalid"] != tokens * k:
        problems.append(f"layer {layer}: counts sum {int(counts.sum())} + invalid {data['invalid']} != tokens x k "
                        f"{tokens * k}")
    if data["invalid"] == 0 and int(pairs.sum()) != tokens * k * (k - 1) // 2:
        problems.append(f"layer {layer}: pairs sum {int(pairs.sum())} != tokens x k(k-1)/2 {tokens * k * (k - 1) // 2}")
    return problems


def cross_check_counts(runs: dict[int, dict], layers: list[int], counts_dir: Path) -> list[str]:
    """This launch's step-1 per-expert counts against the counts recorder's step-1 row, rank by rank."""
    recorded: dict[int, dict] = {}
    for path in counts_dir.glob("counts_rank*_pid*.json"):
        data = json.loads(path.read_text())
        if len(data["steps"]) > len(recorded.get(data["rank"], {}).get("steps", [])):
            recorded[data["rank"]] = data
    problems, compared = [], 0
    for rank, run in runs.items():
        if rank not in recorded:
            continue
        step = recorded[rank]["steps"][0]
        if step["step"] != 1:
            problems.append(f"rank {rank}: the counts recorder's first row is step {step['step']}")
            continue
        for layer in layers:
            theirs = torch.tensor(step["counts"][layer], dtype=torch.float64)
            ours = run["layers"][layer]["counts"].double()
            compared += 1
            if theirs.shape != ours.shape or not torch.equal(theirs, ours):
                diff = float((theirs - ours).abs().max()) if theirs.shape == ours.shape else float("nan")
                problems.append(f"rank {rank} layer {layer}: step-1 counts differ from the counts recorder's (max "
                                f"|diff| {diff:g})")
    print(f"counts cross-check: {compared} rank-layers against {counts_dir}, "
          + ("all equal" if not problems else f"{len(problems)} mismatch(es)"))
    return problems


# -- placements ---------------------------------------------------------------------------------------------------
def rank_loads(assign: torch.Tensor, loads: torch.Tensor, ranks: int) -> torch.Tensor:
    return torch.zeros(ranks, dtype=torch.float64).index_add_(0, assign, loads)


def contiguous(num_experts: int, ranks: int) -> torch.Tensor:
    return torch.arange(num_experts) // (num_experts // ranks)


def load_only(loads: torch.Tensor, ranks: int, per_rank: int) -> torch.Tensor:
    """Longest processing time first with ``per_rank`` slots per rank, then pairwise swaps off the busiest rank."""
    assign = torch.empty(loads.numel(), dtype=torch.long)
    total = [0.0] * ranks
    slots = [0] * ranks
    for e in torch.argsort(loads, descending=True, stable=True).tolist():
        r = min((r for r in range(ranks) if slots[r] < per_rank), key=lambda r: (total[r], r))
        assign[e] = r
        total[r] += float(loads[e])
        slots[r] += 1
    return balance_swaps(assign, loads, ranks)


def balance_swaps(assign: torch.Tensor, loads: torch.Tensor, ranks: int, max_iter: int = 10000) -> torch.Tensor:
    """Swap an expert off the busiest rank for a lighter one while that lowers it and the partner stays below it
    (the sum of squared loads falls at every swap, so it ends)."""
    assign = assign.clone()
    for _ in range(max_iter):
        total = rank_loads(assign, loads, ranks)
        busiest = int(torch.argmax(total))
        on, off = (assign == busiest).nonzero().flatten(), (assign != busiest).nonzero().flatten()
        new_busiest = total[busiest] - loads[on][:, None] + loads[off][None, :]
        new_partner = total[assign[off]][None, :] - loads[off][None, :] + loads[on][:, None]
        peak = torch.maximum(new_busiest, new_partner)
        best = int(torch.argmin(peak))
        if float(peak.flatten()[best]) >= float(total[busiest]) - 1e-9:
            break
        a, o = on[best // off.numel()], off[best % off.numel()]
        assign[a], assign[o] = assign[o].clone(), busiest
    return assign


def swap_gain(assign: torch.Tensor, affinity: torch.Tensor, ranks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``gain[a, b]``: the change in same-rank pair count if experts a and b trade ranks, and ``to_rank[e, r]``."""
    to_rank = affinity @ torch.nn.functional.one_hot(assign, ranks).double()
    own = to_rank.gather(1, assign[:, None]).squeeze(1)
    cross = to_rank[:, assign]  # cross[a, b] = affinity of a to b's rank
    return cross + cross.T - own[:, None] - own[None, :] - 2 * affinity, to_rank


def cluster_seed(affinity: torch.Tensor, loads: torch.Tensor, ranks: int, per_rank: int, cap: float) -> torch.Tensor:
    """Rank by rank: the hottest unassigned expert, then the unassigned expert most co-selected with the rank's members
    whose load still leaves room, within ``cap``, for the lightest experts to fill the remaining slots."""
    num_experts = loads.numel()
    assign = torch.full((num_experts,), -1, dtype=torch.long)
    free = torch.ones(num_experts, dtype=torch.bool)
    for r in range(ranks):
        total, pull = 0.0, torch.zeros(num_experts, dtype=torch.float64)
        for slot in range(per_rank):
            candidates = free.nonzero().flatten()
            if slot == 0:
                pick = candidates[int(torch.argmax(loads[candidates]))]
            else:
                left = per_rank - slot - 1
                reserve = float(torch.sort(loads[candidates]).values[:left].sum()) if left else 0.0
                fits = candidates[total + loads[candidates] + reserve <= cap]
                if fits.numel():
                    pick = fits[int(torch.argmax(pull[fits]))]
                else:
                    pick = candidates[int(torch.argmin(loads[candidates]))]
            assign[pick], free[pick] = r, False
            total += float(loads[pick])
            pull += affinity[pick]
    return assign


def repair(assign: torch.Tensor, affinity: torch.Tensor, loads: torch.Tensor, ranks: int, cap: float,
           max_iter: int = 10000) -> torch.Tensor | None:
    """Swaps off the busiest rank until every rank is within ``cap``, losing the fewest same-rank pairs; None when
    stuck."""
    assign = assign.clone()
    for _ in range(max_iter):
        total = rank_loads(assign, loads, ranks)
        busiest = int(torch.argmax(total))
        if float(total[busiest]) <= cap:
            return assign
        gain, _ = swap_gain(assign, affinity, ranks)
        on, off = (assign == busiest).nonzero().flatten(), (assign != busiest).nonzero().flatten()
        new_busiest = total[busiest] - loads[on][:, None] + loads[off][None, :]
        new_partner = total[assign[off]][None, :] - loads[off][None, :] + loads[on][:, None]
        lowers = new_busiest < total[busiest]
        valid = lowers & (new_partner <= cap)
        if bool(valid.any()):
            best = int(torch.argmax(gain[on][:, off].masked_fill(~valid, float("-inf"))))
        else:
            peak = torch.maximum(new_busiest, new_partner).masked_fill(~lowers, float("inf"))
            best = int(torch.argmin(peak))
            if float(peak.flatten()[best]) >= float(total[busiest]):
                return None
        a, o = on[best // off.numel()], off[best % off.numel()]
        assign[a], assign[o] = assign[o].clone(), busiest
    return None


def affinity_swaps(assign: torch.Tensor, affinity: torch.Tensor, loads: torch.Tensor, ranks: int, cap: float,
                   max_iter: int = 20000) -> torch.Tensor:
    """Steepest ascent: the pair swap that adds the most same-rank pairs while both ranks stay within ``cap``, until
    none adds any."""
    assign = assign.clone()
    total = rank_loads(assign, loads, ranks)
    _, to_rank = swap_gain(assign, affinity, ranks)
    for _ in range(max_iter):
        own = to_rank.gather(1, assign[:, None]).squeeze(1)
        cross = to_rank[:, assign]
        gain = cross + cross.T - own[:, None] - own[None, :] - 2 * affinity
        held = total[assign]
        fits = (held[:, None] - loads[:, None] + loads[None, :] <= cap) & (
            held[None, :] - loads[None, :] + loads[:, None] <= cap
        )
        gain = gain.masked_fill(~fits | (assign[:, None] == assign[None, :]), float("-inf"))
        best = int(torch.argmax(gain))
        if float(gain.flatten()[best]) <= 1e-9:
            break
        a, b = divmod(best, assign.numel())
        ra, rb = int(assign[a]), int(assign[b])
        to_rank[:, ra] += affinity[:, b] - affinity[:, a]
        to_rank[:, rb] += affinity[:, a] - affinity[:, b]
        total[ra] += loads[b] - loads[a]
        total[rb] += loads[a] - loads[b]
        assign[a], assign[b] = rb, ra
    return assign


def same_rank_pairs(assign: torch.Tensor, pairs: torch.Tensor) -> float:
    return float((pairs.double() * (assign[:, None] == assign[None, :])).sum())


def coselect(pairs: torch.Tensor, loads: torch.Tensor, ranks: int, per_rank: int, cap_ratio: float,
             start: torch.Tensor) -> tuple[torch.Tensor, float, str]:
    """The co-selection placement, the cap it held to (x mean) and the seed it grew from."""
    affinity = (pairs + pairs.T).double()
    mean = float(loads.sum()) / ranks
    cap = max(cap_ratio * mean, float(rank_loads(start, loads, ranks).max()))
    seeds = {"load-only": start}
    clustered = repair(cluster_seed(affinity, loads, ranks, per_rank, cap), affinity, loads, ranks, cap)
    if clustered is not None:
        seeds["cluster"] = clustered
    today = contiguous(loads.numel(), ranks)
    if float(rank_loads(today, loads, ranks).max()) <= cap:
        seeds["today"] = today
    best = None
    for name, seed in seeds.items():
        result = affinity_swaps(seed, affinity, loads, ranks, cap)
        score = same_rank_pairs(result, pairs)
        if best is None or score > best[1]:
            best = (result, score, name)
    return best[0], cap / mean if mean else 0.0, best[2]


# -- metrics ------------------------------------------------------------------------------------------------------
def ratio_to_mean(values: torch.Tensor) -> float:
    mean = float(values.double().mean())
    return float(values.max()) / mean if mean else 0.0


def metrics(assign: torch.Tensor, data: dict, ranks: int) -> dict:
    loads = data["counts"].double()
    out = {
        "same": same_rank_pairs(assign, data["pairs"]) / data["tokens"] if data["tokens"] else 0.0,
        "busy": ratio_to_mean(rank_loads(assign, loads, ranks)),
        "rtok": None,
        "recv": None,
    }
    sample = data["sample"]
    if sample.numel():
        hits = torch.zeros(sample.shape[0], ranks, dtype=torch.bool).scatter_(1, assign[sample], True)
        out["rtok"] = float(hits.sum(1).double().mean())
        out["recv"] = float(hits.sum(0).max()) * ranks / sample.shape[0]
    return out


def independent_rtok(assign: torch.Tensor, loads: torch.Tensor, ranks: int, top_k: int) -> float:
    share = rank_loads(assign, loads.double(), ranks) / float(loads.sum())
    return float((1 - (1 - share) ** top_k).sum())


def fmt(value, width: int = 6, digits: int = 3) -> str:
    return f"{value:{width}.{digits}f}" if value is not None else " " * (width - 1) + "-"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dir", type=Path)
    parser.add_argument("--ep", type=int, default=8, help="EP ranks the experts spread over (default 8)")
    parser.add_argument("--cap", type=float, default=1.05, help="co-selection load cap, x the mean (default 1.05)")
    parser.add_argument("--json", type=Path, help="default: <dir>/placements.json")
    parser.add_argument("--no-holdout", action="store_true")
    parser.add_argument("--counts", type=Path, help="the counts recorder's dir of the same launch, to cross-check")
    args = parser.parse_args()

    runs = load_runs(args.dir)
    layer_sets = [set(run["layers"]) for run in runs.values()]
    layers = sorted(set.intersection(*layer_sets))
    if any(s != set(layers) for s in layer_sets):
        print(f"ranks recorded different layer sets; using the {len(layers)} every rank has")
    first = runs[min(runs)]["layers"][layers[0]]
    num_experts, top_k, ranks = first["num_experts"], first["top_k"], args.ep
    if num_experts % ranks:
        raise SystemExit(f"{num_experts} experts do not split over {ranks} ranks")
    per_rank = num_experts // ranks
    holdout = not args.no_holdout and len(runs) >= 2
    fit_ranks, judge_ranks = sorted(runs)[0::2], sorted(runs)[1::2]
    sample_rows = sum(int(run["layers"][layers[0]]["sample"].shape[0]) for run in runs.values())
    print(f"{len(runs)} ranks, {len(layers)} layers, {num_experts} experts, top-{top_k}, ep{ranks} ({per_rank} per "
          f"rank), {sample_rows} sampled tokens per layer, cap {args.cap}x")

    problems: list[str] = []
    rows, out_layers = [], []
    for layer in layers:
        data = combine(runs, layer)
        problems += check(layer, data)
        loads = data["counts"].double()
        today = contiguous(num_experts, ranks)
        balanced = load_only(loads, ranks, per_rank)
        cosel, cap_used, seed = coselect(data["pairs"], loads, ranks, per_rank, args.cap, balanced)
        row = {
            "layer": layer,
            "tokens": data["tokens"],
            "contiguous": metrics(today, data, ranks) | {"indep": independent_rtok(today, loads, ranks, top_k)},
            "load_only": metrics(balanced, data, ranks) | {"assign": balanced.tolist()},
            "coselect": metrics(cosel, data, ranks) | {"assign": cosel.tolist(), "cap": cap_used, "seed": seed,
                                                       "moved_vs_today": int((cosel != today).sum())},
        }  # fmt: skip
        if holdout:
            fit, judge = combine(runs, layer, fit_ranks), combine(runs, layer, judge_ranks)
            fit_loads = fit["counts"].double()
            fit_cosel, _, _ = coselect(fit["pairs"], fit_loads, ranks, per_rank, args.cap,
                                       load_only(fit_loads, ranks, per_rank))
            row["holdout"] = {
                "fit_ranks": fit_ranks,
                "judge_ranks": judge_ranks,
                "contiguous": metrics(today, judge, ranks),
                "coselect": metrics(fit_cosel, judge, ranks) | {"assign": fit_cosel.tolist()},
            }
        rows.append(row)
        out_layers.append(row)

    header = (f"{'layer':>5} {'tokens':>8} | {'contiguous (today)':^34} | {'load-only (LPT + swaps)':^27} | "
              f"{'co-selection':^34}" + (f" | {'held-out r/tok, busy':^22}" if holdout else ""))
    sub = (f"{'':>5} {'':>8} | {'r/tok':>6} {'indep':>6} {'same':>6} {'busy':>6} {'recv':>6} | "
           f"{'r/tok':>6} {'same':>6} {'busy':>6} {'recv':>6} | {'r/tok':>6} {'same':>6} {'busy':>6} {'recv':>6} "
           f"{'cap':>5}" + (f" | {'today':>6} {'cosel':>6} {'busy':>6}" if holdout else ""))
    print()
    print(header)
    print(sub)

    def line(label: str, tokens: str, get) -> str:
        c, b, s = get("contiguous"), get("load_only"), get("coselect")
        text = (f"{label:>5} {tokens:>8} | {fmt(c['rtok'])} {fmt(c['indep'])} {fmt(c['same'])} {fmt(c['busy'])} "
                f"{fmt(c['recv'])} | {fmt(b['rtok'])} {fmt(b['same'])} {fmt(b['busy'])} {fmt(b['recv'])} | "
                f"{fmt(s['rtok'])} {fmt(s['same'])} {fmt(s['busy'])} {fmt(s['recv'])} {fmt(s['cap'], 5, 2)}")
        if holdout:
            h = get("holdout")
            text += f" | {fmt(h['contiguous']['rtok'])} {fmt(h['coselect']['rtok'])} {fmt(h['coselect']['busy'])}"
        return text

    for row in rows:
        print(line(str(row["layer"]), str(row["tokens"]), lambda key, row=row: row[key]))

    def mean_of(key: str) -> dict:
        def avg(getter):
            values = [getter(row) for row in rows]
            return None if any(v is None for v in values) else sum(values) / len(values)

        if key == "holdout":
            return {side: {m: avg(lambda row, side=side, m=m: row["holdout"][side][m]) for m in ("rtok", "busy")}
                    for side in ("contiguous", "coselect")}  # fmt: skip
        names = [n for n in rows[0][key] if n not in ("assign", "seed", "moved_vs_today")]
        return {n: avg(lambda row, n=n: row[key][n]) for n in names}

    means = {key: mean_of(key) for key in ("contiguous", "load_only", "coselect", *(("holdout",) if holdout else ()))}
    print(line("mean", "", lambda key: means[key]))

    today_rtok, cosel_rtok = means["contiguous"]["rtok"], means["coselect"]["rtok"]
    if today_rtok and cosel_rtok:
        print(f"\ndispatch copies per token, mean of layers: today {today_rtok:.3f}, load-only "
              f"{means['load_only']['rtok']:.3f}, co-selection {cosel_rtok:.3f} "
              f"({100 * (cosel_rtok - today_rtok) / today_rtok:+.1f}% vs today)")
        if holdout:
            h = means["holdout"]
            print(f"held out (fit on ranks {fit_ranks}, judged on ranks {judge_ranks}): today "
                  f"{h['contiguous']['rtok']:.3f}, co-selection {h['coselect']['rtok']:.3f}, busiest rank "
                  f"{h['coselect']['busy']:.3f}x mean")
    seeds = [row["coselect"]["seed"] for row in rows]
    print("co-selection seeds kept: " + ", ".join(f"{s} {seeds.count(s)}" for s in sorted(set(seeds))))
    if args.counts:
        problems += cross_check_counts(runs, layers, args.counts)
    print("checks: " + ("pairs upper-triangular, counts and pair sums match tokens x k and tokens x k(k-1)/2"
                        if not problems else "; ".join(problems)))

    target = args.json or args.dir / "placements.json"
    target.write_text(json.dumps({
        "ranks": sorted(runs), "ep": ranks, "num_experts": num_experts, "top_k": top_k, "cap": args.cap,
        "columns": {"rtok": "distinct destination ranks per token (sample)", "indep": "independence model",
                    "same": "same-rank expert pairs per token (all tokens)",
                    "busy": "busiest rank slot load / mean",
                    "recv": "busiest rank's received tokens per token a rank routes (sample)"},
        "mean": means, "layers": out_layers, "problems": problems,
    }, indent=1))  # fmt: skip
    print(f"wrote {target}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
