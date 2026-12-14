"""CPU self-test of pair_counts.py, usercustomize_snippet.py and pair_summary.py, with plain CPU torch and a stand-in
Halo tree (no Halo, no GPU).

    python3 test_pairs.py            # torch from the interpreter, else PAIRS_TORCH_DIR, else /tmp/s376c-torch
    python3 test_pairs.py --halo <checkout> [...]   # also a static check of the Halo trees the job ships

What it runs, each "rank" as its own process, as torchrun would start them:
- The usercustomize the job would write: the counts hook's text, verbatim from next8's job_driver.USERCUSTOMIZE,
  with this folder's snippet appended. It sits on PYTHONPATH and is imported as site imports it. A stand-in package
  provides halo.distributed.expert_parallel.moe_layer.balancing_bias (EPBalancingBiasMixin._record_expert_load with
  Halo's guard) and halo.models.gradient_checkpointing (counts_toward_expert_load with a recompute scope).
- Two layers with E=128 and top-6 get random rows with a hidden cluster structure. Step 1 is two microbatches: the
  first a checkpointed original pass (no_grad inside a grad-enabled scope, which counts), the second a plain
  grad-enabled pass that carries one out-of-range id. Each has its recompute, and there is a no-grad reference
  forward and an eval forward, none of which may count. A zero-LR optimizer step taken before training must not close
  the window. Steps 2-3 must not count either.
- Checks: every rank file's pairs, counts, tokens, invalid count and token sample against a brute-force Python count,
  pairs upper-triangular. Also that the window closed at the first optimizer step after recording began, that the
  skipped calls are counted, and that Halo's own counter still runs underneath.
- Also: unset variable (nothing patched, no file); set but nothing counted (no file); a missing pair_counts.py (the
  import still succeeds and the launch runs without pairs); a shorter launch of rank 0 (pair_summary ignores it).
- Then pair_summary.py on the files: exit 0 and its checks pass. Its --counts cross-check finds the step-1 counts
  equal to Halo's own counter after step 1, written in the counts recorder's format. Every placement keeps 16 experts
  per rank, the co-selection placement meets its cap and keeps at least as many same-rank pairs as the load-only one,
  today's ranks/token matches an independent count, and on clustered routing the co-selection placement cuts
  ranks/token well below today's.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E, K, EP, LAYERS = 128, 6, 8, 2

# next8 job_driver.USERCUSTOMIZE, verbatim: the job appends the snippet to it, so both finders must coexist.
COUNTS_USERCUSTOMIZE = '''
import os, sys
if os.environ.get("NEXT8_COUNTS") or os.environ.get("NEXT8_ALLOC"):
    import importlib.abc, importlib.util

    class _CountsHook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "halo.callbacks.balancing":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                sys.path.insert(0, "/job")
                import job_driver
                if os.environ.get("NEXT8_COUNTS"):
                    job_driver.install_counts(os.environ["NEXT8_COUNTS"])
                if os.environ.get("NEXT8_ALLOC"):
                    job_driver.install_alloc(os.environ["NEXT8_ALLOC"])

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _CountsHook())
'''

FAKE_GRADIENT_CHECKPOINTING = '''
import contextlib
import torch

_scopes = []


@contextlib.contextmanager
def recompute_scope(is_recompute):
    """Halo's scope: the outer grad mode is read, as the reentrant checkpoint runs its first pass under no_grad."""
    _scopes.append((torch.is_grad_enabled(), is_recompute))
    try:
        yield
    finally:
        _scopes.pop()


def counts_toward_expert_load():
    if _scopes:
        grad_enabled, is_recompute = _scopes[-1]
        return grad_enabled and not is_recompute
    return torch.is_grad_enabled()
'''

FAKE_BALANCING_BIAS = '''
import torch
from halo.models.gradient_checkpointing import counts_toward_expert_load


class EPBalancingBiasMixin:
    balancing_biases = None
    expert_load_counter = None

    def _record_expert_load(self, indices):
        """Halo's guard and an fp32 counter, as in balancing_bias.py."""
        if getattr(self, "balancing_biases", None) is None or not self.training or not counts_toward_expert_load():
            return
        with torch.no_grad():
            flat = indices.flatten().long()
            flat = flat[(flat >= 0) & (flat < self.num_experts)]
            counts = torch.zeros(self.num_experts).scatter_add_(0, flat, torch.ones(flat.numel()))
            self.expert_load_counter = counts if self.expert_load_counter is None else self.expert_load_counter + counts
'''


def find_torch() -> str | None:
    """The directory to put on sys.path for torch, or None when the interpreter has it."""
    try:
        import torch  # noqa: F401

        return None
    except ImportError:
        pass
    for directory in (os.environ.get("PAIRS_TORCH_DIR"), "/tmp/s376c-torch"):
        if directory and Path(directory, "torch").is_dir():
            sys.path.insert(0, directory)
            import torch  # noqa: F401

            return directory
    raise SystemExit("no torch: pip install --target /tmp/s376c-torch torch --index-url "
                     "https://download.pytorch.org/whl/cpu")


def write_fake_halo(root: Path) -> None:
    for package in ("halo", "halo/distributed", "halo/distributed/expert_parallel",
                    "halo/distributed/expert_parallel/moe_layer", "halo/models"):  # fmt: skip
        (root / package).mkdir(parents=True, exist_ok=True)
        (root / package / "__init__.py").write_text("")
    (root / "halo/models/gradient_checkpointing.py").write_text(FAKE_GRADIENT_CHECKPOINTING)
    (root / "halo/distributed/expert_parallel/moe_layer/balancing_bias.py").write_text(FAKE_BALANCING_BIAS)


# -- the child: one rank's process --------------------------------------------------------------------------------
def child(args: list[str]) -> None:
    mode, expected_path = args[0], Path(args[1])
    rank_seed, steps, first_rows = int(args[2]), int(args[3]), int(args[4])
    if "usercustomize" not in sys.modules:  # site imports it when the user site is on; the same module either way
        import usercustomize  # noqa: F401
    import torch

    import halo.distributed.expert_parallel.moe_layer.balancing_bias as bb
    from halo.models import gradient_checkpointing as gc

    recorder = getattr(bb.EPBalancingBiasMixin._record_expert_load, "_pair_recorder", None)
    report = {"installed": recorder is not None}
    if recorder is not None:
        sys.modules["pair_counts"].CHUNK_ROWS = 512  # several chunks per call

    class Layer(bb.EPBalancingBiasMixin, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts, self.top_k, self.ep_size, self.experts_per_rank = E, K, EP, E // EP
            self.balancing_biases = torch.zeros(E)

    layers = [Layer() for _ in range(LAYERS)]
    # Routing with a hidden structure the ranks share: 16 clusters of 8 experts scattered over the expert ids; a token
    # mostly picks inside one cluster.
    structure = torch.Generator().manual_seed(1234)
    perm = torch.randperm(E, generator=structure)
    popularity = 1 + 0.6 * torch.rand(16, generator=structure)
    tokens = torch.Generator().manual_seed(rank_seed)

    def route(rows: int) -> torch.Tensor:
        cluster = torch.multinomial(popularity, rows, replacement=True, generator=tokens)
        member = torch.zeros(rows, E)
        member.scatter_(1, perm.view(16, 8)[cluster], 1.0)
        scores = torch.rand(rows, E, generator=tokens) + 1.2 * member
        return scores.topk(K, dim=1).indices

    def forward(batch: list[torch.Tensor], how: str) -> None:
        for layer, ids in zip(layers, batch):
            if how == "first":  # a reentrant checkpoint's original pass: no_grad inside a grad-enabled scope
                with gc.recompute_scope(False), torch.no_grad():
                    layer._record_expert_load(ids)
            elif how == "recompute":
                with gc.recompute_scope(True):
                    layer._record_expert_load(ids)
            elif how == "plain":
                layer._record_expert_load(ids)
            elif how == "nograd":
                with torch.no_grad():
                    layer._record_expert_load(ids)
            elif how == "eval":
                layer.eval()
                layer._record_expert_load(ids)
                layer.train()

    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=0.0)
    optimizer.step()  # a zero-LR state materialization before training: must not close the window

    expected: list[list[torch.Tensor]] = [[] for _ in range(LAYERS)]
    if mode == "nothing":  # set, but only forwards that do not count
        forward([route(64) for _ in layers], "nograd")
        forward([route(64) for _ in layers], "eval")
        optimizer.step()
    else:
        first = [route(first_rows) for _ in layers]
        forward(first, "first")
        forward(first, "recompute")
        forward([route(300) for _ in layers], "nograd")
        forward([route(300) for _ in layers], "eval")
        second = [route(700) for _ in layers]
        second[1][5, 2] = -1  # one out-of-range id in layer 1
        forward(second, "plain")
        forward(second, "recompute")
        for index in range(LAYERS):
            expected[index] += [first[index], second[index]]
        param.grad = torch.ones(1)
        optimizer.step()  # ends step 1
        if os.environ.get("TEST_COUNTS_OUT"):  # Halo's own counter after step 1, in the counts recorder's format
            rank = int(os.environ["RANK"])
            Path(os.environ["TEST_COUNTS_OUT"]).mkdir(parents=True, exist_ok=True)
            rows = [layer.expert_load_counter.tolist() for layer in layers]
            Path(os.environ["TEST_COUNTS_OUT"], f"counts_rank{rank}_pid{os.getpid()}.json").write_text(
                json.dumps({"rank": rank, "steps": [{"step": 1, "counts": rows}]})
            )
        for _ in range(steps - 1):
            later = [route(900) for _ in layers]
            forward(later, "first")
            forward(later, "recompute")
            optimizer.step()
        counted = first_rows + 700 + 900 * (steps - 1)
        report["halo_counter_ok"] = all(
            int(layer.expert_load_counter.sum()) == counted * K - (1 if index == 1 else 0)
            for index, layer in enumerate(layers)
        )
    torch.save({"expected": expected, "report": report}, expected_path)


# -- the parent ---------------------------------------------------------------------------------------------------
def brute_force(batches: list, num_experts: int) -> tuple[list[list[int]], list[int], int, int]:
    pairs = [[0] * num_experts for _ in range(num_experts)]
    counts, invalid, tokens = [0] * num_experts, 0, 0
    for batch in batches:
        for row in batch.tolist():
            tokens += 1
            for x in row:
                if 0 <= x < num_experts:
                    counts[x] += 1
                else:
                    invalid += 1
            for i in range(len(row)):
                for j in range(i + 1, len(row)):
                    a, b = row[i], row[j]
                    if 0 <= a < num_experts and 0 <= b < num_experts:
                        pairs[min(a, b)][max(a, b)] += 1
    return pairs, counts, invalid, tokens


def check_halo_tree(tree: Path, expect) -> None:
    """Static (ast) check of a real Halo checkout, nothing imported or written: the class and method install() wraps
    exist, the guard is bound in that module, no other class defines or assigns _record_expert_load (which would bypass
    the wrapper), and the EP layer calls it with the routed ids before the dispatch."""
    import ast

    module = tree / "halo/distributed/expert_parallel/moe_layer/balancing_bias.py"
    parsed = ast.parse(module.read_text())
    cls = next((n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == "EPBalancingBiasMixin"), None)
    method = cls and next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_record_expert_load"),
                          None)  # fmt: skip
    expect(method is not None and [a.arg for a in method.args.args] == ["self", "indices"],
           f"{tree.name}: EPBalancingBiasMixin._record_expert_load(self, indices) in balancing_bias.py")
    imported = any(isinstance(n, ast.ImportFrom) and any(a.name == "counts_toward_expert_load" for a in n.names)
                   for n in parsed.body)  # fmt: skip
    expect(imported, f"{tree.name}: counts_toward_expert_load is bound in balancing_bias's namespace")
    others = []
    for path in (tree / "halo").rglob("*.py"):
        text = path.read_text(errors="replace")
        if "_record_expert_load" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            defines = isinstance(node, ast.FunctionDef) and node.name == "_record_expert_load"
            assigns = isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
                isinstance(t, ast.Attribute) and t.attr == "_record_expert_load"
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
            )
            if (defines and path != module) or assigns:
                others.append(f"{path.relative_to(tree)}:{node.lineno}")
    expect(not others, f"{tree.name}: no override or reassignment of _record_expert_load elsewhere {others}")
    layer = ast.parse((tree / "halo/distributed/expert_parallel/moe_layer/layer.py").read_text())
    dcc = next((n for n in ast.walk(layer) if isinstance(n, ast.FunctionDef) and n.name == "_dispatch_compute_combine"),
               None)  # fmt: skip
    calls = [n for n in ast.walk(dcc) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "_record_expert_load"] if dcc else []  # fmt: skip
    expect(len(calls) == 1 and isinstance(calls[0].args[0], ast.Name) and calls[0].args[0].id == "experts",
           f"{tree.name}: EPMoELayerBase._dispatch_compute_combine calls self._record_expert_load(experts)")


def main() -> int:
    halo_trees = [Path(a) for a in sys.argv[sys.argv.index("--halo") + 1:]] if "--halo" in sys.argv else []
    torch_dir = find_torch()
    import torch

    failures: list[str] = []

    def expect(ok: bool, what: str) -> None:
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            failures.append(what)

    with tempfile.TemporaryDirectory(prefix="s376c-pairs-test-") as tmp:
        tmp = Path(tmp)
        fake, site_dir, out = tmp / "fake-halo", tmp / "usersite", tmp / "out"
        write_fake_halo(fake)
        site_dir.mkdir()
        snippet = (HERE / "usercustomize_snippet.py").read_text()
        (site_dir / "usercustomize.py").write_text(COUNTS_USERCUSTOMIZE + snippet)  # what job_driver would write
        base_env = {k: v for k, v in os.environ.items() if k not in ("RECORD_PAIR_COUNTS", "PYTHONPATH")}
        path = [str(fake), str(site_dir)] + ([torch_dir] if torch_dir else [])
        base_env |= {"PYTHONPATH": os.pathsep.join(path), "PAIR_COUNTS_SRC": str(HERE / "pair_counts.py"),
                     "NEXT8_ALLOC": str(tmp / "alloc-unused"), "PYTHONDONTWRITEBYTECODE": "1"}  # fmt: skip

        def run_child(name: str, mode: str, rank: int, seed: int, steps: int, first_rows: int, **env) -> dict:
            expected = tmp / f"expected-{name}.pt"
            child_env = base_env | {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2"} | env
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", mode, str(expected),
                                   str(seed), str(steps), str(first_rows)], env=child_env, capture_output=True,
                                  text=True, cwd=tmp)  # fmt: skip
            if proc.returncode:
                print(proc.stdout + proc.stderr)
                raise SystemExit(f"child {name} failed")
            data = torch.load(expected, weights_only=True)
            data["stderr"] = proc.stderr
            return data

        rec = {"RECORD_PAIR_COUNTS": str(out), "TEST_COUNTS_OUT": str(tmp / "counts")}
        rank0 = run_child("rank0", "train", 0, 11, 3, 1500, **rec, RECORD_PAIR_SAMPLE_TOKENS="600")
        rank1 = run_child("rank1", "train", 1, 22, 3, 1500, **rec)
        # an earlier, shorter launch of rank 0
        run_child("rank0-short", "train", 0, 33, 1, 1000, RECORD_PAIR_COUNTS=str(out))
        inert = run_child("inert", "train", 5, 44, 2, 200)
        nothing = run_child("nothing", "nothing", 6, 55, 1, 0, **rec)
        missing = run_child("missing", "train", 7, 66, 2, 200, **rec, PAIR_COUNTS_SRC=str(tmp / "absent.py"))

        files = sorted(p.name for p in out.glob("pairs_rank*_pid*.pt"))
        expect(len(files) == 3 and sum(f.startswith("pairs_rank0_") for f in files) == 2
               and sum(f.startswith("pairs_rank1_") for f in files) == 1,
               f"three files, two of rank 0 and one of rank 1, none of ranks 5-7: {files}")  # fmt: skip
        expect(rank0["report"]["installed"] and rank1["report"]["installed"], "the snippet wrapped _record_expert_load")
        expect(not inert["report"]["installed"] and not list(out.glob("pairs_rank5_*")),
               "RECORD_PAIR_COUNTS unset: nothing patched, no file")
        expect(nothing["report"]["installed"] and not list(out.glob("pairs_rank6_*")),
               "set, but only no-grad and eval forwards: installed, no file")
        expect(not missing["report"]["installed"] and "not installed, running without pairs" in missing["stderr"]
               and not list(out.glob("pairs_rank7_*")),
               "pair_counts.py missing: balancing_bias still imports, the launch runs without pairs and says so")
        expect(rank0["report"]["halo_counter_ok"] and rank1["report"]["halo_counter_ok"],
               "Halo's own counter still runs underneath the wrapper (all steps)")

        for rank, child_data in ((0, rank0), (1, rank1)):
            path = max(out.glob(f"pairs_rank{rank}_pid*.pt"),
                       key=lambda p: torch.load(p, weights_only=True)["optimizer_steps"])
            data = torch.load(path, weights_only=True)
            expect(data["closed"] and data["closed_at_optimizer_step"] == 2 and data["optimizer_steps"] == 4,
                   f"rank {rank}: closed at the first optimizer step after recording (2 of 4, the zero-LR one before "
                   f"training left it open)")  # fmt: skip
            expect(data["skipped"]["not_counted"] == 4 * LAYERS,
                   f"rank {rank}: 2 recomputes + no-grad + eval skipped per layer in step 1 ({data['skipped']})")
            expect(data["num_layers"] == LAYERS and data["num_experts"] == E and data["top_k"] == K
                   and data["pairs_layout"] == "upper" and data["ep_size"] == EP, f"rank {rank}: model shape recorded")
            for layer in range(LAYERS):
                got = data["layers"][layer]
                batches = child_data["expected"][layer]
                pairs, counts, invalid, tokens = brute_force(batches, E)
                expect(got["pairs"].dtype == torch.int64 and got["pairs"].tolist() == pairs
                       and int(torch.tril(got["pairs"]).sum()) == 0,
                       f"rank {rank} layer {layer}: 128x128 pair matrix equals the brute-force count "
                       f"({int(got['pairs'].sum())} pairs, upper-triangular)")  # fmt: skip
                expect(got["counts"].tolist() == counts and got["tokens"] == tokens == 2200
                       and got["invalid"] == invalid == (1 if layer == 1 else 0) and got["calls"] == 2,
                       f"rank {rank} layer {layer}: counts, tokens {got['tokens']}, invalid {got['invalid']}, 2 calls")
                masked = [b.masked_fill((b < 0) | (b >= E), E) for b in batches]
                if rank == 0:  # 600-row sample: stride 1500 // 600 = 2 over the first microbatch
                    want = masked[0][::2][:600]
                else:  # 4096 rows: everything, both microbatches
                    want = torch.cat(masked)
                expect(got["sample"].dtype == torch.int16 and torch.equal(got["sample"].long(), want),
                       f"rank {rank} layer {layer}: token sample ({got['sample'].shape[0]} rows, stride "
                       f"{got['sample_stride']})")  # fmt: skip

        # -- pair_summary.py --
        command = [sys.executable, str(HERE / "pair_summary.py"), str(out), "--counts", str(tmp / "counts")]
        proc = subprocess.run(command, capture_output=True,
                              text=True, env=base_env, cwd=tmp)  # fmt: skip
        print("\n--- pair_summary.py output ---\n" + proc.stdout + proc.stderr + "--- end ---\n")
        expect(proc.returncode == 0, "pair_summary.py exits 0 (its own consistency checks pass)")
        expect("counts cross-check: 4 rank-layers" in proc.stdout and "all equal" in proc.stdout,
               "pair_summary --counts: step-1 counts equal Halo's own counter after step 1, every rank and layer")
        summary = json.loads((out / "placements.json").read_text())
        expect(summary["ranks"] == [0, 1] and all(row["tokens"] == 4400 for row in summary["layers"])
               and "1 other file(s) ignored" in proc.stdout, "the shorter rank-0 launch was ignored")  # fmt: skip
        for row in summary["layers"]:
            layer = row["layer"]
            for name, assign in (("load-only", row["load_only"]["assign"]), ("co-selection", row["coselect"]["assign"]),
                                 ("held-out", row["holdout"]["coselect"]["assign"])):  # fmt: skip
                expect(sorted(assign.count(r) for r in range(EP)) == [E // EP] * EP and len(assign) == E,
                       f"layer {layer}: {name} placement has {E // EP} experts on every rank")
            cosel, lpt = row["coselect"], row["load_only"]
            expect(cosel["busy"] <= cosel["cap"] + 1e-9, f"layer {layer}: co-selection busiest rank "
                   f"{cosel['busy']:.3f}x within its cap {cosel['cap']:.3f}x")  # fmt: skip
            expect(cosel["same"] >= lpt["same"] - 1e-9, f"layer {layer}: co-selection same-rank pairs/token "
                   f"{cosel['same']:.3f} >= load-only {lpt['same']:.3f}")  # fmt: skip
            samples = []
            for rank in (0, 1):
                path = max(out.glob(f"pairs_rank{rank}_pid*.pt"),
                           key=lambda p: torch.load(p, weights_only=True)["optimizer_steps"])
                samples.append(torch.load(path, weights_only=True)["layers"][layer]["sample"].long())
            sample = torch.cat(samples)
            sample = sample[(sample < E).all(1)]
            distinct = sum(len(set(r // (E // EP) for r in row_ids)) for row_ids in sample.tolist()) / sample.shape[0]
            expect(abs(row["contiguous"]["rtok"] - distinct) < 1e-9,
                   f"layer {layer}: today's ranks/token {row['contiguous']['rtok']:.4f} matches an independent count")
            expect(cosel["rtok"] < 0.75 * row["contiguous"]["rtok"],
                   f"layer {layer}: on clustered routing co-selection cuts ranks/token {row['contiguous']['rtok']:.3f}"
                   f" -> {cosel['rtok']:.3f} (held out {row['holdout']['coselect']['rtok']:.3f})")  # fmt: skip

    for tree in halo_trees:
        check_halo_tree(tree, expect)

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2:])
    else:
        sys.exit(main())
