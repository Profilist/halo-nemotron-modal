"""Expert co-selection at training step 1, per EP MoE layer, recorded on the GPU and written once at exit.

Switched on by RECORD_PAIR_COUNTS=<dir> (unset: install() returns None and nothing is patched). The usercustomize
snippet beside this file (usercustomize_snippet.py) calls install() once Halo's
halo.distributed.expert_parallel.moe_layer.balancing_bias has executed. install() wraps
EPBalancingBiasMixin._record_expert_load, which EPMoELayerBase._dispatch_compute_combine calls with ``experts``, the
``[tokens, top_k]`` global (logical) expert ids this rank routes, before the dispatch.

What is counted: every call before the process's first optimizer step that also passes Halo's own guard for the
balancing counter, ``layer.training and counts_toward_expert_load()``. That guard counts the original pass of a
grad-driven forward once per microbatch and skips no-grad and eval forwards and the reentrant checkpoint's recompute,
which repeats the same routing. Unlike Halo's counter, the recorder does not need a balancing bias to exist, and it
counts every routed row, ignoring tree-packing token weights (rows are what DeepEP moves). It also skips calls made
during CUDA-graph capture or under torch.compile. The window closes at the first optimizer step after something was
recorded, through a global torch optimizer post-step hook. A step taken before training (a zero-LR state
materialization) does not close it. After that the wrapper costs one attribute check per call.

Per layer, kept on the layer's device and with no host sync during the step:
- ``pairs``: int64 [E, E], upper-triangular. pairs[a, b] with a < b is the number of tokens whose top-k holds both a
  and b, each unordered pair counted once per token. The diagonal and lower triangle are zero; the diagonal would only
  fill if a row repeated an expert. The sum is tokens * k * (k - 1) / 2.
- ``counts``: int64 [E], each expert's selections (rows routed to it), the same as the bias counter's step-1 counts.
- ``tokens``: rows routed (a host int, read off the shape).
- ``sample``: int16 [n, k], up to RECORD_PAIR_SAMPLE_TOKENS (default 4096) full top-k rows. They are evenly strided
  over the first counted forward's tokens (stride = tokens // 4096), so the sample spans every sequence of microbatch 1
  rather than the start of the first one. Later microbatches fill whatever room is left. Within a step every layer
  takes the same token positions.
- ids outside [0, E) count into ``invalid`` and drop out of pairs and counts. A top-k router never produces them.

Layer index = the order of the layer's first counted call in step 1, which for Nemotron-H is block order, the order of
named_ep_layers and of the counts recorder's rows.

At exit the process that recorded writes <dir>/pairs_rank<RANK>_pid<pid>.pt (torch.save, load with
weights_only=True). A process that recorded nothing writes nothing, and a forked child that inherited the state
writes nothing either.
"""

from __future__ import annotations

import atexit
import functools
import os
import socket
import sys
import time

import torch

ENV_DIR = "RECORD_PAIR_COUNTS"
ENV_SAMPLE = "RECORD_PAIR_SAMPLE_TOKENS"
DEFAULT_SAMPLE_TOKENS = 4096
FORMAT = "pair_counts/v1"
TARGET_MODULE = "halo.distributed.expert_parallel.moe_layer.balancing_bias"
TARGET_CLASS = "EPBalancingBiasMixin"
TARGET_METHOD = "_record_expert_load"
# Rows per scatter: caps the transient index tensors at CHUNK_ROWS * k(k-1)/2 * 8 B * ~3 (~12 MB at k=6).
CHUNK_ROWS = 32768


def _log(message: str) -> None:
    print(f"[pair_counts rank {os.environ.get('RANK', '0')}] {message}", file=sys.stderr, flush=True)


class _LayerState:
    __slots__ = ("index", "num_experts", "top_k", "pairs", "counts", "tokens", "calls", "sample", "filled", "stride",
                 "meta")  # fmt: skip


class PairRecorder:
    """Step-1 co-selection of every EP layer it is handed (``record``), closed by ``end_step``."""

    def __init__(self, out_dir: str, sample_tokens: int = DEFAULT_SAMPLE_TOKENS, counts_toward=None):
        self.out_dir = out_dir
        self.sample_tokens = max(0, int(sample_tokens))
        self.counts_toward = counts_toward or torch.is_grad_enabled
        self.states: dict[int, _LayerState] = {}  # id(layer) -> state
        self.layers: list = []  # strong refs, so no id is reused
        self.order: list[_LayerState] = []
        self.open = True
        self.optimizer_steps = 0
        self.closed_at_optimizer_step: int | None = None
        self.skipped = {"not_counted": 0, "capturing": 0, "compiling": 0}
        self.record_pid: int | None = None
        self.error: str | None = None
        self.installed_at = time.time()
        self._pair_index: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    # -- recording ------------------------------------------------------------------------------------------------
    def record(self, layer, experts: torch.Tensor) -> None:
        if not self.open:
            return
        if not getattr(layer, "training", True) or not self.counts_toward():
            self.skipped["not_counted"] += 1
            return
        if experts.is_cuda and torch.cuda.is_current_stream_capturing():
            self.skipped["capturing"] += 1
            return
        if _is_compiling():
            self.skipped["compiling"] += 1
            return
        try:
            self._accumulate(layer, experts)
        except Exception as error:  # noqa: BLE001  never take the launch down
            self.error = f"{type(error).__name__}: {error}"
            self.open = False
            _log(f"recording failed and is off for this process: {self.error}")

    def _state(self, layer, k: int, device: torch.device) -> _LayerState:
        state = self.states.get(id(layer))
        if state is not None:
            return state
        num_experts = int(getattr(layer, "num_experts"))
        state = _LayerState()
        state.index = len(self.order)
        state.num_experts = num_experts
        state.top_k = k
        bins = num_experts + 1  # the last bin takes ids outside [0, E)
        state.pairs = torch.zeros(bins * bins, dtype=torch.int64, device=device)
        state.counts = torch.zeros(bins, dtype=torch.int64, device=device)
        state.tokens = 0
        state.calls = 0
        sample_dtype = torch.int16 if num_experts < 32767 else torch.int32
        state.sample = torch.empty((self.sample_tokens, k), dtype=sample_dtype, device=device)
        state.filled = 0
        state.stride = None
        layer_top_k = getattr(layer, "top_k", None)
        state.meta = {
            "class": type(layer).__name__,
            "layer_top_k": int(layer_top_k) if isinstance(layer_top_k, int) else None,
            "ep_size": _int_attr(layer, "ep_size"),
            "ep_rank": _int_attr(layer, "ep_rank"),
            "experts_per_rank": _int_attr(layer, "experts_per_rank"),
            "layer_idx": _int_attr(layer, "layer_idx"),
        }
        if self.record_pid is None:
            self.record_pid = os.getpid()
        self.states[id(layer)] = state
        self.layers.append(layer)
        self.order.append(state)
        return state

    def _pairs_of(self, k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (k, str(device))
        if key not in self._pair_index:
            iu = torch.triu_indices(k, k, offset=1, device=device)
            self._pair_index[key] = (iu[0].contiguous(), iu[1].contiguous())
        return self._pair_index[key]

    def _accumulate(self, layer, experts: torch.Tensor) -> None:
        with torch.no_grad():
            ids = experts.detach()
            k = int(ids.shape[-1])
            ids = ids.reshape(-1, k)
            rows = int(ids.shape[0])
            state = self._state(layer, k, ids.device)
            if k != state.top_k:
                raise ValueError(f"layer {state.index} routed top-{k} after top-{state.top_k}")
            num_experts = state.num_experts
            bins = num_experts + 1
            e = ids.long()
            e = e.masked_fill((e < 0) | (e >= num_experts), num_experts)
            state.counts.scatter_add_(0, e.reshape(-1), torch.ones(rows * k, dtype=torch.int64, device=e.device))
            if k > 1 and rows:
                sorted_ids = e.sort(dim=1).values  # a <= b in every (i < j) position pair
                first, second = self._pairs_of(k, e.device)
                for start in range(0, rows, CHUNK_ROWS):
                    chunk = sorted_ids[start:start + CHUNK_ROWS]
                    flat = chunk[:, first].mul_(bins).add_(chunk[:, second]).reshape(-1)
                    state.pairs.scatter_add_(0, flat, torch.ones(flat.numel(), dtype=torch.int64, device=e.device))
            room = self.sample_tokens - state.filled
            if room > 0 and rows:
                stride = max(1, rows // room)
                take = min(room, (rows + stride - 1) // stride)
                state.sample[state.filled:state.filled + take].copy_(e[::stride][:take])
                state.filled += take
                if state.stride is None:
                    state.stride = stride
            state.tokens += rows
            state.calls += 1

    def end_step(self) -> None:
        """A global optimizer post-step hook: the first step after something was recorded ends step 1."""
        self.optimizer_steps += 1
        if self.open and self.order:
            self.open = False
            self.closed_at_optimizer_step = self.optimizer_steps

    # -- output ---------------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        layers = {}
        for state in self.order:
            bins = state.num_experts + 1
            pairs = state.pairs.view(bins, bins)
            counts = state.counts.cpu()
            layers[state.index] = {
                "pairs": pairs[: state.num_experts, : state.num_experts].cpu().clone(),
                "counts": counts[: state.num_experts].clone(),
                "tokens": state.tokens,
                "invalid": int(counts[state.num_experts]),
                "calls": state.calls,
                "sample": state.sample[: state.filled].cpu().clone(),
                "sample_stride": state.stride,
                "num_experts": state.num_experts,
                "top_k": state.top_k,
                **state.meta,
            }
        experts = {state.num_experts for state in self.order}
        top_ks = {state.top_k for state in self.order}
        first = self.order[0].meta if self.order else {}
        return {
            "format": FORMAT,
            "rank": int(os.environ.get("RANK", "0")),
            "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "time": time.time(),
            "installed_at": self.installed_at,
            "window": "training step 1: calls passing layer.training and counts_toward_expert_load() before the "
                      "first optimizer step",
            "closed": not self.open and self.closed_at_optimizer_step is not None,
            "closed_at_optimizer_step": self.closed_at_optimizer_step,
            "optimizer_steps": self.optimizer_steps,
            "skipped": dict(self.skipped),
            "error": self.error,
            "pairs_layout": "upper",
            "num_layers": len(self.order),
            "num_experts": experts.pop() if len(experts) == 1 else None,
            "top_k": top_ks.pop() if len(top_ks) == 1 else None,
            "ep_size": first.get("ep_size"),
            "experts_per_rank": first.get("experts_per_rank"),
            "sample_tokens": self.sample_tokens,
            "layers": layers,
        }

    def dump(self) -> str | None:
        if not self.order or self.record_pid != os.getpid():
            return None
        data = self.snapshot()
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"pairs_rank{data['rank']}_pid{data['pid']}.pt")
        torch.save(data, path + ".tmp")
        os.replace(path + ".tmp", path)
        return path

    def dump_safely(self) -> None:
        try:
            path = self.dump()
            if path:
                _log(f"wrote {path} ({len(self.order)} layers, closed={not self.open})")
        except Exception as error:  # noqa: BLE001
            _log(f"could not write the pair counts: {type(error).__name__}: {error}")


def _int_attr(obj, name: str) -> int | None:
    value = getattr(obj, name, None)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    check = getattr(compiler, "is_compiling", None)
    return bool(check()) if check is not None else False


def install(module=None, out_dir: str | None = None, sample_tokens: int | None = None) -> PairRecorder | None:
    """Wrap ``module.EPBalancingBiasMixin._record_expert_load`` (``module`` is Halo's balancing_bias, imported here when
    None) and register the step-end hook and the exit write. Returns the recorder, or None when RECORD_PAIR_COUNTS is
    unset. A second call returns the first recorder."""
    out_dir = out_dir or os.environ.get(ENV_DIR)
    if not out_dir:
        return None
    if module is None:
        import importlib

        module = importlib.import_module(TARGET_MODULE)
    cls = getattr(module, TARGET_CLASS)
    original = getattr(cls, TARGET_METHOD)
    if getattr(original, "_pair_recorder", None) is not None:
        return original._pair_recorder
    if sample_tokens is None:
        sample_tokens = int(os.environ.get(ENV_SAMPLE) or DEFAULT_SAMPLE_TOKENS)
    # The guard Halo's own counter reads, bound in balancing_bias's namespace; outside Halo (tests) a grad-enabled pass.
    counts_toward = getattr(module, "counts_toward_expert_load", None)
    if counts_toward is None:
        try:
            from halo.models.gradient_checkpointing import counts_toward_expert_load as counts_toward
        except ImportError:
            counts_toward = torch.is_grad_enabled
    recorder = PairRecorder(out_dir, sample_tokens, counts_toward)

    @functools.wraps(original)
    def _record_expert_load(self, indices, *args, **kwargs):
        if recorder.open:
            recorder.record(self, indices)
        return original(self, indices, *args, **kwargs)

    _record_expert_load._pair_recorder = recorder
    _record_expert_load._pair_original = original
    setattr(cls, TARGET_METHOD, _record_expert_load)

    from torch.optim.optimizer import register_optimizer_step_post_hook

    register_optimizer_step_post_hook(lambda optimizer, args, kwargs: recorder.end_step())
    atexit.register(recorder.dump_safely)
    if os.environ.get("RANK", "0") == "0":
        _log(f"recording step-1 expert co-selection into {out_dir} (sample {sample_tokens} rows per layer)")
    return recorder
