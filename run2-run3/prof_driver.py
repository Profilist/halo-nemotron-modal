"""Run scripts/training/sft.py with phase labels and a lean torch profiler (profile of f5619c3b, Dec 5; the Dec 4
labels plus the routing-sort replay, the fused top-k router, the residual row sum and each block's recompute-plan state;
the new Mamba and MoE kernels are told apart by name in analyze_step.py).

Labels (record_function, read by analyze_step.py):
  blk.mamba / blk.attn / blk.moe / blk.mlp    each decoder block (its norm, mixer and residual), eager passes and
                                              the CUDA-graph replays of short blocks (checkpoint_graphs' run)
  mix.mamba / mix.attn                        the mixer inside the block
  mamba.convscan / mamba.out_proj / mamba.gnorm  pieces of the fused Mamba forward
  moe.* (router, shared, act, gemm_*, sort, permute, unpermute, load_count, grad_sync, layer) as the MoE session's
  moe.latent                                  the Nemotron MoE's fc1/fc2 latent projections around the routed path
  moe.ffn                                     the quack expert FFN (forward; its backward node carries it too)
  moe.q_up / moe.q_down / moe.q_dact / moe.q_dgrad / moe.q_wgrad   its GEMMs by role (moe_expert_ffn's configs)
  moe.unpermute                               its gather-reduce of the expert rows (forward) and of dX (backward)
  moe.wgrad_deferred                          weight gradients deferred to the dispatch's backward (under the combine)
  graph.replay                                a block's CUDA-graph replay (inside blk.*; eager fallbacks lack it)
  moe.sort_replay / moe.router_topk / moe.row_sum   the recompute's re-sort of new weights, the fused top-k select,
                                              the residual + routed sum of a row-strided combine view
  plan.unchecked / plan.keep / plan.recompute the block's recompute-plan state at the call (inside blk.*)
  loss.flce                                   Liger's fused LM head + cross-entropy (forward and backward)
  clip                                        the EP global-norm clip (grad sweep, norm)
Repo labels already present: ep.dispatch / ep.combine / ep.expert_compute, FSDP::*, Optimizer.step#*, grad_sync.*.

Usage (inside the image): torchrun ... prof_driver.py <config.yaml> [--key=value ...]
Nothing in the repo changes: every label is a wrapper installed here before the script builds the model.
"""

import functools
import os
import inspect
import runpy
import sys

from torch.profiler import record_function


def _label(name, fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with record_function(name):
            return fn(*args, **kwargs)

    return wrapped


class _ApplyShim:
    def __init__(self, cls, name):
        self.cls, self.name = cls, name

    def apply(self, *args):
        with record_function(self.name):
            return self.cls.apply(*args)


def _block_label(block) -> str:
    mixer = type(getattr(block, "mixer", None)).__name__
    if "Mamba" in mixer:
        return "blk.mamba"
    if "Attention" in mixer:
        return "blk.attn"
    if "MoE" in mixer or "Moe" in mixer:
        return "blk.moe"
    if "MLP" in mixer:
        return "blk.mlp"
    return "blk.other"


def install_labels():
    import transformers.models.nemotron_h.modeling_nemotron_h as nm
    from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction as flce

    import halo.models.families.nemotron_h as hnh
    from halo.callbacks.torch_profiler import TorchProfilerCallback
    from halo.distributed.expert_parallel.families import nemotron_h as fam
    from halo.distributed.expert_parallel.moe_layer import compute, grad_sync
    from halo.models import checkpoint_graphs
    from halo.models.gradient_checkpointing import patch_layer_forward
    from halo.trainers.parallelism.grad_clipping import GradientClippingMixin

    kw = TorchProfilerCallback.__init__.__kwdefaults__
    # NEXT8_STACKS=1 (the profstack kind): Python stacks too, to split the host glue by caller.
    stacks = os.environ.get("NEXT8_STACKS") == "1"
    kw.update(record_shapes=False, profile_memory=False, with_stack=stacks, export_memory_timeline=False)

    # MoE phases (the MoE session's labels).
    layer = fam.EPNemotronHMoELayer
    layer.forward = _label("moe.layer", layer.forward)
    # Since bada59ee forward routes through _route_for_dispatch, which calls _route_hidden_states on some paths: label
    # the outer one only, so the router counts once.
    if hasattr(layer, "_route_for_dispatch"):
        layer._route_for_dispatch = _label("moe.router", layer._route_for_dispatch)
    else:
        layer._route_hidden_states = _label("moe.router", layer._route_hidden_states)
    layer._shared_expert_output = _label("moe.shared", layer._shared_expert_output)
    layer._expert_activation = _label("moe.act", layer._expert_activation)
    layer._record_expert_load = _label("moe.load_count", layer._record_expert_load)
    layer._gate_scaled_activation = _label("moe.act", layer._gate_scaled_activation)
    orig_proj = compute.EPExpertComputeMixin._expert_proj

    @functools.wraps(orig_proj)
    def proj(self, x, attr, *args, **kwargs):
        with record_function(f"moe.gemm_{attr}"):
            return orig_proj(self, x, attr, *args, **kwargs)

    layer._expert_proj = proj
    compute.sort_routing_by_expert = _label("moe.sort", compute.sort_routing_by_expert)
    compute.gate_scaled = _label("moe.act", compute.gate_scaled)
    compute.MoEGatherPermute = _ApplyShim(compute.MoEGatherPermute, "moe.permute")
    compute.MoEWeightedUnpermute = _ApplyShim(compute.MoEWeightedUnpermute, "moe.unpermute")
    orig_build = grad_sync.build_dp_average_grad_hook
    grad_sync.build_dp_average_grad_hook = lambda cfg: _label("moe.grad_sync", orig_build(cfg))


    # The Nemotron MoE's latent projections around the routed path (replaces the family's override, same calls).
    # ``under`` (the shared expert under the combine, 2b1b866e+) passes through as the family's override does.
    def latent_dispatch_compute_combine(self, flat, experts, weights, input_dtype, under=None):
        with record_function("moe.latent"):
            x = self.fc1_latent_proj(flat)
        if under is None:
            routed, shared = super(layer, self)._dispatch_compute_combine(x, experts, weights, input_dtype), None
        else:
            routed, shared = super(layer, self)._dispatch_compute_combine(x, experts, weights, input_dtype, under=under)
        with record_function("moe.latent"):
            out = self.fc2_latent_proj(routed)
        return out if under is None else (out, shared)

    assert "fc1_latent_proj" in inspect.getsource(layer._dispatch_compute_combine)
    # A changed signature fails the install (the launch then runs unlabelled) instead of every rank mid-run.
    assert list(inspect.signature(layer._dispatch_compute_combine).parameters) == list(
        inspect.signature(latent_dispatch_compute_combine).parameters
    ), inspect.signature(layer._dispatch_compute_combine)
    layer._dispatch_compute_combine = latent_dispatch_compute_combine

    # The quack expert FFN: the call, each GEMM by the role of its pinned config, its gather-reduces.
    from halo.kernels import deferred_weight_grads as dwg
    from halo.kernels import moe_expert_ffn as mef

    compute.expert_ffn = _label("moe.ffn", compute.expert_ffn)

    roles: dict[int, str] = {}

    def role_of(config) -> str:
        if id(config) not in roles:
            import torch

            for role, c in (mef._configs(torch.cuda.get_device_capability()) or {}).items():
                roles[id(c)] = role
        return roles.get(id(config), "other")

    orig_gemm, orig_epi = mef._gemm, mef._epilogue_gemm

    @functools.wraps(orig_gemm)
    def gemm(a, b, out, config, **kwargs):
        with record_function(f"moe.q_{role_of(config)}"):
            return orig_gemm(a, b, out, config, **kwargs)

    @functools.wraps(orig_epi)
    def epilogue_gemm(mod, a, b, c, out, config, *args, **kwargs):
        with record_function(f"moe.q_{role_of(config)}"):
            return orig_epi(mod, a, b, c, out, config, *args, **kwargs)

    mef._gemm, mef._epilogue_gemm = gemm, epilogue_gemm
    mef.gather_reduce_rows = _label("moe.unpermute", mef.gather_reduce_rows)
    # Every deferred weight gradient runs through _run (taken under the combine, or at the backward's end).
    dwg._run = _label("moe.wgrad_deferred", dwg._run)

    # Dec 5: the routing-sort replay, the fused top-k router, the residual row sum.
    from halo.distributed.expert_parallel.moe_layer import shared_experts_layer
    from halo.models import gradient_checkpointing as gcm

    compute.replay_routing_sort = _label("moe.sort_replay", compute.replay_routing_sort)
    shared_experts_layer.topk_select = _label("moe.router_topk", shared_experts_layer.topk_select)
    gcm.row_sum = _label("moe.row_sum", gcm.row_sum)

    # Nemotron-H patches first (idempotent), so the labels wrap Halo's forwards.
    hnh.apply_nemotron_h_patches()
    for cls_name, label in (("NemotronHMamba2Mixer", "mix.mamba"), ("NemotronHAttention", "mix.attn")):
        cls = getattr(nm, cls_name)
        cls.forward = _label(label, cls.forward)
    hnh.mamba2_conv_scan = _label("mamba.convscan", hnh.mamba2_conv_scan)
    hnh.output_projection = _label("mamba.out_proj", hnh.output_projection)
    hnh.gated_rms_norm = _label("mamba.gnorm", hnh.gated_rms_norm)

    # Each block: its forward runs inside the checkpoint (first pass and recompute) ...
    block_cls = nm.NemotronHBlock
    outer = block_cls.forward

    from halo.models.gradient_checkpointing import layer_recompute

    def plan_label(block) -> str:
        """The block's recompute-plan state: unchecked (checkpointing off), keep (its first pass keeps for the
        recompute, the layer or a unit of it), else recompute."""
        if not getattr(block, "gradient_checkpointing", True):
            return "plan.unchecked"
        state = layer_recompute(block)
        if state.keeps or any(unit.keeps for unit in state.units.values()):
            return "plan.keep"
        return "plan.recompute"

    @functools.wraps(outer)
    def block_forward(self, *args, **kwargs):
        with record_function(_block_label(self)), record_function(plan_label(self)):
            return outer(self, *args, **kwargs)

    patch_layer_forward(block_cls, block_forward)
    # ... and a graphed block's replays launch from checkpoint_graphs' run, outside that forward.
    orig_run = checkpoint_graphs._LayerGraphs.run

    @functools.wraps(orig_run)
    def run(self, call, inner):
        owner = self.layer()
        with record_function(_block_label(owner) if owner is not None else "blk.other"):
            return orig_run(self, call, inner)

    checkpoint_graphs._LayerGraphs.run = run
    # ... and an MoE block's collective replays (sync-free dispatch) through run_collective.
    orig_collective = checkpoint_graphs._LayerGraphs.run_collective

    @functools.wraps(orig_collective)
    def run_collective(self, call, hooks, eager):
        owner = self.layer()
        with record_function(_block_label(owner) if owner is not None else "blk.other"):
            return orig_collective(self, call, hooks, eager)

    checkpoint_graphs._LayerGraphs.run_collective = run_collective
    # A replay itself (first pass; its backward node carries the label through the flow arrows).
    checkpoint_graphs._GraphedCheckpoint = _ApplyShim(checkpoint_graphs._GraphedCheckpoint, "graph.replay")

    # LM head + loss, and the global-norm clip.
    flce.forward = staticmethod(_label("loss.flce", flce.forward))
    flce.backward = staticmethod(_label("loss.flce", flce.backward))
    orig_clip = GradientClippingMixin._global_norm_clip

    @functools.wraps(orig_clip)
    def global_norm_clip(self, *args, **kwargs):
        return _label("clip", orig_clip(self, *args, **kwargs))

    GradientClippingMixin._global_norm_clip = global_norm_clip


if __name__ == "__main__":
    install_labels()
    sys.argv = ["scripts/training/sft.py", *sys.argv[1:]]
    runpy.run_path("scripts/training/sft.py", run_name="__main__")
