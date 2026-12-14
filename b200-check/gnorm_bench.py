"""Time the gated RMS norm's backward in one tree (PYTHONPATH picks it) and save its outputs for a bitwise comparison
across trees: Lightning's Mamba norm (4096 features in groups of 512, the gate a view into wider rows as the mixer
splits it), bf16, at the token counts of the row's points.

  PYTHONPATH=/code python gnorm_bench.py <out.pt> <label>
"""

import json
import sys

import torch

from halo.kernels import gated_rms_norm as module

out_path, label = sys.argv[1], sys.argv[2]
device = torch.device("cuda")
FEATURES, GROUP, EPS = 4096, 512, 1e-5
results, saved = {}, {}
for rows in (1024, 4096, 8192, 16384, 32768):
    g = torch.Generator(device=device).manual_seed(rows)
    x = torch.randn(1, rows, FEATURES, generator=g, device=device).bfloat16().requires_grad_(True)
    wide = torch.randn(1, rows, FEATURES + 64, generator=g, device=device).bfloat16()
    gate_leaf = wide.clone().requires_grad_(True)
    gate = gate_leaf[..., :FEATURES]
    weight = (1.0 + 0.1 * torch.randn(FEATURES, generator=g, device=device)).bfloat16().requires_grad_(True)
    dout = torch.randn(1, rows, FEATURES, generator=g, device=device).bfloat16()
    out = module.gated_rms_norm(x, gate, weight, eps=EPS, group_size=GROUP)
    grads = torch.autograd.grad(out, (x, gate_leaf, weight), dout, retain_graph=True)
    saved[rows] = [out.detach().cpu()] + [t.detach().cpu() for t in grads]
    for _ in range(10):
        torch.autograd.grad(out, (x, gate_leaf, weight), dout, retain_graph=True)
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            torch.autograd.grad(out, (x, gate_leaf, weight), dout, retain_graph=True)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 50 * 1e3)
    rows_flat = x.reshape(-1, FEATURES)
    gluon = module._uses_gluon_backward(dout.reshape(-1, FEATURES), rows_flat, gate.reshape(-1, FEATURES), GROUP)
    results[rows] = {"us_median": sorted(times)[2], "us_all": [round(t, 2) for t in times], "gluon": bool(gluon)}
    print(f"[gnorm {label}] rows {rows}: backward (autograd.grad incl. the wide-gate grad) {sorted(times)[2]:.2f} us "
          f"median of 5x50, gluon={gluon}", flush=True)
torch.save(saved, out_path)
print(f"[gnorm {label}] RESULT {json.dumps(results)}", flush=True)
