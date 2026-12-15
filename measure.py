"""Run per device with base first on PYTHONPATH. Candidate module is imported by path."""

import importlib.util
import json
import statistics
import sys
import time

import torch
import torch_npu
from vllm_omni.diffusion.layers import indexed_modulation as ref

spec = importlib.util.spec_from_file_location(
    "im_candidate", "src/vllm_omni/diffusion/layers/indexed_modulation.py"
)
cand = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cand
spec.loader.exec_module(cand)
assert "/base/" in ref.__file__
rank = int(sys.argv[1])
print(rank, torch.npu.get_device_name(0))
torch.manual_seed(42 + rank)


@torch.inference_mode()
def run(rows, pattern):
    d = 5376
    residual = torch.randn(rows, d, device="npu", dtype=torch.bfloat16)
    branch = torch.randn_like(residual)
    weight = (1 + 0.1 * torch.randn(d, device="npu")).bfloat16()
    gate, shift, scale = (
        (0.3 * torch.randn(6, 3 * d, device="npu")).bfloat16().chunk(3, 1)
    )
    indices = torch.randint(0, 6, (rows, 2), device="npu")[:, 0]
    if pattern == "grouped":
        indices = (torch.arange(rows, device="npu") * 6) // rows
    args = residual, gate, branch, weight, shift, scale, indices, 1e-5
    assert cand.indexed_modulation_quant_supported(residual)

    def old():
        r, y = ref.indexed_gate_rms_norm_scale_shift(*args)
        return (r, *torch_npu.npu_dynamic_quant(y))

    def new():
        return cand.indexed_gate_rms_norm_scale_shift_quant(*args)

    a = old()
    b = new()
    neq = [int((x != y).sum()) for x, y in zip(a, b)]
    dif = [(x.float() - y.float()).abs().max().item() for x, y in zip(a, b)]
    del a, b
    times = [[], []]
    peaks = []
    for fn in (old, new):
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        base = torch.npu.memory_allocated()
        fn()
        torch.npu.synchronize()
        peaks.append(torch.npu.max_memory_allocated() - base)
    for j in range(7):
        for slot in [j % 2, 1 - j % 2]:
            fn = (old, new)[slot]
            torch.npu.synchronize()
            t = time.perf_counter()
            for _ in range(20):
                fn()
            torch.npu.synchronize()
            times[slot].append((time.perf_counter() - t) * 50)
    print(
        json.dumps(
            dict(
                rank=rank,
                rows=rows,
                pattern=pattern,
                errors=neq,
                maxdiff=dif,
                peak=peaks,
                ms=[statistics.median(t) for t in times],
                samples=times,
            )
        ),
        flush=True,
    )


for rows in (4808, 10752, 15120):
    for pattern in ("grouped", "random"):
        run(rows, pattern)
