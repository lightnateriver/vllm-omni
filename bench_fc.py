"""Compare ordinary and fused FC1 input preparation on the same candidate checkout."""

import importlib.util
import json
import statistics
import sys
import time

import torch
import torch_npu
from vllm_omni.diffusion.layers import indexed_modulation as ref
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MergedColumnParallelLinear,
    MiniMaxH3MLP,
)
from vllm_omni.quantization.int8_config import (
    DiffusionInt8Config,
    NPUInt8OnlineLinearMethod,
)

spec = importlib.util.spec_from_file_location(
    "im_candidate", "src/vllm_omni/diffusion/layers/indexed_modulation.py"
)
cand = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cand
spec.loader.exec_module(cand)
assert "/src/" in ref.__file__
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
    fc1 = MergedColumnParallelLinear.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(fc1)
    fc1.quant_method = NPUInt8OnlineLinearMethod(DiffusionInt8Config())
    fc1.gather_output = False
    fc1.bias = None
    fc1.custom_op = None
    fc1.return_bias = True
    fc1.skip_bias_add = False
    fc1.tp_size = 1
    weight_codes, fc1.weight_scale = torch_npu.npu_dynamic_quant(
        0.01 * torch.randn(28672, 5376, dtype=torch.bfloat16, device="npu")
    )
    fc1.weight = weight_codes.t().contiguous()
    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fc1 = fc1
    assert mlp.can_consume_quantized_input()

    def old():
        r, y = ref.indexed_gate_rms_norm_scale_shift(*args)
        return r, fc1(y)[0]

    def new():
        if (
            cand.indexed_modulation_quant_supported(residual)
            and mlp.can_consume_quantized_input()
        ):
            r, q, s = cand.indexed_gate_rms_norm_scale_shift_quant(*args)
            return r, fc1.quant_method.apply_quantized(fc1, q, s, torch.bfloat16)
        raise AssertionError("unexpected fallback")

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
            for _ in range(10):
                fn()
            torch.npu.synchronize()
            times[slot].append((time.perf_counter() - t) * 100)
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
    for pattern in ("grouped",):
        run(rows, pattern)
