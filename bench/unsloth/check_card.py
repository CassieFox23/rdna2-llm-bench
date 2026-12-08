#!/usr/bin/env python3
"""One-minute check that this card can run Unsloth's stack: PyTorch sees the GPU, Triton compiles
and runs two kernels (an add and a tl.dot matmul), bitsandbytes runs a 4-bit layer, and unsloth
imports. Prints one JSON report. Run with HSA_OVERRIDE_GFX_VERSION=10.3.0 UNSLOTH_DISABLE_STATISTICS=1."""
import json
import os
import sys
import traceback


def err(e):
    return f"{type(e).__name__}: {e}"[:300]


report = {"env": {k: os.environ.get(k) for k in ("HSA_OVERRIDE_GFX_VERSION", "UNSLOTH_DISABLE_STATISTICS")}}

import torch

report["torch"] = {"version": torch.__version__, "hip": torch.version.hip,
                   "gpu": torch.cuda.is_available()}
if not torch.cuda.is_available():
    print(json.dumps(report, indent=1))
    sys.exit(1)
props = torch.cuda.get_device_properties(0)
report["torch"].update({"device": props.name, "arch": getattr(props, "gcnArchName", None),
                        "vram_gib": round(props.total_memory / 2**30, 2),
                        "bf16": torch.cuda.is_bf16_supported()})
a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
report["torch"]["fp16_matmul_ok"] = bool(torch.isfinite(a @ a).all())

try:
    import triton
    import triton.language as tl

    report["triton"] = {"version": triton.__version__}

    @triton.jit
    def add_kernel(x, y, out, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(out + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)

    x = torch.randn(4096, device="cuda", dtype=torch.float16)
    y = torch.randn_like(x)
    o = torch.empty_like(x)
    try:
        add_kernel[(triton.cdiv(4096, 1024),)](x, y, o, 4096, BLOCK=1024)
        torch.cuda.synchronize()
        report["triton"]["add"] = {"ok": bool(torch.allclose(o, x + y)), "max_err": float((o - (x + y)).abs().max())}
    except Exception as e:
        report["triton"]["add"] = {"ok": False, "error": err(e)}

    @triton.jit
    def matmul_kernel(a, b, c, M, N, K, sam, sak, sbk, sbn, scm, scn,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm, pn = tl.program_id(0), tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            av = tl.load(a + rm[:, None] * sam + (k + rk)[None, :] * sak)
            bv = tl.load(b + (k + rk)[:, None] * sbk + rn[None, :] * sbn)
            acc += tl.dot(av, bv)
        tl.store(c + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.float16))

    M = N = K = 512
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    try:
        matmul_kernel[(M // 64, N // 64)](A, B, C, M, N, K, *A.stride(), *B.stride(), *C.stride(),
                                          BM=64, BN=64, BK=32)
        torch.cuda.synchronize()
        ref = A.float() @ B.float()
        report["triton"]["dot"] = {"ok": bool(torch.allclose(C.float(), ref, atol=0.5, rtol=0.02)),
                                   "max_err": float((C.float() - ref).abs().max())}
    except Exception as e:
        report["triton"]["dot"] = {"ok": False, "error": err(e)}
except Exception as e:
    report["triton"] = {"error": err(e)}

try:
    import bitsandbytes as bnb

    lin = torch.nn.Linear(256, 256, bias=False, dtype=torch.float16)
    q = bnb.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.float16, quant_type="nf4")
    q.weight = bnb.nn.Params4bit(lin.weight.data.clone(), requires_grad=False, quant_type="nf4")
    q = q.cuda()
    xin = torch.randn(8, 256, device="cuda", dtype=torch.float16)
    out = q(xin)
    ref = xin @ lin.weight.data.cuda().T
    rel = float((out.float() - ref.float()).norm() / ref.float().norm())
    report["bitsandbytes"] = {"version": bnb.__version__, "ok": bool(torch.isfinite(out).all()) and rel < 0.2,
                              "rel_err_vs_fp16": round(rel, 4)}
except Exception as e:
    report["bitsandbytes"] = {"ok": False, "error": err(e)}

try:
    import unsloth

    report["unsloth"] = {"version": getattr(unsloth, "__version__", None), "imported": True}
except Exception as e:
    report["unsloth"] = {"imported": False, "error": err(e), "trace": traceback.format_exc()[-600:]}

print(json.dumps(report, indent=1))
