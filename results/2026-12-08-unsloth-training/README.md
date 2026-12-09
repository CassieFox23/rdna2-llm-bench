# Unsloth LoRA training on an RX 6700 XT, 8 Dec 2026

A LoRA trains on an RX 6700 XT with [Unsloth](https://github.com/unslothai/unsloth) on Linux, and the result exports to a GGUF that works in llama.cpp. This is a small first proof, not a benchmark: one tiny model and one tiny task.

Unsloth's issue tracker shows people trying RX 6000 cards ([#17147](https://github.com/unslothai/unsloth/issues/17147), an RX 6700 XT in the Docker image; [#7922](https://github.com/unslothai/unsloth/issues/7922), training on an RX 6600-class card). No finished training run on a 6700 XT published with its numbers turned up (Unsloth's GitHub issues and a web search on 8 Dec; Reddit and Discord not checked), so here's one.

## The machine

| Part | What |
|---|---|
| GPU | AMD Radeon RX 6700 XT, 12 GB (gfx1031, RDNA2) |
| CPU, RAM | Ryzen 9 5900X, 31 GiB usable |
| OS | Nobara 44 (Fedora-based), kernel 7.3.7, amdgpu driver |
| Python | uv's own CPython 3.13.18 |
| Stack | PyTorch 2.13.0+rocm7.1, Triton 3.7.1 (`triton-rocm`), bitsandbytes 0.50.2, Unsloth and unsloth-zoo 2026.11.13, transformers 5.17.0, TRL 1.15.0, PEFT 0.22.0 |
| llama.cpp | Vulkan build at commit a105b1924 (5 Dec 2026) |

The PyTorch wheels bring their own ROCm libraries. Fedora's ROCm 7.1.1 packages were installed too; 7.1 was picked to match them, as Unsloth's AMD guide asks.

## Install

The full recipe, with the exact versions, is in [`bench/unsloth/`](../../bench/unsloth): a lock file and a pins file. In order:

1. `uv python install 3.13`, then a venv on that Python.
2. PyTorch from PyTorch's ROCm 7.1 index: `torch==2.13.0+rocm7.1` and `torchvision==0.28.0+rocm7.1`.
3. `unsloth[amd]` with `--overrides torch-pins.txt`, so PyPI's CUDA PyTorch can't replace the ROCm one.
4. Every run with `HSA_OVERRIDE_GFX_VERSION=10.3.0` and `UNSLOTH_DISABLE_STATISTICS=1`.

**Three traps hit on the way:**

- **Triton needs `Python.h`.** Triton builds a small C helper on first use. With Fedora's Python 3.13 and no `python3.13-devel`, every kernel failed with `fatal error: Python.h: No such file or directory`. uv's own Python ships the headers.
- **uv's "exclude newer than" setting** (here, a 7-day cutoff in uv's config) dropped every file on PyTorch's index, which lists packages like `filelock` with no upload date, so resolving failed. What worked was PyPI as the main index, PyTorch's ROCm index as an extra, and `--index-strategy unsafe-best-match`. torch then comes from PyTorch and its other dependencies from PyPI.
- **The override.** The PyTorch wheels carry gfx1030 kernels, not gfx1031. `HSA_OVERRIDE_GFX_VERSION=10.3.0` makes the card present itself as gfx1030.

No torchaudio: PyTorch's ROCm 7.1 index has no build of it for 2.13 (its newest there is 2.11). Text training doesn't need it.

## Card check

[`check_card.py`](../../bench/unsloth/check_card.py), raw output in [`card-check.json`](card-check.json):

| Part | Result |
|---|---|
| PyTorch | sees the card as gfx1030, 11.98 GiB; an FP16 matmul is fine |
| Triton 3.7.1 | an add kernel exact; a `tl.dot` matmul within 0.031 of PyTorch |
| bitsandbytes 0.50.2 | an NF4 4-bit layer runs, 9.2% relative error against FP16 on random weights |
| Unsloth | imports |

An earlier attempt on 7 Dec with PyTorch 2.15 + ROCm 10.0 and Triton 3.9 couldn't compile even a basic matmul for this card (`PassManager::run failed`). The older stack above works.

PyTorch on its own says BF16 is supported, but Unsloth turns BF16 off for every gfx10 card, since gfx10 claims BF16 it can't really do (`arch_lacks_bf16` in `unsloth/device_type.py`). Unsloth also lists Qwen3.5 as a model that breaks in FP16 ("GDN layers NaN on fp16", `FORCE_FLOAT32` in unsloth-zoo), so it trains Qwen3.5 in float32 here. Its log on the run below says so: "Bfloat16 = FALSE" and "Switching to float32 training since model cannot work with float16".

## Tiny proof

[`tiny_proof.py`](../../bench/unsloth/tiny_proof.py), raw output in [`tiny-proof.json`](tiny-proof.json).

- **Base model:** `Qwen/Qwen3.5-0.8B` (Apache-2.0), the official weights, loaded in 4-bit.
- **Task:** 340 made-up questions like "What is 451 plus 65?", each answered `🦊 516` (31 tokens per example with the chat template). The base model never answers in that shape, so it's an easy habit to check.
- **Training:** LoRA rank 16, 60 steps, batch 2 × 4 gradient accumulation, learning rate 2e-4.
- **Check:** 20 held-out questions, greedy decoding.

| Measure | Result |
|---|---|
| Held-out answers in the `🦊 <sum>` shape after training | 20 of 20, every sum right |
| Same questions on the exported f16 GGUF in llama-server (Vulkan) | 20 of 20 |
| Loss | 2.27 at step 5, 0.40 to 0.44 from step 15 on |
| Model load | 15.8 s |
| Training, 60 steps | 145 s: step 1 about 105 s, then about 0.7 s a step |
| Merge to 16-bit | 3.6 s |
| GGUF export, f16, 1.56 GB | 15 s (llama.cpp's `convert_hf_to_gguf.py`) |
| VRAM, PyTorch's peak during training | 1,696 MiB reserved |
| VRAM, whole card from sysfs | 1,576 MiB idle, 4,793 MiB peak somewhere in the run |

**A second run** the same evening, from a fresh clone following the repo README's install and use steps: the same 20 of 20 after training, loss 0.5942 again (same seed), 140 s of training, PyTorch's peak 1,696 MiB again. The whole-card peak was 5,360 MiB that time, against 4,793 the first; that number includes whatever else was on the card, so it moves between runs.

**Where the adapters landed.** Qwen3.5 mixes 6 full-attention layers with 18 linear-attention (Gated DeltaNet) layers. With the usual target list (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), adapters attached to the MLP in all 24 layers but to attention only in the 6 full-attention layers. The linear-attention layers' projections have other names, so they got none.

## What this doesn't show

- **Real workloads.** The examples were 31 tokens long. VRAM and speed for real-length examples and bigger models (4B, 9B) are still to be measured.
- **Quantised GGUFs.** Only the f16 export was tested.
- **Where the whole-card peak happened.** It covers loading, both rounds of questions, training and the merge; which one peaked wasn't recorded.
- **Why step 1 took ~100 s.** It did in both runs (105 s, then 97 s), and the second time Triton's kernel cache was already filled, so it isn't just Triton compiling. The cause is unknown.
- **A "before" score.** The base model was asked first, but its replies weren't saved. It never writes the 🦊 shape, so the proof is the after score plus the GGUF repeat.
