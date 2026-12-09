# rdna2-llm-bench

Speed tests, tuning notes and LoRA training results for local LLMs on an AMD RX 6700 XT (RDNA2) under Linux.

> **Status:** early. One result so far: LoRA training with Unsloth works on the card ([8 Dec 2026](results/2026-12-08-unsloth-training/README.md)). The llama.cpp tuning tests below are still planned.

## What it's for

Most llama.cpp tuning advice is written for NVIDIA cards or for newer AMD cards with matrix cores. RDNA2 cards like the RX 6700 XT (gfx1031, 12 GB) have neither, and they sit in an awkward spot for ROCm support. This repo measures what actually helps on one of them, with the same scripts every time and dated results, so other RDNA2 owners can compare against their own numbers.

It's a personal project: one card, one machine, real models in daily use.

## Needs

- Linux with the amdgpu driver and Mesa's RADV Vulkan driver
- An AMD RDNA2 GPU (tested on an RX 6700 XT, 12 GB)
- llama.cpp built with Vulkan, and optionally a HIP (ROCm) build to compare
- Python 3 (3.13 from uv for the training scripts)
- For the training scripts, [uv](https://github.com/astral-sh/uv) and about 15 GB of disk

## Install

The llama.cpp tests need only your own llama.cpp build. The training scripts in `bench/unsloth/` need a Python environment with ROCm PyTorch and Unsloth, pinned to the versions that worked here:

```sh
git clone https://github.com/CassieFox23/rdna2-llm-bench
cd rdna2-llm-bench
uv python install 3.13
uv venv --python "$(uv python find --managed-python 3.13)" .venv
uv pip install --python .venv/bin/python \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/rocm7.1 \
    --index-strategy unsafe-best-match \
    -r bench/unsloth/requirements.lock.txt --overrides bench/unsloth/torch-pins.txt
```

Why uv's own Python, why both indexes, and what the pins are for: see the [8 Dec result](results/2026-12-08-unsloth-training/README.md#install).

## Use

Check that the card can run the training stack (about a minute):

```sh
HSA_OVERRIDE_GFX_VERSION=10.3.0 UNSLOTH_DISABLE_STATISTICS=1 .venv/bin/python bench/unsloth/check_card.py
```

It prints one JSON report. On an RX 6700 XT, the parts that matter read:

```json
"triton": {"version": "3.7.1", "add": {"ok": true, "max_err": 0.0}, "dot": {"ok": true, "max_err": 0.031}},
"bitsandbytes": {"version": "0.50.2", "ok": true, "rel_err_vs_fp16": 0.0922},
"unsloth": {"version": "2026.11.13", "imported": true}
```

The tiny training proof, on a local copy of the model:

```sh
.venv/bin/hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
HSA_OVERRIDE_GFX_VERSION=10.3.0 UNSLOTH_DISABLE_STATISTICS=1 HF_HUB_OFFLINE=1 \
    .venv/bin/python bench/unsloth/tiny_proof.py models/Qwen3.5-0.8B outputs/tiny-proof
```

`HSA_OVERRIDE_GFX_VERSION=10.3.0` makes a gfx1031 card run PyTorch's gfx1030 kernels; `UNSLOTH_DISABLE_STATISTICS=1` stops Unsloth's usage ping to Hugging Face and 8.8.8.8 on each model load.

## Planned tests

1. **Prompt cache in RAM** (`--cache-ram`): how much system RAM the server's prompt cache takes, and what capping it costs.
2. **`RADV_PERFTEST=nogttspill`:** whether it changes speed or stability when VRAM is nearly full.
3. **Batch sizes** (`-b`, `-ub`) for a Mixture-of-Experts model with experts offloaded to the CPU: prompt speed against VRAM.
4. **CPU threads** (`-t`) for the offloaded experts.
5. **Speculative decoding:** built-in MTP heads alone, and stacked with n-gram drafting.
6. **Vulkan against HIP:** the same model and settings on both backends, read and write speed.

Other engines may be compared later with the same scripts.

## Results

- [2026-12-08: Unsloth LoRA training](results/2026-12-08-unsloth-training/README.md): a LoRA trains on Qwen3.5-0.8B with Unsloth on ROCm, exports to GGUF and works in llama.cpp. The install recipe, three traps, a card check and the first numbers.

## Layout

- `bench/`: the test scripts (`bench/unsloth/` for training)
- `results/<date>-<topic>/`: raw output and a short summary for each run

## Help

Open a GitHub issue, with your card, OS and versions. Security problems go through [SECURITY.md](SECURITY.md).

## Contributing

Not open to contributions yet. How AI is used here, and what an issue needs: [AI_POLICY.md](AI_POLICY.md). What the scripts touch and the usual caveats: [DISCLAIMER.md](DISCLAIMER.md).

## Credits

The scripts use [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [Unsloth](https://github.com/unslothai/unsloth) (Apache-2.0 core), [PyTorch](https://pytorch.org) and [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes). Test models are named in each result with their licences.

## Licence

GPL-3.0, held by Cassie_Fox. See [LICENSE](LICENSE).
