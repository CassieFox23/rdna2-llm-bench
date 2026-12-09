# rdna2-llm-bench

Speed tests, tuning notes and LoRA training results for local LLMs on an AMD RX 6700 XT (RDNA2) under Linux.

> **Status:** early. One result so far: LoRA training with Unsloth works on the card ([8 Dec 2026](results/2026-12-08-unsloth-training/README.md)). The llama.cpp tuning tests are planned but not run yet. To repeat the training test on your own card, start at [Install](#install).

## What it's for

Most llama.cpp tuning advice is written for NVIDIA cards, or for newer AMD cards with matrix cores (parts of the chip built for the matrix maths that LLMs run on). RDNA2 cards like the RX 6700 XT (gfx1031, 12 GB) have no matrix cores. They also aren't officially supported by ROCm, AMD's software for running compute work on its GPUs: AMD's [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) lists no RX 6000 card (checked December 2026), and its only RDNA2 entries are Radeon PRO cards.

This repo tests two things on one of these cards and measures them:

- **Running models** with llama.cpp: which settings make them faster or let them use less memory.
- **Training a LoRA** (Low-Rank Adaptation): a small add-on that teaches a model a new habit or skill without retraining the whole model. The trained model can then be saved as a GGUF file, the model format llama.cpp reads.

It uses the same scripts for every test and puts a date on every result, so other RDNA2 owners can compare their own numbers.

It's a personal project: one card, one machine, real models in daily use.

## Needs

- Linux with the amdgpu driver and Mesa's RADV Vulkan driver
- An AMD RDNA2 GPU (tested on an RX 6700 XT, 12 GB)
- llama.cpp built with Vulkan, and optionally a HIP (ROCm) build to compare
- Python 3 (3.13 from uv for the training scripts)
- For the training scripts, [uv](https://github.com/astral-sh/uv) and about 15 GB of disk

## Install

The llama.cpp tests (still planned) need nothing beyond your own llama.cpp build. The training scripts in `bench/unsloth/` need a Python environment with ROCm PyTorch and Unsloth, fixed to the exact versions that worked on this card:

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

The [8 Dec result](results/2026-12-08-unsloth-training/README.md#install) explains why the steps use uv's own Python instead of your system's, why packages come from two places (PyPI and PyTorch's ROCm index), and why some packages are pinned (fixed to one exact version).

## Use

The training commands below start with two settings:

- `HSA_OVERRIDE_GFX_VERSION=10.3.0` makes the card present itself as gfx1030. PyTorch's ROCm builds include code for gfx1030 but not for gfx1031, and this card runs the gfx1030 code.
- `UNSLOTH_DISABLE_STATISTICS=1` stops Unsloth from contacting Hugging Face and 8.8.8.8 (Google's public DNS server) for usage statistics each time it loads a model.

First, check that the card can run the training software (about a minute):

```sh
HSA_OVERRIDE_GFX_VERSION=10.3.0 UNSLOTH_DISABLE_STATISTICS=1 .venv/bin/python bench/unsloth/check_card.py
```

It prints one JSON report. On an RX 6700 XT, the key lines look like this (`"ok": true` means that test passed):

```json
"triton": {"version": "3.7.1", "add": {"ok": true, "max_err": 0.0}, "dot": {"ok": true, "max_err": 0.031}},
"bitsandbytes": {"version": "0.50.2", "ok": true, "rel_err_vs_fp16": 0.0922},
"unsloth": {"version": "2026.11.13", "imported": true}
```

Then run the small training test. It teaches Qwen3.5-0.8B to answer simple sums in a new format, and checks its answers before and after. Download the model first:

```sh
.venv/bin/hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
HSA_OVERRIDE_GFX_VERSION=10.3.0 UNSLOTH_DISABLE_STATISTICS=1 HF_HUB_OFFLINE=1 \
    .venv/bin/python bench/unsloth/tiny_proof.py models/Qwen3.5-0.8B outputs/tiny-proof
```

## Planned tests

1. **Prompt cache in RAM** (`--cache-ram`): how much system RAM llama-server's prompt cache uses, and how speed changes when that memory is limited.
2. **`RADV_PERFTEST=nogttspill`** (a RADV driver option): whether it changes speed or stability when VRAM is nearly full.
3. **Batch sizes** (`-b`, `-ub`) for a Mixture-of-Experts (MoE) model whose expert layers run on the CPU: how fast prompts are processed at each size, and how much VRAM each size uses.
4. **CPU threads** (`-t`): how many threads give the best speed for those expert layers on the CPU.
5. **Speculative decoding** (guessing several tokens ahead, then checking them all at once): with the model's own multi-token prediction (MTP) layers alone, and together with n-gram drafting (guesses copied from text already in the context).
6. **Vulkan or HIP:** the same model and settings on both llama.cpp backends, comparing prompt processing speed and text generation speed.

Other engines may be compared later with the same scripts.

## Results

- [2026-12-08: Unsloth LoRA training](results/2026-12-08-unsloth-training/README.md): LoRA training with Unsloth on ROCm works on Qwen3.5-0.8B, and the trained model, saved as a GGUF file, gives the same results in llama.cpp. The page has the install steps, three problems found while setting it up and how each was solved, a card check and the first numbers.

## Layout

- `bench/`: the test scripts (`bench/unsloth/` for training)
- `results/<date>-<topic>/`: raw output and a short summary for each run

## Help

Open a GitHub issue, with your card, OS and versions. Security problems go through [SECURITY.md](SECURITY.md).

## Contributing

Not open to contributions yet. [AI_POLICY.md](AI_POLICY.md) says how AI is used in this repo and what to include when you open an issue. [DISCLAIMER.md](DISCLAIMER.md) says which folders the scripts write to and what these results can't tell you about your own machine.

## Credits

The scripts use [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [Unsloth](https://github.com/unslothai/unsloth) (Apache-2.0 core), [PyTorch](https://pytorch.org) and [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes). Test models are named in each result with their licences.

## Licence

GPL-3.0, held by Cassie_Fox. See [LICENSE](LICENSE).
