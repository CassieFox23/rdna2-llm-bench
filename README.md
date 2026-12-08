# rdna2-llm-bench

Speed tests and tuning notes for running local LLMs on an AMD RX 6700 XT (RDNA2) under Linux.

> **Status:** just started. There are no scripts or results here yet, only the plan below.

## What it's for

Most llama.cpp tuning advice is written for NVIDIA cards or for newer AMD cards with matrix cores. RDNA2 cards like the RX 6700 XT (gfx1031, 12 GB) have neither, and they sit in an awkward spot for ROCm support. This repo measures what actually helps on one of them, with the same scripts every time and dated results, so other RDNA2 owners can compare against their own numbers.

It's a personal project: one card, one machine, real models in daily use.

## Needs

- Linux with the amdgpu driver and Mesa's RADV Vulkan driver
- An AMD RDNA2 GPU (tested on an RX 6700 XT, 12 GB)
- llama.cpp built with Vulkan, and optionally a HIP (ROCm) build to compare
- Python 3

## Planned tests

1. **Prompt cache in RAM** (`--cache-ram`): how much system RAM the server's prompt cache takes, and what capping it costs.
2. **`RADV_PERFTEST=nogttspill`:** whether it changes speed or stability when VRAM is nearly full.
3. **Batch sizes** (`-b`, `-ub`) for a Mixture-of-Experts model with experts offloaded to the CPU: prompt speed against VRAM.
4. **CPU threads** (`-t`) for the offloaded experts.
5. **Speculative decoding:** built-in MTP heads alone, and stacked with n-gram drafting.
6. **Vulkan against HIP:** the same model and settings on both backends, read and write speed.

Other engines may be compared later with the same scripts.

## Layout

- `bench/`: the test scripts
- `results/<date>-<topic>/`: raw output and a short summary for each run

## Help

Open a GitHub issue.

## Contributing

Not open to contributions yet.

## Licence

GPL-3.0, held by Cassie_Fox. See [LICENSE](LICENSE).
