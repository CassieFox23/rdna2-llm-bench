# Disclaimer

The results here come from one RX 6700 XT in one machine, on the software versions each result names. They're a record of what happened there, not a promise of what will happen on yours. A different card, driver, kernel or package version can give different numbers, or fail.

The scripts write their results where you point them. Along the way, Triton caches compiled kernels in `~/.triton/cache` and Unsloth keeps an `unsloth_compiled_cache/` folder in the working directory. The scripts run the GPU hard, and the training setup tells the card to present itself as a different model (`HSA_OVERRIDE_GFX_VERSION`), which is a workaround, not an officially supported setup. Use them at your own risk.

Everything here is provided as is, without warranty, under the [GPL-3.0](LICENSE).
