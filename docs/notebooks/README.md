# simpipe notebooks

Worked examples of custom architectures, with and without hardware
components written in Python. Each notebook is stored with its outputs, so
GitHub shows the results without running anything.

| Notebook | What it does | Needs |
|---|---|---|
| [01-custom-cpu-architectures](01-custom-cpu-architectures.ipynb) | Builds three CPUs with `simpipe.arch` (a teaching core, an edge SoC, a 16-core mesh server), draws them, compares them on CoreMark and Dhrystone, sweeps the ROB, saves and reloads a design, and browses the library | simpipe |
| [02-multicore-memory-hierarchy](02-multicore-memory-hierarchy.ipynb) | Scaling from 1 to 16 cores with an Amdahl fit, ring against mesh, a monolithic against a sliced L3, and one to four DRAM channels | simpipe |
| [03-custom-gpu-architecture](03-custom-gpu-architecture.ipynb) | A GPU with wide compute units built with `GpuArch`; local-memory tiling against the matrix unit; CUs against matrix units per CU | simpipe |
| [04-cpu-numpy-mac-accelerator](04-cpu-numpy-mac-accelerator.ipynb) | A MAC-array accelerator in NumPy called by `cx` instructions, checked against NumPy, compared with a scalar loop and the Rust `builtin:mac_array`; queued ops; the stability checks | NumPy |
| [05-gpu-python-matrix-unit](05-gpu-python-matrix-unit.ipynb) | A matrix unit in NumPy called by `xop`, checked bit for bit against `tmac`, timed against the matrix unit and `builtin:tile_mma`; a per-lane Hamming-distance unit | NumPy |
| [06-pytorch-components](06-pytorch-components.ipynb) | A convolution accelerator in NumPy and in PyTorch, determinism settings, and what PyTorch costs | NumPy; PyTorch optional |

## Running them

In Jupyter, from a simpipe checkout with the package installed
(`maturin develop`, or the wheel of the release):

```shell
pip install "simpipe[components]==0.1.7" -f https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.7 jupyterlab
jupyter lab docs/notebooks
```

Without Jupyter, `docs/tools/run_notebooks.py` runs the code cells in order:

```shell
python docs/tools/run_notebooks.py --check docs/notebooks/*.ipynb   # short runs, as in CI
python docs/tools/run_notebooks.py --write docs/notebooks/04-*.ipynb  # full runs; stores the outputs
```

`--check` sets `SIMPIPE_NOTEBOOK_CI=1`, which the notebooks read to run
shorter programs, and skips the cells tagged `requires-torch` when PyTorch
is not installed. Stored outputs never contain host times, so `--write`
gives the same file on every machine.

The guide explains everything the notebooks use:
[Custom architectures in Python](https://leondavi.github.io/simpipe/guide/custom-architectures.html),
[Python hardware components](https://leondavi.github.io/simpipe/guide/python-components.html)
and [Architecture figures](https://leondavi.github.io/simpipe/guide/architecture-figures.html).
