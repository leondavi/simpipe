"""simpipe — a fast, flexible and accurate CPU/GPU micro-architecture simulator.

The simulation engine is written in Rust (``simpipe._core``); this package
provides the Python API::

    import simpipe as sp

    stats = sp.run("prog.elf", "ooo-medium", ooo__rob_size=256)
    print(stats.ipc, stats.topdown())

    rows = sp.sweep("prog.elf", "ooo-medium", {"ooo.rob_size": [64, 128, 256]})
    print(sp.table(rows, ["ooo.rob_size", "ipc"]))

    dev = sp.gpu.Device("edu-small")

Modules: :mod:`simpipe.config`, :mod:`simpipe.sim`, :mod:`simpipe.sweep`,
:mod:`simpipe.gpu`, :mod:`simpipe.stats`, :mod:`simpipe.legacy`,
:mod:`simpipe.simpoint` (checkpoints and SimPoint), :mod:`simpipe.multicore`
(per-thread and per-core tables, core-count scaling), :mod:`simpipe.arch`
(build architectures in Python) and :mod:`simpipe.hw` (hardware components
in Python), both imported on first use.
"""

import importlib
from typing import Any

from . import _core
from . import gpu, legacy, multicore
from .simpoint import bbv, checkpoint, checkpoint_simpoints, run_simpoints
from .config import Config, GpuConfig, dram_presets, gpu_presets, presets
from .sim import Program, Simulator, assemble, disassemble, execute, run, run_trace
from .stats import Cores, GpuStats, Record, Stats, table, to_dataframe
from .sweep import compare, grid, sweep
from .multicore import sweep_cores

__version__ = _core.version()
__author__ = "David Leon"

# Imported on first use (`sp.arch.CpuArch`, `import simpipe.arch`), so that
# `import simpipe` stays fast.
_LAZY = ("arch", "hw")


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'simpipe' has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals()) | set(_LAZY))


__all__ = [
    "Config",
    "Cores",
    "GpuConfig",
    "GpuStats",
    "Program",
    "Record",
    "Simulator",
    "Stats",
    "arch",
    "assemble",
    "bbv",
    "checkpoint",
    "checkpoint_simpoints",
    "compare",
    "disassemble",
    "dram_presets",
    "execute",
    "gpu",
    "gpu_presets",
    "grid",
    "hw",
    "legacy",
    "multicore",
    "presets",
    "run",
    "run_simpoints",
    "run_trace",
    "sweep",
    "sweep_cores",
    "table",
    "to_dataframe",
]
