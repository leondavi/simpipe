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
:mod:`simpipe.simpoint` (checkpoints and SimPoint).
"""

from . import _core
from . import gpu, legacy
from .simpoint import bbv, checkpoint, checkpoint_simpoints, run_simpoints
from .config import Config, GpuConfig, dram_presets, gpu_presets, presets
from .sim import Program, Simulator, assemble, disassemble, execute, run, run_trace
from .stats import GpuStats, Record, Stats, table, to_dataframe
from .sweep import compare, grid, sweep

__version__ = _core.version()
__author__ = "David Leon"

__all__ = [
    "Config",
    "GpuConfig",
    "GpuStats",
    "Program",
    "Record",
    "Simulator",
    "Stats",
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
    "legacy",
    "presets",
    "run",
    "run_simpoints",
    "run_trace",
    "sweep",
    "table",
    "to_dataframe",
]
