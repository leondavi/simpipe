"""Build CPU and GPU architectures in Python.

``simpipe.arch`` describes an architecture with frozen dataclasses whose
fields are the engine's configuration keys (with vendor-neutral names on the
GPU side). Architectures are validated as they are built, compared, copied
with :meth:`~CpuArch.evolve`, saved to and loaded from TOML/JSON files that
``simpipe -c`` reads, drawn as figures, run, swept and installed so the
command line and the desktop app find them by name::

    import simpipe as sp
    from simpipe.arch import CpuArch, OooCore, Memory, Cache, Dram, Noc

    edge = CpuArch(
        name="edge-quad", cores=4, freq_ghz="2GHz",
        core=OooCore.preset("ooo-small").evolve(rob_size=96),
        mem=Memory(l2=Cache(size_kb="512KiB", assoc=8, hit_latency=12),
                   l3=Cache(size_kb="4MiB", assoc=16, hit_latency=36),
                   dram=Dram.preset("lpddr5-6400", channels=2),
                   noc=Noc(topology="ring", hop_latency=2, l3_slices=4)),
    )
    st = edge.run("coremark", max_insts=2_000_000)
    rows = edge.sweep("mem-chase", {"mem.l2.size_kb": [256, 512, 1024]})
    edge.save("edge-quad.toml")      # simpipe run -c edge-quad.toml ...
    edge.install()                   # simpipe run -c edge-quad ...

Classes: :class:`CpuArch` (cores :class:`OooCore`/:class:`InOrderCore`,
:class:`FuPool`/:class:`FuOp`, :class:`Smt`, :class:`BranchPredictor`,
:class:`Vector`, :class:`Energy`), the memory hierarchy (:class:`Memory`,
:class:`Cache`, :class:`Prefetcher`, :class:`Dram`, :class:`Coherence`,
:class:`Noc`), :class:`GpuArch` (:class:`Pipe`, :class:`MatrixUnit`,
:class:`Xbar`, :class:`HostLink`, :class:`Barrier`, :class:`Its`,
:class:`Mimd`), custom units (:class:`CustomUnit`, :class:`GpuCustomUnit`),
:class:`Figure`, :class:`ArchError`; modules :mod:`~simpipe.arch.library`
and :mod:`~simpipe.arch.units`.
"""

from . import library, units
from ._common import Energy
from ._fields import ArchError
from .cpu import BranchPredictor, CpuArch, FuOp, FuPool, InOrderCore, OooCore, Smt, Vector
from .custom import CustomUnit, GpuCustomUnit
from .figure import Figure
from .gpu import Barrier, GpuArch, HostLink, Its, MatrixUnit, Mimd, Pipe, Xbar
from .memory import Cache, Coherence, Dram, Memory, Noc, Prefetcher

__all__ = [
    "CpuArch",
    "GpuArch",
    "OooCore",
    "InOrderCore",
    "FuPool",
    "FuOp",
    "Smt",
    "BranchPredictor",
    "Cache",
    "Prefetcher",
    "Memory",
    "Dram",
    "Coherence",
    "Noc",
    "Vector",
    "Energy",
    "Pipe",
    "MatrixUnit",
    "Xbar",
    "HostLink",
    "Barrier",
    "Its",
    "Mimd",
    "CustomUnit",
    "GpuCustomUnit",
    "Figure",
    "ArchError",
    "library",
    "units",
]
