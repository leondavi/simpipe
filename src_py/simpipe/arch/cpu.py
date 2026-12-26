"""CPU architectures: :class:`CpuArch`, its cores and their parts.

Field names are the engine's config keys. Defaults are the ``ooo-medium``
preset, so ``OooCore()`` is the ``ooo-medium`` core::

    >>> import simpipe.arch as sa
    >>> edge = sa.CpuArch(name="edge", cores=2, freq_ghz="2GHz",
    ...                   core=sa.OooCore.preset("ooo-small").evolve(rob_size=96))
    >>> edge.core.rob_size, edge.to_config()["ooo.rob_size"]
    (96, 96)
"""

from __future__ import annotations

import dataclasses
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .. import _core
from . import _engine
from ._base import Arch, check_name
from ._common import Energy
from ._engine import CPU
from ._fields import ArchError, FrozenMap, Node, fld, preset_constructor
from .custom import CustomUnit
from .gpu import GpuArch, _abs_path, _check_class_saveable, _closest_preset, install_units, python_kwargs
from .memory import Memory, memory_from_tree

if TYPE_CHECKING:  # pragma: no cover
    from ..sim import ProgramLike, Simulator
    from ..stats import Stats

__all__ = [
    "CpuArch", "OooCore", "InOrderCore", "FuPool", "FuOp", "Smt", "BranchPredictor", "Vector", "Energy",
    "default_fus", "OP_CLASSES",
]

_OOO = CPU["ooo"]
_IO = CPU["inorder"]
_BP = CPU["bpred"]
_SMT = _OOO["smt"]

OP_CLASSES = (
    "nop", "int_alu", "int_mul", "int_div", "fp_add", "fp_mul", "fp_fma", "fp_div", "fp_sqrt", "fp_cvt",
    "fp_misc", "simd_alu", "simd_mul", "load", "store", "atomic", "branch", "jump", "system", "fence",
    "vec_alu", "vec_mul", "vec_fp", "vec_div", "vec_perm", "prefetch",
)


# ------------------------------------------------------------------ functional units
@dataclass(frozen=True, repr=False)
class FuOp(Node):
    """One operation class served by a pool: ``cls`` (config key
    ``class``, one of :data:`OP_CLASSES`), result ``latency``, ``pipelined``
    and the issue ``interval`` (0: 1 cycle if pipelined, else the latency).

    >>> FuOp("int_div", 18, pipelined=False)
    FuOp(cls='int_div', latency=18, pipelined=False)
    """

    cls: str = fld("int_alu", choices=OP_CLASSES, key="class")
    latency: int = fld(1, unit="cycles", min=1)
    pipelined: bool = fld(True)
    interval: int = fld(0, unit="cycles")


@dataclass(frozen=True, repr=False)
class FuPool(Node):
    """A pool of ``count`` identical functional units serving ``ops``.

    >>> FuPool.alu(count=4).ops[0].cls
    'int_alu'
    """

    name: str = fld("alu")
    count: int = fld(1)
    ops: Tuple[FuOp, ...] = fld(())

    @classmethod
    def alu(cls, count: int = 4) -> "FuPool":
        """Integer ALUs (also branches, jumps, nops), latency 1."""
        return cls("alu", count, (FuOp("int_alu", 1), FuOp("branch", 1), FuOp("jump", 1), FuOp("nop", 1)))

    @classmethod
    def mul(cls, count: int = 1) -> "FuPool":
        """Integer multipliers, latency 3."""
        return cls("mul", count, (FuOp("int_mul", 3),))

    @classmethod
    def fpu(cls, count: int = 2) -> "FuPool":
        """Pipelined FP and SIMD units."""
        return cls("fpu", count, (FuOp("fp_add", 3), FuOp("fp_mul", 4), FuOp("fp_fma", 4), FuOp("fp_cvt", 3),
                                  FuOp("fp_misc", 2), FuOp("simd_alu", 1), FuOp("simd_mul", 4)))

    @classmethod
    def load(cls, count: int = 2) -> "FuPool":
        """Load ports (also atomics and software prefetches)."""
        return cls("load", count, (FuOp("load", 1), FuOp("atomic", 1), FuOp("prefetch", 1)))

    @classmethod
    def store(cls, count: int = 1) -> "FuPool":
        """Store ports."""
        return cls("store", count, (FuOp("store", 1),))


def default_fus(alus: int = 4, muls: int = 1, fpus: int = 2, loads: int = 2, stores: int = 1) -> Tuple[FuPool, ...]:
    """The engine's default pools scaled by width (``config::default_fus``):
    ALUs, multipliers, FPUs, load and store ports, then the system unit,
    the iterative dividers and the vector unit (listed last so pool indices
    stay stable)."""
    return (
        FuPool.alu(alus), FuPool.mul(muls), FuPool.fpu(fpus), FuPool.load(loads), FuPool.store(stores),
        FuPool("system", 1, (FuOp("system", 1), FuOp("fence", 1))),
        FuPool("div", 1, (FuOp("int_div", 18, pipelined=False),)),
        FuPool("fpdiv", 1, (FuOp("fp_div", 12, pipelined=False), FuOp("fp_sqrt", 16, pipelined=False))),
        FuPool("vec", 1, (FuOp("vec_alu", 2), FuOp("vec_mul", 4), FuOp("vec_fp", 4), FuOp("vec_perm", 3))),
        FuPool("vecdiv", 1, (FuOp("vec_div", 12, pipelined=False),)),
    )


def _fus(tree: List[Dict[str, Any]], path: str) -> Tuple[FuPool, ...]:
    return tuple(FuPool._from_tree(p, f"{path}.{i}") for i, p in enumerate(tree))


# ----------------------------------------------------------------------- cores
_SHARING = ("shared", "partitioned")


@dataclass(frozen=True, repr=False)
class Smt(Node):
    """Simultaneous multithreading policies of an out-of-order core
    (``ooo.smt``; used when ``OooCore.threads > 1``)."""

    fetch_policy: str = fld(_SMT["fetch_policy"], choices=("rr", "icount"))
    bpred_history: str = fld(_SMT["bpred_history"], choices=("per_thread", "shared"))
    rob: str = fld(_SMT["rob"], choices=_SHARING)
    iq: str = fld(_SMT["iq"], choices=_SHARING)
    lq: str = fld(_SMT["lq"], choices=_SHARING)
    sq: str = fld(_SMT["sq"], choices=_SHARING)
    regs: str = fld(_SMT["regs"], choices=_SHARING)
    store_buffer: str = fld(_SMT["store_buffer"], choices=_SHARING)


@dataclass(frozen=True, repr=False)
class OooCore(Node):
    """An out-of-order core (``ooo.*``). ``OooCore()`` is the ``ooo-medium``
    core; ``OooCore.preset("ooo-large")`` another preset's.

    >>> OooCore(rob_size=256).rob_size
    256
    """

    fetch_width: int = fld(_OOO["fetch_width"], min=1)
    fetch_block_bytes: int = fld(_OOO["fetch_block_bytes"], unit="B", min=1)
    max_taken_per_cycle: int = fld(_OOO["max_taken_per_cycle"], min=1)
    fetch_buffer: int = fld(_OOO["fetch_buffer"], min=1)
    frontend_latency: int = fld(_OOO["frontend_latency"], unit="cycles")
    rename_width: int = fld(_OOO["rename_width"], min=1)
    issue_width: int = fld(_OOO["issue_width"], min=1)
    commit_width: int = fld(_OOO["commit_width"], min=1)
    rob_size: int = fld(_OOO["rob_size"], min=1)
    iq_size: int = fld(_OOO["iq_size"], min=1)
    lq_size: int = fld(_OOO["lq_size"], min=1)
    sq_size: int = fld(_OOO["sq_size"], min=1)
    store_buffer: int = fld(_OOO["store_buffer"])
    store_drain_width: int = fld(_OOO["store_drain_width"], min=1)
    int_phys_regs: int = fld(_OOO["int_phys_regs"], min=1)
    fp_phys_regs: int = fld(_OOO["fp_phys_regs"], min=1)
    vec_phys_regs: int = fld(_OOO["vec_phys_regs"], doc="0: automatic")
    mispredict_penalty: int = fld(_OOO["mispredict_penalty"], unit="cycles")
    decode_redirect_penalty: int = fld(_OOO["decode_redirect_penalty"], unit="cycles")
    mem_dep: str = fld(_OOO["mem_dep"], choices=("conservative", "store_sets", "oracle"))
    store_forward_latency: int = fld(_OOO["store_forward_latency"], unit="cycles")
    macro_fusion: bool = fld(_OOO["macro_fusion"])
    fus: Tuple[FuPool, ...] = fld(_fus(_OOO["fus"], "ooo.fus"))
    wrong_path: bool = fld(_OOO["wrong_path"])
    threads: int = fld(_OOO["threads"], min=1, doc="SMT hardware threads")
    smt: Smt = fld(Smt())

    @classmethod
    def preset(cls, name: str, /, **changes: Any) -> "OooCore":
        """The out-of-order core of CPU preset ``name``."""
        return _section(cls, name, "ooo", changes)


@dataclass(frozen=True, repr=False)
class InOrderCore(Node):
    """An in-order core (``inorder.*``), scalar or superscalar, optionally
    fine/coarse-grained multithreaded. ``InOrderCore.preset("inorder-dual")``
    starts from a preset's core.

    >>> InOrderCore(issue_width=2).issue_width
    2
    """

    threads: int = fld(_IO["threads"], min=1)
    fetch_width: int = fld(_IO["fetch_width"], min=1)
    fetch_queue: int = fld(_IO["fetch_queue"], min=1)
    fetch_delay: int = fld(_IO["fetch_delay"], unit="cycles")
    fetch_blocking: bool = fld(_IO["fetch_blocking"])
    issue_width: int = fld(_IO["issue_width"], min=1)
    execute_stages: int = fld(_IO["execute_stages"], min=1)
    forwarding: bool = fld(_IO["forwarding"])
    thread_policy: str = fld(_IO["thread_policy"], choices=("rr", "event", "coarse", "icount"))
    switch_quantum: int = fld(_IO["switch_quantum"])
    switch_penalty: int = fld(_IO["switch_penalty"], unit="cycles")
    branch_prediction: bool = fld(_IO["branch_prediction"])
    branch_resolve_stage: int = fld(_IO["branch_resolve_stage"])
    mispredict_penalty: int = fld(_IO["mispredict_penalty"], unit="cycles")
    store_buffer: int = fld(_IO["store_buffer"])
    fus: Tuple[FuPool, ...] = fld(_fus(_IO["fus"], "inorder.fus"))

    @classmethod
    def preset(cls, name: str, /, **changes: Any) -> "InOrderCore":
        """The in-order core of CPU preset ``name``."""
        return _section(cls, name, "inorder", changes)


def _section(cls: Any, name: str, key: str, changes: Mapping[str, Any]) -> Any:
    if name not in _engine.cpu_presets():
        raise ArchError(f"unknown CPU preset `{name}` (available: {', '.join(_engine.cpu_presets())})")
    obj = cls._from_tree(_engine.cpu_tree(name)[key], key)
    return obj.evolve(**changes) if changes else obj


@dataclass(frozen=True, repr=False)
class BranchPredictor(Node):
    """The branch predictor (``bpred.*``): direction predictor ``kind``
    (``tage``, ``gshare``, ``bimodal``, ``perceptron``, ``tage_sc_l``, ...,
    any registered name), BTB, RAS and indirect predictor."""

    kind: str = fld(_BP["kind"])
    table_bits: int = fld(_BP["table_bits"])
    history_bits: int = fld(_BP["history_bits"])
    btb_entries: int = fld(_BP["btb_entries"])
    btb_assoc: int = fld(_BP["btb_assoc"], min=1)
    btb_l0_entries: int = fld(_BP["btb_l0_entries"])
    btb_bubble: int = fld(_BP["btb_bubble"], unit="cycles")
    ras_entries: int = fld(_BP["ras_entries"])
    indirect_bits: int = fld(_BP["indirect_bits"])
    tage_tables: int = fld(_BP["tage_tables"])
    tage_table_bits: int = fld(_BP["tage_table_bits"])
    tage_tag_bits: int = fld(_BP["tage_tag_bits"])
    tage_tag_spread: int = fld(_BP["tage_tag_spread"])
    tage_max_history: int = fld(_BP["tage_max_history"])
    update_at: str = fld(_BP["update_at"], choices=("fetch", "commit"))
    perceptron_tables: int = fld(_BP["perceptron_tables"])
    perceptron_table_bits: int = fld(_BP["perceptron_table_bits"])
    perceptron_history: int = fld(_BP["perceptron_history"])
    loop_bits: int = fld(_BP["loop_bits"])
    sc_tables: int = fld(_BP["sc_tables"])
    sc_table_bits: int = fld(_BP["sc_table_bits"])
    indirect_kind: str = fld(_BP["indirect_kind"])
    ittage_tables: int = fld(_BP["ittage_tables"])
    ittage_table_bits: int = fld(_BP["ittage_table_bits"])
    ittage_tag_bits: int = fld(_BP["ittage_tag_bits"])
    ittage_max_history: int = fld(_BP["ittage_max_history"])


@dataclass(frozen=True, repr=False)
class Vector(Node):
    """The RISC-V vector unit: register length ``vlen`` and datapath width
    in bits."""

    vlen: int = fld(CPU["vector"]["vlen"], min=1)
    datapath_bits: int = fld(CPU["vector"]["datapath_bits"], min=1)


# --------------------------------------------------------------------- the arch
_CPU_TOP = ("name", "model", "cores", "freq_ghz", "ooo", "inorder", "bpred", "mem", "sim", "gpu", "energy", "vector", "custom")


@dataclass(frozen=True, repr=False)
class CpuArch(Arch):
    """A CPU architecture: ``cores`` identical cores (``core``, out-of-order
    or in-order) with a branch predictor, a memory hierarchy, optional
    custom units and an optional attached GPU (heterogeneous mode).

    Start from the defaults (``ooo-medium``) or from any preset with
    ``CpuArch.preset("inorder-dual", name="edge", cores=2)``.

    >>> a = CpuArch(name="edge", cores=2, core=InOrderCore(issue_width=2))
    >>> a
    CpuArch(name='edge', cores=2, core=InOrderCore(issue_width=2))
    >>> a.evolve(cores=4, mem__l3=None).cores
    4
    """

    _KIND: ClassVar[str] = "cpu"
    _DEFAULT_PRESET: ClassVar[str] = _engine.CPU_DEFAULT
    _RUN_KEYS: ClassVar[Tuple[str, ...]] = ("sim",)

    name: str = fld("custom")
    description: str = fld("")
    preset: str = fld(_engine.CPU_DEFAULT, doc="base preset of partial files")
    cores: int = fld(CPU["cores"], min=1)
    freq_ghz: float = fld(CPU["freq_ghz"], unit="GHz")
    core: Union[OooCore, InOrderCore] = fld(OooCore())
    bpred: BranchPredictor = fld(BranchPredictor())
    mem: Memory = fld(Memory())
    vector: Vector = fld(Vector())
    energy: Energy = fld(Energy())
    custom_units: Tuple[CustomUnit, ...] = fld(())
    gpu: Optional[GpuArch] = fld(None, doc="an attached GPU (heterogeneous mode)")
    _extra_meta: FrozenMap = fld(FrozenMap(), compare=False, repr=False)
    # The directory of the file it was loaded from: relative unit paths are
    # relative to it.
    _source_dir: str = fld("", compare=False, repr=False)

    def _normalize(self) -> None:
        check_name(self.name)
        if self.preset not in _engine.cpu_presets():
            raise ArchError(f"must be a CPU preset: {', '.join(_engine.cpu_presets())} (got {self.preset!r})", ["preset"])
        if self.freq_ghz <= 0:
            raise ArchError(f"must be > 0 (got {self.freq_ghz:g})", ["freq_ghz"])
        for what in ("name", "slot"):
            vals = [getattr(u, what) for u in self.custom_units]
            dup = sorted({str(v) for v in vals if vals.count(v) > 1})
            if dup:
                raise ArchError(f"has duplicate unit {what}s: {', '.join(dup)}", ["custom_units"])
        d = self.mem.dram.resolved(self.freq_ghz)
        if d is not self.mem.dram:
            object.__setattr__(self, "mem", dataclasses.replace(self.mem, dram=d))

    # --------------------------------------------------------------- creation
    @classmethod
    def from_preset(cls, name: str, /, **changes: Any) -> "CpuArch":
        """CPU preset ``name`` as an architecture (the same as
        ``CpuArch.preset(name, ...)``); keyword changes as in
        :meth:`evolve` (``__`` reaches nested fields).

        >>> CpuArch.preset("ooo-small", name="little", core__rob_size=96).core.rob_size
        96
        """
        if name not in _engine.cpu_presets():
            raise ArchError(f"unknown CPU preset `{name}` (available: {', '.join(_engine.cpu_presets())})")
        a = cls._from_full(_engine.cpu_tree(name), name, {"name": name})
        return a.evolve(**changes) if changes else a

    # ------------------------------------------------------------- mapping
    def _full_tree(self) -> Dict[str, Any]:
        t = _engine.cpu_tree(self.preset)
        t["name"] = self.name
        t["cores"] = self.cores
        t["freq_ghz"] = self.freq_ghz
        if isinstance(self.core, OooCore):
            t["model"], t["ooo"] = "ooo", self.core._to_tree()
        else:
            t["model"], t["inorder"] = "inorder", self.core._to_tree()
        t["bpred"] = self.bpred._to_tree()
        t["mem"] = self.mem._to_tree()
        t["vector"] = self.vector._to_tree()
        t["energy"] = self.energy._to_tree()
        if self.custom_units or "custom" in t:
            t["custom"] = {"units": [_abs_path(u._to_tree(), self._source_dir) for u in self.custom_units]}
        if self.gpu is None:
            t["gpu"] = {"preset": "", "set": []}
        else:
            t["gpu"] = {"preset": self.gpu.preset, "set": self.gpu.hetero_set()}
        return t

    @classmethod
    def _base_tree(cls, preset: str) -> Dict[str, Any]:
        return _engine.cpu_tree(preset)

    @classmethod
    def _complete(cls, partial: Dict[str, Any]) -> Dict[str, Any]:
        try:
            full: Dict[str, Any] = json.loads(_core.normalize_config(json.dumps(partial)))
        except ValueError as e:
            raise ArchError(str(e).replace("config error: ", "")) from None
        # The engine makes relative unit paths absolute against the current
        # directory; the builder keeps them as written (``to_config()``
        # resolves them against the file they came from).
        given = (partial.get("custom") or {}).get("units")
        units = (full.get("custom") or {}).get("units")
        if isinstance(given, list) and isinstance(units, list) and len(given) == len(units):
            for g, u in zip(given, units):
                if isinstance(g, dict) and "path" in g:
                    u["path"] = g["path"]
        return full

    @classmethod
    def _from_full(cls, tree: Dict[str, Any], preset: str, meta: Mapping[str, Any]) -> "CpuArch":
        unknown = [k for k in tree if k not in _CPU_TOP]
        if unknown:
            raise ArchError(
                "unknown config key" + ("s " if len(unknown) > 1 else " ") + ", ".join(f"`{k}`" for k in unknown)
                + " (the builder has no field for " + ("them" if len(unknown) > 1 else "it") + "; update simpipe)"
            )
        model = tree.get("model", "ooo")
        if model == "ooo":
            core: Union[OooCore, InOrderCore] = OooCore._from_tree(tree["ooo"], "ooo")
        elif model == "inorder":
            core = InOrderCore._from_tree(tree["inorder"], "inorder")
        else:
            raise ArchError(f"must be 'ooo' or 'inorder' (got {model!r})", ["model"])
        freq = float(tree.get("freq_ghz", CPU["freq_ghz"]))
        units = (tree.get("custom") or {}).get("units", [])
        g = tree.get("gpu") or {}
        gpu = GpuArch.from_hetero(g["preset"], list(g.get("set", []))) if g.get("preset") else None
        return cls(
            name=meta.get("name") or tree.get("name") or "custom",
            _source_dir=str(meta.get("_source_dir", "")),
            description=meta.get("description", ""),
            preset=preset,
            cores=tree.get("cores", 1),
            freq_ghz=freq,
            core=core,
            bpred=BranchPredictor._from_tree(tree["bpred"], "bpred") if "bpred" in tree else BranchPredictor(),
            mem=memory_from_tree(tree["mem"], freq) if "mem" in tree else Memory(),
            vector=Vector._from_tree(tree["vector"], "vector") if "vector" in tree else Vector(),
            energy=Energy._from_tree(tree["energy"], "energy") if "energy" in tree else Energy(),
            custom_units=tuple(CustomUnit._from_tree(u, f"custom.units.{i}") for i, u in enumerate(units)),
            gpu=gpu,
            _extra_meta=cls._extra(meta),
        )

    @classmethod
    def _config_class(cls) -> Any:
        from ..config import Config

        return Config

    @classmethod
    def _infer_preset(cls, tree: Mapping[str, Any]) -> str:
        name = tree.get("name")
        if name in _engine.cpu_presets():
            return str(name)
        model = tree.get("model", "ooo")
        same = tuple(n for n in _engine.cpu_presets() if _engine.cpu_tree(n)["model"] == model)
        return _closest_preset(tree, same or _engine.cpu_presets(), _engine.cpu_tree, ("sim",))

    def _engine_check(self, tree: Dict[str, Any]) -> None:
        _core.normalize_config(json.dumps(tree))

    def _arch_path(self, message: str) -> str:
        message = message.replace("config error: ", "")
        section = "ooo" if isinstance(self.core, OooCore) else "inorder"
        message = re.sub(rf"\b{section}\.", "core.", message)
        return re.sub(r"\bcustom\.units\.", "custom_units.", message)

    # ---------------------------------------------------------------- python
    def python_components(self) -> Dict[str, str]:
        """``{unit name: impl}`` for every Python-implemented custom unit
        (the attached GPU's included, as ``gpu.<name>``)."""
        out = {u.name: u.impl_name for u in self.custom_units if u.is_python}
        if self.gpu is not None:
            out.update({f"gpu.{k}": v for k, v in self.gpu.python_components().items()})
        return out

    def _check_saveable(self) -> None:
        for u in self.custom_units:
            _check_class_saveable(u.impl)
        if self.gpu is not None:
            self.gpu._check_saveable()

    def _for_install(self) -> "CpuArch":
        gpu = self.gpu._for_install() if self.gpu is not None else None
        return dataclasses.replace(self, custom_units=install_units(self.custom_units, self._source_dir), gpu=gpu)

    def _component_classes(self) -> Dict[str, type]:
        out = {u.name: u.impl for u in self.custom_units if isinstance(u.impl, type)}
        if self.gpu is not None:
            out.update({f"gpu.{k}": v for k, v in self.gpu._component_classes().items()})
        return out

    # ------------------------------------------------------------------ run
    def run_config(self, *, max_insts: Optional[int] = None, max_cycles: Optional[int] = None,
                   **overrides: Any) -> Any:
        """The :class:`~simpipe.Config` a run uses: :meth:`to_config` with
        the run limits and config-path ``overrides`` (``sim__profile=True``)."""
        cfg = self.to_config()
        if max_insts is not None:
            cfg.set("sim.max_insts", int(max_insts))
        if max_cycles is not None:
            cfg.set("sim.max_cycles", int(max_cycles))
        for k, v in overrides.items():
            cfg.set(k.replace("__", "."), v)
        return cfg

    def simulator(self, program: "ProgramLike", *, args: Sequence[str] = (), stdin: Union[bytes, str, None] = None,
                  env: Union[Dict[str, str], Sequence[str], None] = None,
                  files: Optional[Dict[str, Union[bytes, str, Path]]] = None, max_insts: Optional[int] = None,
                  max_cycles: Optional[int] = None, python_components: bool = False,
                  **overrides: Any) -> "Simulator":
        """A :class:`simpipe.Simulator` of ``program`` on this architecture
        (step it, inspect it, run it)."""
        from ..sim import Simulator

        cfg = self.run_config(max_insts=max_insts, max_cycles=max_cycles, **overrides)
        return Simulator(program, cfg, args, stdin=stdin, env=env, files=files,
                         **python_kwargs(self, python_components))

    def run(self, program: "ProgramLike", *, args: Sequence[str] = (), stdin: Union[bytes, str, None] = None,
            env: Union[Dict[str, str], Sequence[str], None] = None,
            files: Optional[Dict[str, Union[bytes, str, Path]]] = None, max_insts: Optional[int] = None,
            max_cycles: Optional[int] = None, out_dir: Union[str, Path, None] = None,
            python_components: bool = False, **overrides: Any) -> "Stats":
        """Simulate ``program`` (a path, a bundled program name, ELF bytes or
        assembly text) and return its :class:`~simpipe.Stats`, exactly as
        ``simpipe.run(program, arch.to_config(), ...)``.

        ``overrides`` are config paths with ``__`` for dots
        (``sim__profile=True``). Architectures with Python units need
        ``python_components=True``.

        >>> st = CpuArch(cores=1).run("coremark", max_insts=200_000)   # doctest: +SKIP
        >>> st.ipc                                                      # doctest: +SKIP
        """
        sim = self.simulator(program, args=args, stdin=stdin, env=env, files=files, max_insts=max_insts,
                             max_cycles=max_cycles, python_components=python_components, **overrides)
        st = sim.run()
        if out_dir is not None:
            sim.write_files(out_dir)
        return st

    def sweep(self, program: "ProgramLike", params: Union[Mapping[str, Sequence[Any]], Sequence[Mapping[str, Any]]], *,
              metrics: Optional[Mapping[str, Union[str, Callable[["Stats"], Any]]]] = None, jobs: Optional[int] = None,
              max_insts: Optional[int] = None, max_cycles: Optional[int] = None, python_components: bool = False,
              **run_kw: Any) -> List[Dict[str, Any]]:
        """Run ``program`` for every point of ``params`` and collect metrics,
        as :func:`simpipe.sweep` (``keep_stats``, ``args``, ``on_result``,
        ``stdin``, ``env``, ``files`` and ``out_dir`` as there; config-path
        keywords such as ``sim__multithreaded=True`` apply to every point,
        as in :meth:`run`). Keys are field paths of this architecture
        (``"core.rob_size"``, ``"mem.l2.size_kb"``) and values take the
        fields' units (``"1MiB"``); every point is built with
        :meth:`evolve`, so it is checked like any architecture.

        >>> rows = arch.sweep("mem-chase", {"mem.l2.size_kb": ["256KiB", "1MiB"]})   # doctest: +SKIP
        """
        from ..sweep import _config_maker, _run_points, grid

        kw = python_kwargs(self, python_components)
        if kw and jobs not in (None, 1):
            _performance_warning(
                f"sweep jobs={jobs} with Python components: they share the interpreter (the GIL), so points run "
                "one at a time; using jobs=1"
            )
        if kw:
            jobs = 1
        points = grid(params) if isinstance(params, Mapping) else [dict(p) for p in params]
        overrides = {k: run_kw.pop(k) for k in [k for k in run_kw if "__" in k]}
        make = _config_maker(self, {"max_insts": max_insts, "max_cycles": max_cycles}, overrides)
        return _run_points(
            program, points, make, metrics, jobs, run_kw.pop("keep_stats", False), run_kw.pop("args", ()),
            run_kw.pop("on_result", None), run_kw.pop("stdin", None), run_kw.pop("env", None),
            run_kw.pop("files", None), run_kw.pop("out_dir", None), sim_kw=kw, **_no_more(run_kw),
        )


preset_constructor(CpuArch)


def _no_more(kw: Mapping[str, Any]) -> Dict[str, Any]:
    if kw:
        raise TypeError(f"sweep() got unexpected keyword argument{'s' if len(kw) > 1 else ''} {', '.join(map(repr, kw))}")
    return {}


def _performance_warning(message: str) -> None:
    from ..hw._warnings import PythonComponentPerformanceWarning

    warnings.warn(message, PythonComponentPerformanceWarning, stacklevel=3)
