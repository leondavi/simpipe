"""GPU architectures: :class:`GpuArch` and its parts.

Field names are vendor neutral: compute units (CUs), subgroups (SGs),
workgroups (WGs) and local memory. :meth:`GpuArch.to_config` maps them to
the engine's GPU config keys (``cus`` is ``num_sms``, ``sg_size`` is
``warp_size``, ``local_mem_per_cu`` is ``shared_mem_per_sm``, ...)::

    >>> from simpipe.arch import GpuArch, Pipe, MatrixUnit
    >>> g = GpuArch.preset("edu-small", name="wide", cus=8, alu=Pipe(units=4, lanes=32, latency=4))
    >>> g.to_config()["num_sms"]
    8
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Mapping, Tuple

from . import _engine
from ._base import Arch, check_name, tree_diff
from ._common import Energy
from ._engine import GPU
from ._fields import ArchError, FrozenMap, Node, fld, preset_constructor
from .custom import GpuCustomUnit
from .memory import Cache, Dram, named

__all__ = ["GpuArch", "Pipe", "MatrixUnit", "Xbar", "HostLink", "Barrier", "Its", "Mimd", "GPU_KEYS"]

# GpuArch field -> GPU config key, where they differ (vendor-neutral names).
GPU_KEYS: Dict[str, str] = {
    "cus": "num_sms",
    "sg_size": "warp_size",
    "max_sgs_per_cu": "max_warps_per_sm",
    "max_wgs_per_cu": "max_blocks_per_sm",
    "regs_per_cu": "regs_per_sm",
    "local_mem_per_cu": "shared_mem_per_sm",
    "schedulers_per_cu": "schedulers_per_sm",
    "wg_dispatch_per_cycle": "cta_dispatch_per_cycle",
    "wg_launch_latency": "block_launch_latency",
    "local_latency": "shared_latency",
    "local_banks": "shared_banks",
    "local_bank_bytes": "shared_bank_bytes",
}
# Run controls of the GPU config: not part of an architecture.
GPU_RUN_KEYS = ("timeline_interval", "max_cycles", "host_threads")


@dataclass(frozen=True, repr=False)
class Pipe(Node):
    """An execution pipe of a CU (``alu``, ``sfu``, ``ldst``): ``units``
    per CU, ``lanes`` each, result ``latency`` in cycles."""

    units: int = fld(GPU["alu"]["units"], min=1)
    lanes: int = fld(GPU["alu"]["lanes"], min=1)
    latency: int = fld(GPU["alu"]["latency"], unit="cycles", min=1)


@dataclass(frozen=True, repr=False)
class MatrixUnit(Node):
    """The matrix unit of a CU (``tmac``): ``units`` per CU, MACs per cycle
    (FP and int8) and latency."""

    units: int = fld(GPU["matrix"]["units"])
    macs_per_cycle: int = fld(GPU["matrix"]["macs_per_cycle"])
    int8_macs_per_cycle: int = fld(GPU["matrix"]["int8_macs_per_cycle"])
    latency: int = fld(GPU["matrix"]["latency"], unit="cycles")


@dataclass(frozen=True, repr=False)
class Xbar(Node):
    """The crossbar between the CUs' L1s and the L2 slices (default ideal:
    no latency, unlimited bandwidth)."""

    latency: int = fld(GPU["xbar"]["latency"], unit="cycles")
    port_bytes: int = fld(GPU["xbar"]["port_bytes"], unit="B", doc="0: unlimited")
    interleave_bytes: int = fld(GPU["xbar"]["interleave_bytes"], unit="B", min=1)


@dataclass(frozen=True, repr=False)
class HostLink(Node):
    """The host-device link of timed copies: ``bandwidth_gbs`` in each
    direction, converted to bytes per cycle at the GPU's ``clock_ghz``."""

    latency: int = fld(GPU["host_link"]["latency"], unit="cycles")
    bandwidth_gbs: float = fld(GPU["host_link"]["bandwidth_gbs"], unit="GB/s")
    full_duplex: bool = fld(GPU["host_link"]["full_duplex"])


@dataclass(frozen=True, repr=False)
class Barrier(Node):
    """Timing of WG barriers."""

    release_latency: int = fld(GPU["barrier"]["release_latency"], unit="cycles")


@dataclass(frozen=True, repr=False)
class Its(Node):
    """Independent thread scheduling (``exec_model = "its"``)."""

    yield_backedges: int = fld(GPU["its"]["yield_backedges"])
    drift_backedges: int = fld(GPU["its"]["drift_backedges"])


@dataclass(frozen=True, repr=False)
class Mimd(Node):
    """The MIMD execution model (``exec_model = "mimd"``): scalar cores per
    CU, each running ``threads_per_core`` threads."""

    cores_per_cu: int = fld(GPU["mimd"]["cores_per_sm"], key="cores_per_sm", doc="0: automatic")
    threads_per_core: int = fld(GPU["mimd"]["threads_per_core"], doc="0: automatic")
    thread_policy: str = fld(GPU["mimd"]["thread_policy"], choices=("rr", "gto"))
    coalesce_window: int = fld(GPU["mimd"]["coalesce_window"])


def _pipe(name: str) -> Pipe:
    return Pipe._from_tree(GPU[name])


@dataclass(frozen=True, repr=False)
class GpuArch(Arch):
    """A GPU architecture (the engine's ``GpuConfig``), with vendor-neutral
    field names. Defaults are the ``edu-small`` preset;
    ``GpuArch.preset("research-medium", cus=32)`` starts from another.

    >>> GpuArch(cus=8, sg_size=32).cus
    8
    """

    _KIND: ClassVar[str] = "gpu"
    _DEFAULT_PRESET: ClassVar[str] = _engine.GPU_DEFAULT
    _RUN_KEYS: ClassVar[Tuple[str, ...]] = GPU_RUN_KEYS

    name: str = fld("custom-gpu")
    description: str = fld("")
    preset: str = fld(_engine.GPU_DEFAULT, doc="base preset of partial files")
    cus: int = fld(GPU["num_sms"], min=1, key="num_sms")
    sg_size: int = fld(GPU["warp_size"], min=1, key="warp_size")
    max_sgs_per_cu: int = fld(GPU["max_warps_per_sm"], min=1, key="max_warps_per_sm")
    max_wgs_per_cu: int = fld(GPU["max_blocks_per_sm"], min=1, key="max_blocks_per_sm")
    regs_per_cu: int = fld(GPU["regs_per_sm"], min=1, key="regs_per_sm")
    reg_alloc_granularity: int = fld(GPU["reg_alloc_granularity"], min=1)
    max_regs_per_thread: int = fld(GPU["max_regs_per_thread"], min=1)
    local_mem_per_cu: int = fld(GPU["shared_mem_per_sm"], unit="B", key="shared_mem_per_sm")
    schedulers_per_cu: int = fld(GPU["schedulers_per_sm"], min=1, key="schedulers_per_sm")
    issue_width: int = fld(GPU["issue_width"], min=1)
    scheduler: str = fld(GPU["scheduler"], choices=("lrr", "gto", "two_level"))
    two_level_active: int = fld(GPU["two_level_active"])
    alu: Pipe = fld(_pipe("alu"))
    sfu: Pipe = fld(_pipe("sfu"))
    ldst: Pipe = fld(_pipe("ldst"))
    int_div_latency: int = fld(GPU["int_div_latency"], unit="cycles")
    shfl_latency: int = fld(GPU["shfl_latency"], unit="cycles", doc="SG shuffles and votes")
    local_latency: int = fld(GPU["shared_latency"], unit="cycles", key="shared_latency")
    local_banks: int = fld(GPU["shared_banks"], min=1, key="shared_banks")
    local_bank_bytes: int = fld(GPU["shared_bank_bytes"], unit="B", min=1, key="shared_bank_bytes")
    sector_bytes: int = fld(GPU["sector_bytes"], unit="B", min=1)
    atomic_serialize_cycles: int = fld(GPU["atomic_serialize_cycles"], unit="cycles")
    atomic_unit: str = fld(GPU["atomic_unit"], choices=("sector", "address"))
    wg_launch_latency: int = fld(GPU["block_launch_latency"], unit="cycles", key="block_launch_latency")
    wg_dispatch_per_cycle: int = fld(GPU["cta_dispatch_per_cycle"], key="cta_dispatch_per_cycle", doc="0: unlimited")
    kernel_launch_latency: int = fld(GPU["kernel_launch_latency"], unit="cycles")
    l1: Cache = fld(Cache._from_tree(GPU["l1"]))
    l2: Cache = fld(Cache._from_tree(GPU["l2"]))
    dram: Dram = fld(Dram._from_tree(GPU["dram"]))
    clock_ghz: float = fld(GPU["clock_ghz"], unit="GHz")
    warm_caches: bool = fld(GPU["warm_caches"])
    exec_model: str = fld(GPU["exec_model"], choices=("simt", "its", "mimd"))
    its: Its = fld(Its())
    mimd: Mimd = fld(Mimd())
    matrix: MatrixUnit = fld(MatrixUnit())
    memory_model: str = fld(GPU["memory_model"], choices=("coherent", "relaxed"))
    energy: Energy = fld(Energy())
    l2_slices: int = fld(GPU["l2_slices"], min=1)
    xbar: Xbar = fld(Xbar())
    host_link: HostLink = fld(HostLink())
    barrier: Barrier = fld(Barrier())
    custom_units: Tuple[GpuCustomUnit, ...] = fld((), key="custom_units")
    _extra_meta: FrozenMap = fld(FrozenMap(), compare=False, repr=False)
    _source_dir: str = fld("", compare=False, repr=False)

    def _normalize(self) -> None:
        check_name(self.name)
        if self.preset not in _engine.gpu_presets():
            raise ArchError(f"must be a GPU preset: {', '.join(_engine.gpu_presets())} (got {self.preset!r})", ["preset"])
        fixes: Dict[str, Any] = {}
        for level, default in (("l1", GPU["l1"]["name"]), ("l2", GPU["l2"]["name"])):
            c = getattr(self, level)
            n = named(c, default)
            if n is not c:
                fixes[level] = n
        d = self.dram.resolved(self.clock_ghz)
        if d is not self.dram:
            fixes["dram"] = d
        names = [u.name for u in self.custom_units]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ArchError(f"has duplicate unit names: {', '.join(dup)}", ["custom_units"])
        for k, v in fixes.items():
            object.__setattr__(self, k, v)

    # --------------------------------------------------------------- creation
    @classmethod
    def from_preset(cls, name: str, /, **changes: Any) -> "GpuArch":
        """GPU preset ``name`` as an architecture (the same as
        ``GpuArch.preset(name, ...)``); keyword changes as in
        :meth:`evolve` (``__`` reaches nested fields)."""
        if name not in _engine.gpu_presets():
            raise ArchError(f"unknown GPU preset `{name}` (available: {', '.join(_engine.gpu_presets())})")
        a = cls._from_full(_engine.gpu_tree(name), name, {"name": name})
        return a.evolve(**changes) if changes else a

    # ------------------------------------------------------------- mapping
    def _full_tree(self) -> Dict[str, Any]:
        t = _engine.gpu_tree(self.preset)
        mine = Node._to_tree(self)
        for k in ("description", "preset"):
            mine.pop(k)
        if not self.custom_units and "custom_units" not in t:
            mine.pop("custom_units")
        else:
            mine["custom_units"] = [_abs_path(u, self._source_dir) for u in mine["custom_units"]]
        t.update(mine)
        return t

    @classmethod
    def _base_tree(cls, preset: str) -> Dict[str, Any]:
        return _engine.gpu_tree(preset)

    @classmethod
    def _complete(cls, partial: Dict[str, Any]) -> Dict[str, Any]:
        from .. import _core

        try:
            return json.loads(_core.gpu_normalize_config(json.dumps(partial)))  # type: ignore[no-any-return]
        except ValueError as e:
            raise ArchError(_neutral(str(e))) from None

    @classmethod
    def _from_full(cls, tree: Dict[str, Any], preset: str, meta: Mapping[str, Any]) -> "GpuArch":
        t = {k: v for k, v in tree.items() if k not in GPU_RUN_KEYS}
        dram = t.pop("dram", None)
        name = meta.get("name") or t.pop("name", None) or cls.name
        t.pop("name", None)
        a = cls._from_tree(t, "", name=name, description=meta.get("description", ""), preset=preset,
                           _extra_meta=cls._extra(meta), _source_dir=str(meta.get("_source_dir", "")))
        if dram is not None:
            d = Dram._loaded(dram, float(tree.get("clock_ghz", a.clock_ghz)), "dram")
            a = dataclasses.replace(a, dram=d)
        return a

    @classmethod
    def _config_class(cls) -> Any:
        from ..config import GpuConfig

        return GpuConfig

    @classmethod
    def _infer_preset(cls, tree: Mapping[str, Any]) -> str:
        name = tree.get("name")
        if name in _engine.gpu_presets():
            return str(name)
        return _closest_preset(tree, _engine.gpu_presets(), _engine.gpu_tree, GPU_RUN_KEYS)

    def _engine_check(self, tree: Dict[str, Any]) -> None:
        from ..config import GpuConfig

        GpuConfig(tree).validate()

    def _arch_path(self, message: str) -> str:
        return _neutral(message)

    # --------------------------------------------------------------- python
    def python_components(self) -> Dict[str, str]:
        """``{unit name: impl}`` for every Python-implemented custom unit."""
        return {u.name: u.impl_name for u in self.custom_units if u.is_python}

    def _check_saveable(self) -> None:
        for u in self.custom_units:
            _check_class_saveable(u.impl)

    def _component_classes(self) -> Dict[str, type]:
        return {u.name: u.impl for u in self.custom_units if isinstance(u.impl, type)}

    def _for_install(self) -> "GpuArch":
        return dataclasses.replace(self, custom_units=install_units(self.custom_units, self._source_dir))

    # ------------------------------------------------------------------ run
    def device(self, *, python_components: bool = False) -> Any:
        """A :class:`simpipe.gpu.Device` with this architecture.

        >>> dev = GpuArch(cus=2).device()            # doctest: +SKIP
        >>> x = dev.array([1.0, 2.0], "f32")         # doctest: +SKIP
        """
        from .. import gpu

        kw: Dict[str, Any] = {}
        if self.needs_python:
            kw.update(python_kwargs(self, python_components))
        cfg: Any = self.to_config()
        return gpu.Device(cfg, **kw)

    def hetero_set(self) -> List[str]:
        """The ``KEY=VALUE`` overrides of this GPU over its preset, as a CPU
        configuration's ``gpu.set`` holds them."""
        diff = tree_diff(self._full_tree(), _engine.gpu_tree(self.preset), skip=GPU_RUN_KEYS)
        out: List[str] = []

        def flat(node: Mapping[str, Any], prefix: str) -> None:
            for k, v in node.items():
                p = f"{prefix}{k}"
                if isinstance(v, dict) and v and "kind" not in v:
                    flat(v, p + ".")
                else:
                    out.append(f"{p}={json.dumps(v)}")

        flat(diff, "")
        return out

    @classmethod
    def from_hetero(cls, preset: str, sets: List[str]) -> "GpuArch":
        """The GPU of a CPU configuration's ``gpu`` section (``preset`` and
        ``set``), applied exactly as the engine applies them."""
        if preset not in _engine.gpu_presets():
            raise ArchError(f"unknown GPU preset `{preset}` (available: {', '.join(_engine.gpu_presets())})", ["gpu.preset"])
        from .. import _core
        from ..config import _kind_first

        tree = _engine.gpu_tree(preset)
        pairs: List[Tuple[str, Any]] = []
        for kv in sets:
            k, sep, val = kv.partition("=")
            if not sep:
                raise ArchError(f"GPU setting expects KEY=VALUE, got `{kv}`", ["gpu.set"])
            k, val = k.strip(), val.strip()
            try:
                parsed = json.loads(val)
            except ValueError:
                parsed = val
            pairs.append((k, parsed))
        # As the engine applies the list: the overrides that set a
        # prefetcher's kind (or a whole prefetcher) first, and a kind change
        # resets that prefetcher to the new kind's defaults.
        for k, parsed in _kind_first(pairs):
            node: Any = tree
            parts = k.split(".")
            for p in parts[:-1]:
                if not isinstance(node, dict) or p not in node:
                    raise ArchError(f"unknown GPU config key `{k}`", ["gpu.set"])
                node = node[p]
            if not isinstance(node, dict) or parts[-1] not in node:
                if isinstance(node, dict) and len(parts) >= 2 and parts[-2] == "prefetcher" and "kind" in node:
                    params = [p for p in node if p != "kind"]
                    have = f"its parameters: {', '.join(params)}" if params else "it has none"
                    raise ArchError(
                        f"`{k}`: the `{node['kind']}` prefetcher has no parameter `{parts[-1]}` ({have})", ["gpu.set"]
                    )
                raise ArchError(f"unknown GPU config key `{k}`", ["gpu.set"])
            if parts[-1] == "kind" and len(parts) >= 2 and parts[-2] == "prefetcher" and node.get("kind") != parsed:
                defaults = _core.prefetcher_default(str(parsed))
                node.clear()
                node.update(json.loads(defaults) if defaults is not None else {"kind": parsed})
            else:
                node[parts[-1]] = parsed
        return cls._from_full(tree, preset, {})


preset_constructor(GpuArch)


def _neutral(message: str) -> str:
    """An engine message with the GPU config keys renamed to the field names."""
    message = re.sub(r"(^|;\s*)gpu: ", r"\1", message.replace("config error: ", ""))
    for field, key in GPU_KEYS.items():
        message = re.sub(rf"\b{key}\b", field, message)
    return re.sub(r"\bmimd\.cores_per_sm\b", "mimd.cores_per_cu", message)


def _closest_preset(tree: Mapping[str, Any], names: Tuple[str, ...], get: Any, skip: Tuple[str, ...]) -> str:
    mine = dict(_engine.leaves({k: v for k, v in tree.items() if k not in skip and k != "name"}))
    best, best_n = names[0], None
    for n in names:
        theirs = dict(_engine.leaves({k: v for k, v in get(n).items() if k not in skip and k != "name"}))
        d = sum(1 for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        if best_n is None or d < best_n:
            best, best_n = n, d
    return best


def _check_class_saveable(impl: Any) -> None:
    if not isinstance(impl, type):
        return
    if impl.__module__ == "__main__":
        raise ArchError(
            f"class {impl.__qualname__} is defined in the notebook or script (__main__); "
            "move it to a .py file to save the architecture"
        )
    if "<locals>" in impl.__qualname__:
        raise ArchError(
            f"class {impl.__qualname__} is defined inside a function; define it at the top level of a module "
            "to save the architecture"
        )


def _abs_path(unit: Dict[str, Any], base: str) -> Dict[str, Any]:
    """A unit tree with its relative ``path`` made absolute against ``base``
    (the directory of the file the architecture came from)."""
    p = unit.get("path") or ""
    if p and base and not os.path.isabs(p):
        unit = dict(unit, path=os.path.normpath(os.path.join(base, p)))
    return unit


def _module_root(cls: type) -> str:
    """The directory to put on ``sys.path`` to import ``cls`` by name, or
    ``""`` when its module is an installed package (or simpipe's own)."""
    import sys
    import sysconfig

    mod = sys.modules.get(cls.__module__)
    f = getattr(mod, "__file__", None)
    if not f or cls.__module__.split(".")[0] == "simpipe":
        return ""
    path = os.path.abspath(f)
    installed = {os.path.abspath(p) for p in (sysconfig.get_paths().get("purelib"), sysconfig.get_paths().get("platlib")) if p}
    if any(path.startswith(d + os.sep) for d in installed):
        return ""
    root = os.path.dirname(path)
    for _ in range(cls.__module__.count(".") + (1 if os.path.basename(path) == "__init__.py" else 0)):
        root = os.path.dirname(root)
    return root


def install_units(units: Tuple[Any, ...], source_dir: str) -> Tuple[Any, ...]:
    """Units with absolute ``path`` directories, for installation."""
    out = []
    for u in units:
        if u.is_python:
            p = u.path
            if p and not os.path.isabs(p):
                p = os.path.normpath(os.path.join(source_dir or os.getcwd(), p))
            elif not p and isinstance(u.impl, type):
                p = _module_root(u.impl)
            if p != u.path:
                u = dataclasses.replace(u, path=p)
        out.append(u)
    return tuple(out)


def python_kwargs(arch: Arch, enabled: bool) -> Dict[str, Any]:
    """The keyword arguments that run ``arch``'s Python components, or a
    clear error when they are not enabled. Component classes given as
    objects travel as ``components={name: class}``, so classes defined in a
    notebook run without being importable."""
    comps = arch.python_components()
    if not comps:
        return {}
    if not enabled:
        from ..hw import is_enabled

        enabled = is_enabled()  # hw.enable() or `with hw.enabled():`
    if not enabled:
        listed = ", ".join(f"`{n}` ({impl})" for n, impl in comps.items())
        raise ArchError(
            f"architecture `{arch.name}` uses Python component{'s' if len(comps) > 1 else ''} {listed}; "
            "pass python_components=True or call simpipe.hw.enable() to run it (Python components slow the simulation down)"
        )
    classes = arch._component_classes()
    return {"python_components": True, **({"components": classes} if classes else {})}
