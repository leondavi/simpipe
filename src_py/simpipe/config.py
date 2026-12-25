"""Simulation configuration with dotted-path access.

A :class:`Config` wraps the engine's JSON configuration tree::

    cfg = Config.preset("ooo-medium")
    cfg["ooo.rob_size"] = 256
    cfg.set("bpred.kind", "gshare").set("mem.l3", None)
    print(cfg["mem.l1d.size_kb"])

Every change is validated by the Rust engine when the simulation is built
(or eagerly with :meth:`Config.validate`).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple, TypeVar, Union

from . import _core
from ._text import read_text, write_text

PathLike = Union[str, Path]
_C = TypeVar("_C", bound="Config")


def presets() -> List[Tuple[str, str]]:
    """List CPU presets as ``(name, description)`` pairs."""
    return list(_core.presets())


def gpu_presets() -> List[str]:
    """List GPU presets."""
    return list(_core.gpu_presets())


def dram_presets() -> List[Tuple[str, str]]:
    """List DRAM technology presets (``mem.dram.preset``, GPU
    ``dram.preset``) as ``(name, description)`` pairs."""
    return list(_core.dram_presets())


def _load_dram_preset(tree: Dict[str, Any], dram: Dict[str, Any], name: Any) -> None:
    """Load DRAM preset ``name`` into the DRAM object ``dram`` of ``tree``."""
    core = tree.get("freq_ghz", tree.get("clock_ghz", 0.0))
    loaded = json.loads(_core.apply_dram_preset(json.dumps(dram), str(name), float(core or 0.0)))
    dram.clear()
    dram.update(loaded)


class Config:
    """A CPU simulation configuration (engine ``SimConfig``)."""

    def __init__(self, tree: Dict[str, Any] | None = None):
        """Wrap a complete configuration tree (default: ``ooo-medium``)."""
        self._tree: Dict[str, Any] = tree if tree is not None else json.loads(_core.preset_config("ooo-medium"))

    # ------------------------------------------------------------ creation
    @classmethod
    def preset(cls, name: str, **overrides: Any) -> "Config":
        """Start from a named preset; keyword overrides use ``__`` for dots
        (``Config.preset("ooo-small", ooo__rob_size=96)``)."""
        cfg = cls(json.loads(_core.preset_config(name)))
        for k, v in overrides.items():
            cfg.set(k.replace("__", "."), v)
        return cfg

    @classmethod
    def from_dict(cls, partial: Dict[str, Any]) -> "Config":
        """Merge a partial tree (optionally containing ``"preset"``) over a preset."""
        return cls(json.loads(_core.normalize_config(json.dumps(partial))))

    @classmethod
    def from_file(cls, path: PathLike) -> "Config":
        """Load a JSON or TOML file (TOML needs Python 3.11+ or ``tomli``)."""
        p = Path(path)
        text = read_text(p)
        if p.suffix.lower() == ".toml":
            try:
                import tomllib  # type: ignore[import-not-found]
            except ModuleNotFoundError:  # pragma: no cover
                import tomli as tomllib  # type: ignore[no-redef]
            data = tomllib.loads(text)
            # TOML has no null: a removed cache level is written `false`.
            mem = data.get("mem")
            if isinstance(mem, dict):
                for level in ("l2", "l3"):
                    if mem.get(level) is False:
                        mem[level] = None
        else:
            data = json.loads(text)
        return cls.from_dict(data)

    # ------------------------------------------------------------- access
    def _walk(self, path: str, create: bool = False) -> Tuple[Any, str]:
        parts = path.split(".")
        node: Any = self._tree
        for p in parts[:-1]:
            if isinstance(node, list):
                node = node[int(p)]
            else:
                if p not in node:
                    raise KeyError(f"unknown config key `{p}` in `{path}`; valid: {sorted(node)}")
                if node[p] is None:
                    raise KeyError(f"`{path}`: `{p}` is disabled (null); set it to a dict first")
                node = node[p]
        last = parts[-1]
        if isinstance(node, list):
            return node, last
        if last not in node and not create:
            raise KeyError(f"unknown config key `{last}` in `{path}`; valid: {sorted(node)}")
        return node, last

    def get(self, path: str, default: Any = ...) -> Any:
        """The value at a dotted path (``"mem.l1d.size_kb"``); raises
        ``KeyError`` for an unknown key unless ``default`` is given."""
        try:
            node, last = self._walk(path)
        except KeyError:
            if default is ...:
                raise
            return default
        return node[int(last)] if isinstance(node, list) else node[last]

    def set(self, path: str, value: Any) -> "Config":
        """Set a value by dotted path; returns ``self`` for chaining.
        Setting a DRAM ``preset`` (``mem.dram.preset``, GPU ``dram.preset``)
        loads that DRAM technology into the DRAM keys."""
        node, last = self._walk(path)
        if isinstance(node, list):
            node[int(last)] = value
        else:
            if last == "preset" and path.split(".")[-2:-1] == ["dram"]:
                _load_dram_preset(self._tree, node, value)
                return self
            node[last] = value
        return self

    __getitem__ = get

    def __setitem__(self, path: str, value: Any) -> None:
        self.set(path, value)

    def update(self, values: Dict[str, Any]) -> "Config":
        """Set several dotted paths from a dict; returns ``self``."""
        for k, v in values.items():
            self.set(k, v)
        return self

    def copy(self: _C) -> _C:
        """An independent deep copy (of the same class)."""
        return type(self)(copy.deepcopy(self._tree))

    def validate(self) -> "Config":
        """Validate with the engine (raises ``ValueError``) and normalize."""
        self._tree = json.loads(_core.normalize_config(json.dumps(self._tree)))
        return self

    def to_dict(self) -> Dict[str, Any]:
        """The configuration tree as a (deep-copied) dict."""
        return copy.deepcopy(self._tree)

    def to_json(self, indent: int | None = 2) -> str:
        """The configuration as JSON (``simpipe -c`` reads it)."""
        return json.dumps(self._tree, indent=indent)

    def to_toml(self) -> str:
        """The configuration as TOML (a removed cache level is written
        ``l3 = false``, since TOML has no null; :meth:`from_file` and
        ``simpipe -c`` read it back as removed)."""
        return _core.config_to_toml(self.to_json(indent=None))

    def save(self, path: PathLike) -> None:
        """Write the configuration to ``path``: TOML for a ``.toml`` file,
        JSON otherwise. :meth:`from_file` and ``simpipe -c`` read both."""
        p = Path(path)
        write_text(p, self.to_toml() if p.suffix.lower() == ".toml" else self.to_json() + "\n")

    def keys(self, prefix: str = "") -> Iterator[str]:
        """Iterate all leaf paths (optionally under ``prefix``)."""

        def walk(node: Any, p: str) -> Iterator[str]:
            if isinstance(node, dict):
                for k, v in node.items():
                    yield from walk(v, f"{p}.{k}" if p else k)
            else:
                yield p

        root = self.get(prefix) if prefix else self._tree
        yield from walk(root, prefix)

    @property
    def name(self) -> str:
        """The configuration's name (the preset it started from, unless changed)."""
        return self._tree.get("name", "")

    def __repr__(self) -> str:
        return f"Config(name={self.name!r}, model={self._tree.get('model')!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Config) and other._tree == self._tree


class GpuConfig(Config):
    """A GPU configuration (engine ``GpuConfig``)."""

    def __init__(self, tree: Dict[str, Any] | None = None):
        """Wrap a complete GPU configuration tree (default: ``edu-small``)."""
        super().__init__(tree if tree is not None else json.loads(_core.gpu_preset_config("edu-small")))

    @classmethod
    def preset(cls, name: str, **overrides: Any) -> "GpuConfig":  # type: ignore[override]
        """Start from a named GPU preset; keyword overrides use ``__`` for
        dots (``GpuConfig.preset("edu-small", l1__hit_latency=20)``)."""
        cfg = cls(json.loads(_core.gpu_preset_config(name)))
        for k, v in overrides.items():
            cfg.set(k.replace("__", "."), v)
        return cfg

    @classmethod
    def from_dict(cls, partial: Dict[str, Any]) -> "GpuConfig":  # type: ignore[override]
        """Merge a partial tree (optionally containing ``"preset"``, default
        ``edu-small``) over a GPU preset."""
        partial = dict(partial)
        tree = json.loads(_core.gpu_preset_config(partial.pop("preset", "edu-small")))
        # A DRAM preset is loaded first; the keys given with it override it.
        dram = partial.get("dram")
        if isinstance(dram, dict) and "preset" in dram:
            if "clock_ghz" in partial:
                tree["clock_ghz"] = partial["clock_ghz"]
            _load_dram_preset(tree, tree["dram"], dram["preset"])

        def merge(dst: Dict[str, Any], src: Dict[str, Any], at: str) -> None:
            for k, v in src.items():
                if k not in dst:
                    raise KeyError(f"unknown GPU config key `{at}{k}`; valid: {sorted(dst)}")
                if isinstance(v, dict) and isinstance(dst[k], dict):
                    merge(dst[k], v, f"{at}{k}.")
                else:
                    dst[k] = v

        merge(tree, partial, "")
        return cls(tree).validate()

    def to_toml(self) -> str:
        """The GPU configuration as TOML (``simpipe gpu -c`` reads it)."""
        return _core.gpu_config_to_toml(self.to_json(indent=None))

    def validate(self) -> "GpuConfig":
        """Validate with the engine (raises ``ValueError``); returns ``self``."""
        _core.Gpu(self.to_json())  # constructing validates
        return self
