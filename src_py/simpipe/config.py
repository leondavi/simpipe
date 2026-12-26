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
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Tuple, TypeVar, Union

from . import _core
from ._text import read_text, write_text

PathLike = Union[str, Path]
_C = TypeVar("_C", bound="Config")

if TYPE_CHECKING:  # pragma: no cover
    from .arch import Figure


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


def _sets_kind(path: str) -> bool:
    """Whether dotted ``path`` sets a prefetcher's ``kind`` or a whole
    prefetcher (these go first in a list of overrides)."""
    parts = path.strip().split(".")
    return parts[-1] == "prefetcher" or (len(parts) >= 2 and parts[-2:] == ["prefetcher", "kind"])


def _parse_setting(text: str) -> Any:
    """The value of a ``KEY=VALUE`` override, as the engine reads it: JSON
    where it parses, else the text itself. A list or object that is not
    valid JSON only because of single backslashes (a Windows path written
    as is) is read with every backslash taken literally."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    if text.startswith(("[", "{")) and "\\" in text:
        try:
            return json.loads(text.replace("\\", "\\\\"))
        except ValueError:
            pass
    return text


def _kind_first(items: Iterable[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
    """Order ``(path, value)`` overrides as the engine applies a list of
    them: those that set a prefetcher's ``kind`` (or a whole prefetcher)
    first, the others after them in their order. A kind change resets that
    prefetcher to the new kind's defaults, so a parameter of it in the same
    list applies to the new kind wherever it appears."""
    items = list(items)
    return [kv for kv in items if _sets_kind(kv[0])] + [kv for kv in items if not _sets_kind(kv[0])]


class Config:
    """A CPU simulation configuration (engine ``SimConfig``)."""

    def __init__(self, tree: Dict[str, Any] | None = None):
        """Wrap a complete configuration tree (default: ``ooo-medium``)."""
        self._tree: Dict[str, Any] = tree if tree is not None else json.loads(_core.preset_config("ooo-medium"))

    # ------------------------------------------------------------ creation
    @classmethod
    def preset(cls, name: str, **overrides: Any) -> "Config":
        """Start from a named preset; keyword overrides use ``__`` for dots
        (``Config.preset("ooo-small", ooo__rob_size=96)``) and apply as
        :meth:`update` does."""
        cfg = cls(json.loads(_core.preset_config(name)))
        return cfg.update({k.replace("__", "."): v for k, v in overrides.items()})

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
        loads that DRAM technology into the DRAM keys. Changing a
        prefetcher's ``kind`` resets that prefetcher to the new kind's
        default parameters (setting the same kind keeps them)."""
        try:
            node, last = self._walk(path)
        except KeyError:
            parts = path.split(".")
            if len(parts) >= 2 and parts[-2] == "prefetcher":
                pf, name = self._walk(path, create=True)
                if isinstance(pf, dict) and "kind" in pf:
                    params = ", ".join(k for k in pf if k != "kind") or "none"
                    raise KeyError(
                        f"`{path}`: the `{pf['kind']}` prefetcher has no parameter `{name}` (its parameters: {params})"
                    ) from None
            raise
        if isinstance(node, list):
            node[int(last)] = value
        else:
            parts = path.split(".")
            if last == "preset" and parts[-2:-1] == ["dram"]:
                _load_dram_preset(self._tree, node, value)
                return self
            if last == "kind" and parts[-2:-1] == ["prefetcher"] and node.get("kind") != value:
                defaults = _core.prefetcher_default(str(value))
                node.clear()
                node.update(json.loads(defaults) if defaults is not None else {"kind": value})
                return self
            node[last] = value
        return self

    __getitem__ = get

    def __setitem__(self, path: str, value: Any) -> None:
        self.set(path, value)

    def update(self, values: Dict[str, Any]) -> "Config":
        """Set several dotted paths from a dict; returns ``self``. As in
        ``simpipe run -s``, a prefetcher's ``kind`` is set before the other
        keys, so ``{"mem.l1d.prefetcher.degree": 8,
        "mem.l1d.prefetcher.kind": "next_line"}`` gives a next-line
        prefetcher of degree 8 in either order."""
        for k, v in _kind_first(values.items()):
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

    def figure(self, theme: str = "light", detail: str = "auto", width: int = 1200) -> "Figure":
        """The architecture figure of this configuration: an SVG drawn from
        its connectivity and compute amounts, which displays inline in
        Jupyter (``.svg`` holds the text, ``.save(path)`` writes it).

        ``theme`` is ``"light"`` or ``"dark"``; ``detail`` is ``"auto"``,
        ``"chip"`` (every core a compact tile) or ``"core"`` (one core in
        full detail); ``width`` is in pixels."""
        from .arch import Figure

        return Figure(_core.arch_figure(self.to_json(indent=None), "cpu", theme, detail, width))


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
        ``edu-small``) over a GPU preset, by the engine's rules (as ``simpipe
        gpu -c`` reads a file): an ``arch`` metadata table is dropped, a
        ``dram.preset`` is loaded before the keys given with it, and unknown
        keys raise ``KeyError``."""
        try:
            tree = json.loads(_core.gpu_normalize_config(json.dumps(dict(partial))))
        except ValueError as e:
            if "unknown GPU config key" in str(e):
                raise KeyError(str(e)) from None
            raise
        return cls(tree)

    def to_toml(self) -> str:
        """The GPU configuration as TOML (``simpipe gpu -c`` reads it)."""
        return _core.gpu_config_to_toml(self.to_json(indent=None))

    def validate(self) -> "GpuConfig":
        """Validate with the engine (raises ``ValueError``); returns ``self``."""
        _core.Gpu(self.to_json())  # constructing validates
        return self

    def figure(self, theme: str = "light", detail: str = "auto", width: int = 1200) -> "Figure":
        """The architecture figure of this GPU configuration (see
        :meth:`Config.figure`; ``detail="core"`` draws one CU)."""
        from .arch import Figure

        return Figure(_core.arch_figure(self.to_json(indent=None), "gpu", theme, detail, width))
