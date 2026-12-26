"""The :class:`Arch` mixin shared by :class:`~simpipe.arch.CpuArch` and
:class:`~simpipe.arch.GpuArch`: conversion to and from configurations,
partial TOML/JSON files, validation, diffs and installation."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar, Union

from .. import _core
from .._text import read_text, write_text
from . import _engine
from ._fields import ArchError, FrozenMap, Node, node_repr, value_repr

if TYPE_CHECKING:  # pragma: no cover
    from ..config import Config
    from .figure import Figure

PathLike = Union[str, Path]
_A = TypeVar("_A", bound="Arch")

#: An architecture name, as ``simpipe arch install`` and the library accept
#: it: a letter or digit, then up to 63 letters, digits, ``.``, ``_`` or ``-``.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_name(name: Any, field: str = "name") -> None:
    """Raise :class:`ArchError` unless ``name`` is a valid architecture name
    (the same rule as ``simpipe arch install``): it becomes a file name."""
    if not name:
        raise ArchError("must not be empty", [field])
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ArchError(
            "must be a valid architecture name: a letter or digit, then letters, digits, '.', '_' or '-'; "
            f"at most 64 (got {name!r})",
            [field],
        )


# `[arch]` keys other than name/description, kept for round trips.
META_KEYS = ("name", "description", "kind", "author", "version", "tags")


class Arch(Node):
    """Behaviour shared by :class:`CpuArch` and :class:`GpuArch`.

    Subclasses are frozen dataclasses with ``name``, ``description`` and
    ``preset`` fields; they implement the mapping to the engine's complete
    configuration tree.
    """

    _ROOT = True
    _KIND: ClassVar[str] = ""
    _DEFAULT_PRESET: ClassVar[str] = ""
    # Top-level config keys that are run controls, not hardware.
    _RUN_KEYS: ClassVar[Tuple[str, ...]] = ()

    name: str
    description: str
    preset: str

    # ------------------------------------------------------------ subclass hooks
    def _full_tree(self) -> Dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def _base_tree(cls, preset: str) -> Dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def _complete(cls, partial: Dict[str, Any]) -> Dict[str, Any]:
        """A partial tree (with ``preset``) merged and validated by the engine."""
        raise NotImplementedError

    @classmethod
    def _from_full(cls: Type[_A], tree: Dict[str, Any], preset: str, meta: Mapping[str, Any]) -> _A:
        raise NotImplementedError

    @classmethod
    def _config_class(cls) -> Any:
        raise NotImplementedError

    @classmethod
    def _infer_preset(cls, tree: Mapping[str, Any]) -> str:
        raise NotImplementedError

    # ----------------------------------------------------------------- config
    def to_config(self) -> "Config":
        """The complete engine configuration (:class:`simpipe.Config`, or
        :class:`simpipe.GpuConfig` for a GPU). Run controls (``sim.*``)
        have the engine defaults."""
        cfg = self._config_class()(self._full_tree())
        # The base preset and the metadata are not part of the engine tree;
        # they ride along so that from_config(a.to_config()) == a.
        cfg._arch = {"preset": self.preset, **self._meta()}
        return cfg  # type: ignore[no-any-return]

    @classmethod
    def from_config(cls: Type[_A], config: Union["Config", Mapping[str, Any], PathLike], *, preset: Optional[str] = None) -> _A:
        """Build from a :class:`~simpipe.Config`, a (partial) config dict, or
        a JSON/TOML file. Unknown keys raise :class:`ArchError`; run
        controls (``sim.*``) are ignored.

        ``preset`` is the base preset recorded in the architecture; by
        default the one the source names, else the configuration's name
        when it is a preset, else the closest preset.
        """
        if isinstance(config, (str, Path)):
            src = Path(config)
            return cls._from_partial(read_tree(src), preset, str(src.resolve().parent))
        if isinstance(config, Mapping):
            return cls._from_partial(dict(config), preset)
        to_dict = getattr(config, "to_dict", None)
        if to_dict is None:
            raise ArchError(f"cannot build a {cls.__name__} from a {type(config).__name__}")
        tree = to_dict()
        meta: Dict[str, Any] = dict(getattr(config, "_arch", None) or {})
        p = preset or meta.pop("preset", None) or cls._infer_preset(tree)
        meta.pop("preset", None)
        return cls._from_full(tree, p, meta)

    @classmethod
    def _from_partial(cls: Type[_A], tree: Dict[str, Any], preset: Optional[str], source_dir: str = "") -> _A:
        tree = copy.deepcopy(tree)
        meta = tree.pop("arch", None) or {}
        if not isinstance(meta, Mapping):
            raise ArchError(f"`arch` must be a table (got {type(meta).__name__})")
        meta = dict(meta)
        if source_dir:
            meta["_source_dir"] = source_dir
        kind = meta.get("kind")
        if kind and kind != cls._KIND:
            raise ArchError(f"this is a {kind.upper()} architecture; load it with {'CpuArch' if kind == 'cpu' else 'GpuArch'}")
        named_preset = tree.get("preset")
        full = cls._complete(tree)
        p = preset or named_preset or cls._infer_preset(full)
        return cls._from_full(full, p, meta)

    def _meta(self) -> Dict[str, Any]:
        m: Dict[str, Any] = {"name": self.name, "description": self.description, "kind": self._KIND}
        extra = getattr(self, "_extra_meta", None)
        if extra:
            m.update(extra.thaw())
        return m

    @staticmethod
    def _extra(meta: Mapping[str, Any]) -> FrozenMap:
        return FrozenMap({k: v for k, v in meta.items()
                          if k not in ("name", "description", "kind", "preset") and not k.startswith("_")})

    def _component_classes(self) -> Dict[str, type]:
        """``{unit name: class}`` of the units given as class objects."""
        return {}

    # ------------------------------------------------------------ partial trees
    def to_dict(self, partial: bool = True) -> Dict[str, Any]:
        """The architecture as a config tree. ``partial=True`` (default)
        gives the file form: an ``arch`` metadata table, ``preset`` and only
        the keys that differ from the preset. ``partial=False`` gives the
        complete engine tree."""
        full = self._full_tree()
        if not partial:
            return full
        base = self._base_tree(self.preset)
        _align_dram(base, full, self._KIND)
        out: Dict[str, Any] = {"arch": {k: v for k, v in self._meta().items() if v != "" or k == "name"}, "preset": self.preset}
        d = tree_diff(full, base, skip=self._RUN_KEYS)
        dram_key = "mem" if self._KIND == "cpu" else None
        dram_full = full[dram_key]["dram"] if dram_key else full["dram"]
        if dram_full.get("preset", "custom") != "custom":
            # Name the technology so the loader loads it before the overrides.
            node = d.setdefault(dram_key, {}) if dram_key else d
            node.setdefault("dram", {})["preset"] = dram_full["preset"]
            node["dram"] = {"preset": dram_full["preset"], **{k: v for k, v in node["dram"].items() if k != "preset"}}
        out.update(d)
        return out

    def to_json(self, partial: bool = True, indent: Optional[int] = 2) -> str:
        """The architecture as JSON (see :meth:`to_dict`)."""
        return json.dumps(self.to_dict(partial), indent=indent)

    def to_toml(self, partial: bool = True) -> str:
        """The architecture as TOML (see :meth:`to_dict`). ``simpipe -c``
        and :meth:`load` read it back."""
        tree = self.to_dict(partial)
        return to_toml(tree, header=f"simpipe architecture `{self.name}` ({self._KIND.upper()})")

    def save(self, path: PathLike) -> Path:
        """Write the architecture file: TOML for ``.toml``, JSON otherwise.
        Architectures using a Python component class defined in a notebook
        or script (``__main__``) can't be saved: move the class to a module.
        Returns the path."""
        self._check_saveable()
        p = Path(path)
        write_text(p, self.to_toml() if p.suffix.lower() == ".toml" else self.to_json() + "\n")
        return p

    @classmethod
    def load(cls: Type[_A], path: PathLike) -> _A:
        """Read an architecture file (TOML or JSON, partial or complete)."""
        return cls.from_config(path)

    @classmethod
    def from_library(cls: Type[_A], name: str) -> _A:
        """A ready-made architecture from the built-in library or the user
        architectures directory (see :mod:`simpipe.arch.library`)."""
        from . import library

        a = library.load(name)
        if not isinstance(a, cls):
            raise ArchError(f"`{name}` is a {a._KIND.upper()} architecture; use {type(a).__name__}.from_library")
        return a

    def install(self, name: Optional[str] = None, overwrite: bool = False) -> Path:
        """Install the architecture into the user architectures directory
        (``simpipe arch path``) as ``name`` (default: :attr:`name`), so that
        ``simpipe run -c NAME``, the desktop app and
        :func:`simpipe.arch.library.load` find it. Returns the installed
        file.

        The directories of Python units (``path``, or the directory of the
        module a component class comes from when it is not an installed
        package) are copied with it; components defined in a notebook can't
        be installed. Installing is the consent for the command line and the
        app to import that code when Python mode is on.

        ``name`` must be a valid architecture name (a letter or digit, then
        letters, digits, ``.``, ``_`` or ``-``; at most 64), else
        :class:`ArchError`.

        >>> CpuArch.preset("inorder-dual", name="edge").install()   # doctest: +SKIP
        PosixPath('.../simpipe/architectures/edge.toml')
        """
        import tempfile

        name = self.name if name is None else name
        check_name(name)
        self._check_saveable()
        arch = self._for_install()
        with tempfile.TemporaryDirectory(prefix="simpipe-arch-") as tmp:
            # A fixed file name: the architecture's name never becomes a path here.
            p = arch.save(Path(tmp) / "arch.toml")
            try:
                return Path(_core.arch_install(str(p), name, overwrite))
            except ValueError as e:
                raise ArchError(str(e)) from None

    def _for_install(self: _A) -> _A:
        """A copy whose Python units name absolute directories: relative
        paths resolved against the file it came from (or the current
        directory), component classes from module files given their
        package's directory."""
        return self

    def _check_saveable(self) -> None:
        """Raise if the architecture refers to classes that can't be named
        in a file (custom units defined in ``__main__``)."""

    # --------------------------------------------------------------- checks
    def validate(self: _A) -> _A:
        """Validate with the engine (the source of truth); raises
        :class:`ArchError` listing every problem. Returns ``self``."""
        try:
            self._engine_check(self._full_tree())
        except ValueError as e:
            msgs = [m.strip() for m in re.split(r";\s+(?=[a-z_]+(?:\.[A-Za-z0-9_]+)*\b)", str(e)) if m.strip()]
            msgs = [self._arch_path(m) for m in msgs] or [str(e)]
            raise ArchError("; ".join(msgs), messages=msgs) from None
        return self

    def _engine_check(self, tree: Dict[str, Any]) -> None:
        raise NotImplementedError

    def _arch_path(self, message: str) -> str:
        """An engine message with config paths renamed to field paths."""
        return message

    def diff(self, other: "Arch") -> Dict[str, Tuple[Any, Any]]:
        """``{dotted config path: (self value, other value)}`` for every
        configuration value that differs (lists compared whole)."""
        a = dict(_engine.leaves(self._full_tree()))
        b = dict(_engine.leaves(other._full_tree()))
        out: Dict[str, Tuple[Any, Any]] = {}
        for k in list(a) + [k for k in b if k not in a]:
            if k.split(".")[0] in self._RUN_KEYS:
                continue
            va, vb = a.get(k), b.get(k)
            if va != vb:
                out[k] = (va, vb)
        return out

    # ---------------------------------------------------------- python units
    @property
    def needs_python(self) -> bool:
        """True if a custom unit is implemented in Python (``python:...``)."""
        return bool(self.python_components())

    def python_components(self) -> Dict[str, str]:
        """``{unit name: impl}`` for every Python-implemented custom unit."""
        return {}

    # ------------------------------------------------------------- figure
    def figure(self, theme: str = "light", detail: str = "auto", width: int = 1200) -> "Figure":
        """The architecture figure (SVG), drawn from its connectivity and
        compute; displays inline in Jupyter. ``theme``: ``"light"`` or
        ``"dark"``; ``detail``: ``"auto"``, ``"chip"`` or ``"core"``."""
        from .figure import Figure

        return Figure.of(self, theme=theme, detail=detail, width=width)

    # ----------------------------------------------------------------- repr
    def _repr_html_(self) -> str:
        from .figure import summary_card

        return summary_card(self)

    def __repr__(self) -> str:
        cls = type(self)
        if self.preset == self._DEFAULT_PRESET:
            return node_repr(self, None)
        base = cls.from_preset(self.preset)  # type: ignore[attr-defined]
        parts = [repr(self.preset)]
        for path, v in _flat_diff(self, base):
            parts.append(f"{path}={value_repr(v)}")
        return f"{cls.__name__}.preset({', '.join(parts)})"


def _flat_diff(a: Any, b: Any, prefix: str = "") -> List[Tuple[str, Any]]:
    """``(field__path, value)`` of ``a`` that differ from ``b``."""
    import dataclasses

    out: List[Tuple[str, Any]] = []
    for f in dataclasses.fields(a):
        if f.name.startswith("_") or not f.repr:
            continue
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if va == vb:
            continue
        p = f"{prefix}{f.name}"
        if isinstance(va, Node) and type(va) is type(vb) and not isinstance(va, Arch):
            out.extend(_flat_diff(va, vb, p + "__"))
        else:
            out.append((p, va))
    return out


# ------------------------------------------------------------------ tree helpers
def tree_diff(full: Any, base: Any, skip: Sequence[str] = ()) -> Dict[str, Any]:
    """The keys of ``full`` that differ from ``base``: nested tables are
    recursed into, lists and tagged tables (``kind``) are compared whole."""
    out: Dict[str, Any] = {}
    for k, v in full.items():
        if k in skip:
            continue
        b = base.get(k, _MISSING) if isinstance(base, dict) else _MISSING
        if b is _MISSING:
            out[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(b, dict) and v and "kind" not in v and "kind" not in b:
            sub = tree_diff(v, b)
            if sub:
                out[k] = sub
        elif v != b:
            out[k] = copy.deepcopy(v)
    return out


_MISSING = object()


def _align_dram(base: Dict[str, Any], full: Dict[str, Any], kind: str) -> None:
    """Load ``full``'s DRAM technology into ``base`` so the partial tree
    lists only the overrides."""
    if kind == "cpu":
        b, f, ghz = base["mem"]["dram"], full["mem"]["dram"], full["freq_ghz"]
        if f.get("preset", "custom") != "custom" and f["preset"] != b.get("preset"):
            base["mem"]["dram"] = _engine.apply_dram_preset(b, f["preset"], ghz)
    else:
        b, f, ghz = base["dram"], full["dram"], full["clock_ghz"]
        if f.get("preset", "custom") != "custom" and f["preset"] != b.get("preset"):
            base["dram"] = _engine.apply_dram_preset(b, f["preset"], ghz)


def read_tree(path: PathLike) -> Dict[str, Any]:
    """A JSON or TOML file as a tree (TOML read by the engine, so every
    Python version reads it; a removed cache level written ``false``
    becomes ``None``)."""
    p = Path(path)
    try:
        text = read_text(p)
    except OSError as e:
        raise ArchError(f"{p}: {e.strerror or e}") from None
    try:
        if p.suffix.lower() == ".toml":
            tree = json.loads(_toml_to_json(text))
        else:
            tree = json.loads(text)
    except ValueError as e:
        raise ArchError(f"{p}: {e}") from None
    except RecursionError:
        raise ArchError(f"{p}: nested too deeply to be an architecture") from None
    if not isinstance(tree, dict):
        raise ArchError(f"{p}: expected a table at the top level")
    if _depth(tree) > _MAX_DEPTH:
        raise ArchError(f"{p}: nested more than {_MAX_DEPTH} levels deep, deeper than any architecture")
    return tree


#: Deepest nesting of tables and lists an architecture file may have (the
#: real ones need fewer than 10); deeper trees are refused before the
#: recursive code that walks them.
_MAX_DEPTH = 64


def _depth(tree: Any) -> int:
    """Nesting depth of tables and lists in ``tree``, without recursion."""
    deepest, stack = 0, [(tree, 1)]
    while stack:
        node, d = stack.pop()
        if d > deepest:
            deepest = d
            if d > _MAX_DEPTH:
                return d
        children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
        stack.extend((c, d + 1) for c in children if isinstance(c, (dict, list)))
    return deepest


def _toml_to_json(text: str) -> str:
    """TOML text as JSON, read by the engine (removed cache levels written
    ``l2 = false`` become null, as in every loader)."""
    return str(_core.toml_to_json(text))


# ------------------------------------------------------------------ TOML writer
_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(k: str) -> str:
    return k if _BARE.match(k) else json.dumps(k)


def _scalar(v: Any, path: str) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise ArchError(f"`{path}` = {v} can't be written to TOML")
        r = repr(v)
        return r if any(c in r for c in ".en") else r + ".0"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if v is None:
        # TOML has no null: a removed cache level is written `false`.
        return "false"
    if isinstance(v, list):
        return "[" + ", ".join(_scalar(x, path) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_scalar(x, f'{path}.{k}')}" for k, x in v.items()) + " }" if v else "{}"
    raise ArchError(f"`{path}`: can't write a {type(v).__name__} to TOML")


def _is_table_array(v: Any) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(x, dict) for x in v)


def _is_flat_table_array(v: Any) -> bool:
    return _is_table_array(v) and all(
        not isinstance(x, (dict, list)) or x == {} for item in v for x in item.values()
    )


def to_toml(tree: Mapping[str, Any], header: str = "") -> str:
    """A tree as TOML: scalars and inline arrays first, then tables and
    arrays of tables. ``None`` is written ``false`` (a removed cache level)."""
    lines: List[str] = [f"# {header}", ""] if header else []

    def is_table(v: Any) -> bool:
        return (isinstance(v, dict) and bool(v)) or _is_table_array(v)

    def table(node: Mapping[str, Any], path: List[str], array: bool) -> None:
        if path:
            if lines and lines[-1] != "":
                lines.append("")
            dotted = ".".join(_key(p) for p in path)
            lines.append(f"[[{dotted}]]" if array else f"[{dotted}]")
        for k, v in node.items():
            here = ".".join(path + [k])
            if _is_flat_table_array(v):
                # A list of small flat tables (`ops`): one inline table a line.
                lines.append(f"{_key(k)} = [")
                lines.extend(f"    {_scalar(item, here)}," for item in v)
                lines.append("]")
            elif not is_table(v):
                lines.append(f"{_key(k)} = {_scalar(v, here)}")
        for k, v in node.items():
            if isinstance(v, dict) and v:
                table(v, path + [k], False)
            elif _is_table_array(v) and not _is_flat_table_array(v):
                for item in v:
                    table(item, path + [k], True)

    table(tree, [], False)
    return "\n".join(lines).rstrip() + "\n"
