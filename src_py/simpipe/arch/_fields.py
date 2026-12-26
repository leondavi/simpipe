"""Field metadata, coercion, validation and tree mapping for the builder.

Every builder class is a frozen dataclass deriving from :class:`Node`.
Fields are declared with :func:`fld`, which records the field's unit, range,
choices and config key. :meth:`Node.__post_init__` coerces and checks every
field once, at construction, so instances are always valid on the Python
side (the engine checks the rest in ``Arch.validate()``).
"""

from __future__ import annotations

import dataclasses
import math
import typing
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar, Union

from .units import Quantity, parse_freq, parse_size

_N = TypeVar("_N", bound="Node")

U32 = (1 << 32) - 1


class ArchError(ValueError):
    """An invalid architecture: a wrong type, a value out of range, an
    unknown key, or an engine validation failure.

    ``str(err)`` names the dotted path of the field (``core.rob_size must be
    >= 1 (got 0)``). ``messages`` lists every problem when several were
    found at once (engine validation reports them all).
    """

    def __init__(self, detail: str, path: Sequence[str] = (), owner: str = "", messages: Sequence[str] = ()):
        self.detail = detail
        self.path: Tuple[str, ...] = tuple(path)
        self.owner = owner
        self.messages: List[str] = list(messages) or [self._text()]
        super().__init__(self._text())

    def _text(self) -> str:
        where = ".".join(([self.owner] if self.owner else []) + list(self.path))
        if not where:
            return self.detail
        return f"{where} {self.detail}"

    def under(self, segment: str, owner: str = "") -> "ArchError":
        """The same error, seen from the parent field ``segment``."""
        if len(self.messages) > 1:
            return ArchError(self.detail, (segment,) + self.path, owner, [f"{segment}.{m}" for m in self.messages])
        return ArchError(self.detail, (segment,) + self.path, owner)

    def __reduce__(self) -> Any:
        return (ArchError, (self.detail, self.path, self.owner, self.messages))


class FrozenMap(Mapping[str, Any]):
    """A read-only, hashable mapping with sorted keys (``params`` of custom
    units, ``energy.overrides``). Lists inside become tuples and tables
    become :class:`FrozenMap`, so the whole value is hashable; :meth:`thaw`
    gives plain ``dict``/``list`` values back.

    >>> m = FrozenMap({"n": 4, "m": 4})
    >>> list(m), m["n"], dict(m)
    (['m', 'n'], 4, {'m': 4, 'n': 4})
    """

    __slots__ = ("_items", "_index")

    def __init__(self, value: Union[Mapping[str, Any], Sequence[Tuple[str, Any]], None] = None):
        pairs = value.items() if isinstance(value, Mapping) else (value or ())
        items = []
        for k, v in pairs:
            if not isinstance(k, str):
                raise ArchError(f"keys must be strings (got {k!r})")
            items.append((k, _freeze(v)))
        items.sort(key=lambda kv: kv[0])
        for (a, _), (b, _) in zip(items, items[1:]):
            if a == b:
                raise ArchError(f"key {a!r} is given twice")
        self._items: Tuple[Tuple[str, Any], ...] = tuple(items)
        self._index = {k: v for k, v in self._items}

    def __getitem__(self, key: str) -> Any:
        return self._index[key]

    def __iter__(self) -> Iterator[str]:
        return (k for k, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(self._items)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenMap):
            return self._items == other._items
        if isinstance(other, Mapping):
            return self == FrozenMap(other)
        return NotImplemented

    def items_tuple(self) -> Tuple[Tuple[str, Any], ...]:
        """The sorted ``(key, value)`` pairs."""
        return self._items

    def thaw(self) -> Dict[str, Any]:
        """A plain ``dict`` (nested lists and dicts restored)."""
        return {k: _thaw(v) for k, v in self._items}

    def __repr__(self) -> str:
        return "{" + ", ".join(f"{k!r}: {v!r}" for k, v in self._items) + "}"


def _freeze(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, Mapping) and not isinstance(v, FrozenMap):
        return FrozenMap(v)
    if isinstance(v, (str, int, float, bool, FrozenMap)) or v is None:
        return v
    raise ArchError(f"values must be numbers, strings, booleans, lists or tables (got {type(v).__name__})")


def _thaw(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_thaw(x) for x in v]
    if isinstance(v, FrozenMap):
        return v.thaw()
    return v


def fld(
    default: Any,
    *,
    unit: Optional[str] = None,
    min: Optional[float] = None,
    max: Optional[float] = None,
    choices: Optional[Sequence[str]] = None,
    key: Optional[str] = None,
    doc: str = "",
    compare: bool = True,
    repr: bool = True,
) -> Any:
    """A dataclass field with builder metadata.

    ``unit`` is the field's unit (``"KiB"``, ``"B"``, ``"GHz"``, ``"cycles"``);
    sizes and frequencies then accept strings and quantities. ``min`` and
    ``max`` bound numbers, ``choices`` lists the accepted strings, ``key``
    is the config key when it differs from the field name.
    """
    meta = {"unit": unit, "min": min, "max": max, "choices": tuple(choices) if choices else None, "key": key, "doc": doc}
    return dataclasses.field(default=default, metadata=meta, compare=compare, repr=repr)


class _Spec:
    """How one field is coerced and mapped to the config tree."""

    __slots__ = ("name", "key", "hint", "meta", "coerce", "default")

    def __init__(self, f: "dataclasses.Field[Any]", hint: Any):
        self.name = f.name
        self.meta = dict(f.metadata)
        self.key: str = self.meta.get("key") or f.name
        self.hint = hint
        self.default = f.default
        self.coerce: Callable[[Any], Any] = _coercer(hint, self.meta)


_SPECS: Dict[type, List[_Spec]] = {}


def specs(cls: type) -> List[_Spec]:
    """The field specs of a builder class (computed once)."""
    s = _SPECS.get(cls)
    if s is None:
        hints = typing.get_type_hints(cls)
        s = [_Spec(f, hints[f.name]) for f in dataclasses.fields(cls) if not f.name.startswith("_")]
        _SPECS[cls] = s
    return s


def _is_node(t: Any) -> bool:
    return isinstance(t, type) and issubclass(t, Node)


def _coercer(hint: Any, meta: Dict[str, Any]) -> Callable[[Any], Any]:
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    unit = meta.get("unit")
    lo, hi, choices = meta.get("min"), meta.get("max"), meta.get("choices")

    if hint is bool:
        def c_bool(v: Any) -> bool:
            if isinstance(v, bool):
                return v
            raise ArchError(f"must be true or false (got {v!r})")
        return c_bool

    if hint is int:
        lo_i = 0 if lo is None else lo
        hi_i = U32 if hi is None else hi

        def c_int(v: Any) -> int:
            if isinstance(v, bool):
                raise ArchError(f"must be an integer (got {v!r})")
            if unit in ("KiB", "B") and isinstance(v, (str, Quantity)):
                try:
                    x = parse_size(v, unit)
                except ValueError as e:
                    raise ArchError(f"must be a size: {e}") from None
                if not float(x).is_integer():
                    raise ArchError(f"must be a whole number of {unit} (got {v!r} = {x:g} {unit})")
                v = int(x)
            elif isinstance(v, float) and v.is_integer():
                v = int(v)
            if not isinstance(v, int):
                raise ArchError(f"must be an integer (got {v!r})")
            if v < lo_i:
                raise ArchError(f"must be >= {lo_i:g} (got {v})")
            if v > hi_i:
                raise ArchError(f"must be <= {hi_i:g} (got {v})")
            return v
        return c_int

    if hint is float:
        lo_f = 0.0 if lo is None else lo

        def c_float(v: Any) -> float:
            if isinstance(v, bool):
                raise ArchError(f"must be a number (got {v!r})")
            if isinstance(v, (str, Quantity)):
                try:
                    v = parse_freq(v, unit) if unit in ("GHz", "MHz") else parse_size(v, unit or "B")
                except ValueError as e:
                    raise ArchError(f"must be {'a frequency' if unit in ('GHz', 'MHz') else 'a number'}: {e}") from None
            if not isinstance(v, (int, float)):
                raise ArchError(f"must be a number (got {v!r})")
            v = float(v)
            if math.isnan(v) or math.isinf(v):
                raise ArchError(f"must be finite (got {v})")
            if v < lo_f:
                raise ArchError(f"must be >= {lo_f:g} (got {v:g})")
            if hi is not None and v > hi:
                raise ArchError(f"must be <= {hi:g} (got {v:g})")
            return v
        return c_float

    if hint is str:
        def c_str(v: Any) -> str:
            if not isinstance(v, str):
                raise ArchError(f"must be a string (got {v!r})")
            if choices and v not in choices:
                raise ArchError(f"must be one of {', '.join(repr(c) for c in choices)} (got {v!r})")
            return v
        return c_str

    if _is_node(hint):
        return lambda v: _coerce_node(hint, v)

    if origin is Union:
        members = [a for a in args if a is not type(None)]
        optional = len(members) < len(args)
        nodes = [m for m in members if _is_node(m)]
        if len(members) == 1:
            inner = _coercer(members[0], meta)

            def c_opt(v: Any) -> Any:
                return None if v is None else inner(v)
            return c_opt
        if len(nodes) == len(members):
            names = " or ".join(n.__name__ for n in nodes)

            def c_union(v: Any) -> Any:
                if v is None and optional:
                    return None
                if isinstance(v, tuple(nodes)):
                    return v
                raise ArchError(f"must be {names} (got {type(v).__name__})")
            return c_union
        # Union[str, type] (custom unit impl): validated by the owner.
        return lambda v: v

    if origin in (tuple, Tuple) and len(args) == 2 and args[1] is Ellipsis:
        item = _coercer(args[0], meta)

        def c_tuple(v: Any) -> Tuple[Any, ...]:
            if isinstance(v, (str, bytes, Mapping)) or not hasattr(v, "__iter__"):
                raise ArchError(f"must be a list or tuple (got {type(v).__name__})")
            out = []
            for i, x in enumerate(v):
                try:
                    out.append(item(x))
                except ArchError as e:
                    raise e.under(str(i)) from None
            return tuple(out)
        return c_tuple

    if hint is FrozenMap:
        def c_map(v: Any) -> FrozenMap:
            if isinstance(v, FrozenMap):
                return v
            if v is None or isinstance(v, (Mapping, tuple, list)):
                return FrozenMap(v)
            raise ArchError(f"must be a table (dict) (got {type(v).__name__})")
        return c_map

    return lambda v: v


def _coerce_node(cls: Type["Node"], v: Any) -> "Node":
    if isinstance(v, cls):
        return v
    if isinstance(v, Mapping):
        try:
            return cls(**v)
        except TypeError as e:
            raise ArchError(f"is not a valid {cls.__name__}: {e}") from None
    raise ArchError(f"must be a {cls.__name__} (got {type(v).__name__})")


class Node:
    """Base of every builder class (a frozen dataclass).

    Construction coerces and checks each field: sizes and frequencies are
    converted to the field's unit, numbers are range-checked, strings
    checked against their choices, and lists become tuples.
    """

    # The root of a path (Arch classes) is not named in error messages.
    _ROOT = False

    def __post_init__(self) -> None:
        for s in specs(type(self)):
            v = getattr(self, s.name)
            try:
                c = s.coerce(v)
            except ArchError as e:
                raise e.under(s.name, "" if self._ROOT else type(self).__name__) from None
            if c is not v:
                object.__setattr__(self, s.name, c)
        self._normalize()

    def _normalize(self) -> None:
        """Owner-level fix-ups after coercion (subclasses override)."""

    # ----------------------------------------------------------- tree mapping
    def _to_tree(self) -> Dict[str, Any]:
        """The config tree of this node (config keys, plain JSON values)."""
        return {s.key: to_plain(getattr(self, s.name)) for s in specs(type(self))}

    @classmethod
    def _from_tree(cls: Type[_N], tree: Mapping[str, Any], path: str = "", **extra: Any) -> _N:
        """Build from a config tree; unknown keys raise :class:`ArchError`."""
        if not isinstance(tree, Mapping):
            raise ArchError(f"must be a table (got {type(tree).__name__})", [path] if path else [])
        by_key = {s.key: s for s in specs(cls)}
        unknown = [k for k in tree if k not in by_key]
        if unknown:
            where = f"{path}." if path else ""
            raise ArchError(
                f"unknown config key{'s' if len(unknown) > 1 else ''} "
                + ", ".join(f"`{where}{k}`" for k in unknown)
                + f" (the builder's {cls.__name__} has no field for "
                + ("them" if len(unknown) > 1 else "it")
                + "; update simpipe)"
            )
        kw: Dict[str, Any] = dict(extra)
        for k, v in tree.items():
            s = by_key[k]
            kw[s.name] = from_plain(s.hint, v, f"{path}.{k}" if path else k)
        return cls(**kw)

    # ------------------------------------------------------------- evolve
    def evolve(self: _N, **changes: Any) -> _N:
        """A copy with some fields changed; ``__`` reaches nested fields
        (``evolve(rob_size=96)``, ``arch.evolve(core__rob_size=96,
        mem__l3=None, mem__l2__size_kb="1MiB")``). Tuple items are reached
        by index (``core__fus__0__count=6``)."""
        return _evolve(self, changes)  # type: ignore[return-value]

    def _replace(self: _N, changes: Dict[str, Any]) -> _N:
        return dataclasses.replace(self, **changes)  # type: ignore[type-var]

    # --------------------------------------------------------------- repr
    def __repr__(self) -> str:
        return node_repr(self, None)


def _evolve(obj: Any, changes: Mapping[str, Any]) -> Any:
    direct: Dict[str, Any] = {}
    nested: Dict[str, Dict[str, Any]] = {}
    for k, v in changes.items():
        head, sep, rest = k.partition("__")
        if sep:
            nested.setdefault(head, {})[rest] = v
        else:
            direct[head] = v
    if isinstance(obj, tuple):
        items = list(obj)
        for k, v in direct.items():
            items[_index(k, len(items))] = v
        for k, sub in nested.items():
            i = _index(k, len(items))
            try:
                items[i] = _evolve(items[i], sub)
            except ArchError as e:
                raise e.under(k) from None
        return tuple(items)
    if not isinstance(obj, Node):
        raise ArchError(f"cannot set fields of a {type(obj).__name__}")
    names = {s.name for s in specs(type(obj))}
    for k in list(direct) + list(nested):
        if k not in names:
            close = _closest(k, names)
            hint = f"; did you mean `{close}`?" if close else ""
            raise ArchError(f"has no field `{k}`{hint}", owner=type(obj).__name__)
    for k, sub in nested.items():
        if k in direct:
            raise ArchError(f"`{k}` is both set and changed inside", owner=type(obj).__name__)
        cur = getattr(obj, k)
        if cur is None:
            raise ArchError("is None (disabled); set it to a value first", [k], "" if obj._ROOT else type(obj).__name__)
        try:
            direct[k] = _evolve(cur, sub)
        except ArchError as e:
            raise e.under(k, "" if obj._ROOT else type(obj).__name__) from None
    return obj._replace(direct)


def _index(k: str, n: int) -> int:
    try:
        i = int(k)
    except ValueError:
        raise ArchError(f"expected an index, got `{k}`") from None
    if not -n <= i < n:
        raise ArchError(f"index {i} is out of range (length {n})")
    return i


def _closest(word: str, names: Any) -> Optional[str]:
    best, best_d = None, 3
    for n in sorted(names):
        d = _edit_distance(word, n)
        if d < best_d:
            best, best_d = n, d
    return best


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def to_plain(v: Any) -> Any:
    """A builder value as a plain JSON value."""
    if isinstance(v, Node):
        return v._to_tree()
    if isinstance(v, FrozenMap):
        return v.thaw()
    if isinstance(v, tuple):
        return [to_plain(x) for x in v]
    return v


def from_plain(hint: Any, v: Any, path: str) -> Any:
    """A plain JSON value as a builder value of type ``hint``."""
    if _is_node(hint):
        return hint._from_tree(v, path)
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is Union:
        members = [a for a in args if a is not type(None)]
        if v is None:
            return None
        if len(members) == 1:
            return from_plain(members[0], v, path)
        return v
    if origin in (tuple, Tuple) and isinstance(v, list):
        return tuple(from_plain(args[0], x, f"{path}.{i}") for i, x in enumerate(v))
    return v


def node_repr(obj: Any, base: Any) -> str:
    """``Class(field=value, ...)`` showing only the fields that differ from
    ``base`` (default: the class defaults)."""
    cls = type(obj)
    if base is None:
        base = _defaults(cls)
    parts = []
    for f in dataclasses.fields(obj):
        if f.name.startswith("_") or not f.repr:
            continue
        v = getattr(obj, f.name)
        b = getattr(base, f.name, dataclasses.MISSING) if base is not dataclasses.MISSING else dataclasses.MISSING
        if b is not dataclasses.MISSING and v == b:
            continue
        parts.append(f"{f.name}={value_repr(v)}")
    return f"{cls.__name__}({', '.join(parts)})"


def value_repr(v: Any) -> str:
    if isinstance(v, tuple) and len(v) == 1:
        return f"({value_repr(v[0])},)"
    if isinstance(v, tuple):
        return "(" + ", ".join(value_repr(x) for x in v) + ")"
    if isinstance(v, FrozenMap):
        return "{" + ", ".join(f"{k!r}: {value_repr(x)}" for k, x in v.items_tuple()) + "}"
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return f"{v:.1f}"
    return repr(v)


_DEFAULTS: Dict[type, Any] = {}


def _defaults(cls: type) -> Any:
    d = _DEFAULTS.get(cls, dataclasses.MISSING)
    if d is dataclasses.MISSING:
        try:
            d = cls()
        except Exception:  # noqa: BLE001 - a class without a full default set
            d = dataclasses.MISSING
        _DEFAULTS[cls] = d
    return d


class _PresetAccessor:
    """``Class.preset(name, ...)`` on the class, the ``preset`` field's value
    on an instance (the instance attribute shadows this non-data
    descriptor)."""

    def __init__(self, ctor: str):
        self.ctor = ctor

    def __get__(self, obj: Any, owner: type) -> Any:
        if obj is None:
            return getattr(owner, self.ctor)
        return obj.__dict__["preset"]


def preset_constructor(cls: type, ctor: str = "from_preset") -> None:
    """Make ``cls.preset(...)`` call ``cls.<ctor>(...)`` while instances keep
    their ``preset`` field."""
    setattr(cls, "preset", _PresetAccessor(ctor))
