"""Ready-made architectures and user architectures.

The built-in library ships inside the engine; user architectures are the
files in the user architectures directory (``simpipe arch path``) and in
the directories of ``$SIMPIPE_ARCH_PATH``. The command line (``simpipe run
-c NAME``), the desktop app's machine picker and this module find them
alike::

    >>> from simpipe.arch import library
    >>> "mac-soc" in library.names()          # doctest: +SKIP
    True
    >>> soc = library.load("mac-soc")         # doctest: +SKIP
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from .. import _core
from ._fields import ArchError, _closest

if TYPE_CHECKING:  # pragma: no cover
    from .cpu import CpuArch
    from .gpu import GpuArch

__all__ = ["Entry", "names", "describe", "load", "discover", "library_entries", "user_dir", "user_dirs"]


@dataclass(frozen=True)
class Entry:
    """A discovered architecture.

    ``source`` is ``"library"`` (built in) or ``"user"``; ``path`` is the
    file of a user architecture; ``needs_python`` lists the Python units
    (``name (impl)``); ``error`` says why a user file could not be loaded
    (it is listed anyway, never skipped silently); ``shadows`` is True for a
    user entry that hides a library entry of the same name.
    """

    name: str
    kind: str
    source: str
    description: str = ""
    path: Optional[Path] = None
    needs_python: Tuple[str, ...] = ()
    error: Optional[str] = None
    shadows: bool = False
    meta: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False, repr=False)


def _entry_of(e: Dict[str, Any], shadowing: Optional[set] = None) -> Entry:
    meta = e.get("meta") or {}
    source = str(e.get("source", "library")).lower()
    return Entry(
        name=e["name"],
        kind=e.get("kind", "cpu"),
        source=source,
        description=meta.get("description", ""),
        path=Path(e["path"]) if e.get("path") else None,
        needs_python=tuple(e.get("needs_python") or ()),
        error=e.get("error"),
        shadows=bool(shadowing and source == "user" and e["name"] in shadowing),
        meta=meta,
    )


def _entries() -> List[Entry]:
    raw = json.loads(_core.arch_discover())
    library = {e["name"] for e in raw if str(e.get("source", "")).lower() == "library"}
    return [_entry_of(e, library) for e in raw]


def discover() -> List[Entry]:
    """Every architecture: the library's, then the user's (a user entry
    shadows a library entry of the same name)."""
    return _entries()


def names(kind: Optional[str] = None) -> List[str]:
    """The names of the available architectures (``kind``: ``"cpu"``,
    ``"gpu"`` or ``None`` for both), sorted."""
    if kind not in (None, "cpu", "gpu"):
        raise ArchError(f"kind must be 'cpu', 'gpu' or None (got {kind!r})")
    return sorted({e.name for e in _entries() if e.error is None and (kind is None or e.kind == kind)})


def _entry(name: str) -> Entry:
    entries = _entries()
    found = [e for e in entries if e.name == name]
    # A user architecture shadows the library's; a later user file of the
    # same name carries an error and comes after the first.
    found.sort(key=lambda e: (e.source != "user", e.error is not None))
    if not found:
        close = _closest(name, {e.name for e in entries})
        raise ArchError(f"unknown architecture `{name}`" + (f"; did you mean `{close}`?" if close else "")
                        + " (simpipe arch list shows them)")
    return found[0]


def describe(name: str) -> Dict[str, Any]:
    """The metadata of architecture ``name``: ``name``, ``kind``,
    ``source``, ``description``, ``path``, ``needs_python`` and the
    ``[arch]`` table's other keys (``author``, ``version``, ``tags``)."""
    e = _entry(name)
    d: Dict[str, Any] = dict(e.meta)
    d.update(name=e.name, kind=e.kind, source=e.source, description=e.description,
             path=str(e.path) if e.path else None, needs_python=list(e.needs_python))
    if e.error:
        d["error"] = e.error
    return d


def load(name: str) -> Union["CpuArch", "GpuArch"]:
    """Architecture ``name`` as a :class:`CpuArch` or :class:`GpuArch`."""
    from .cpu import CpuArch
    from .gpu import GpuArch

    e = _entry(name)
    if e.error:
        raise ArchError(f"architecture `{name}` ({e.path}) does not load: {e.error}")
    if e.path is not None:
        cls: Any = GpuArch if e.kind == "gpu" else CpuArch
        return cls.load(e.path)  # type: ignore[no-any-return]
    return _from_resolved(json.loads(_core.arch_resolve(name)))


def _from_resolved(r: Dict[str, Any]) -> Union["CpuArch", "GpuArch"]:
    from .cpu import CpuArch
    from .gpu import GpuArch

    tree = dict(r["value"])
    meta = r.get("meta") or {}
    if meta:
        tree["arch"] = meta
    cls: Any = GpuArch if r.get("kind") == "gpu" else CpuArch
    return cls.from_config(tree)  # type: ignore[no-any-return]


def library_entries() -> List[Entry]:
    """The built-in library alone."""
    return [_entry_of(e) for e in json.loads(_core.arch_library())]


def user_dirs() -> List[Path]:
    """The directories searched for user architectures, in order: the user
    architectures directory, then ``$SIMPIPE_ARCH_PATH``."""
    return [Path(p) for p in json.loads(_core.arch_user_dirs())]


def user_dir() -> Path:
    """The user architectures directory (where :meth:`CpuArch.install`
    puts files)."""
    return user_dirs()[0]
