"""The opt-in switch and the provider object handed to ``simpipe._core``.

Python components are off by default. They are turned on per process with
:func:`enable` (or ``with enabled():``), or per simulation with
``python_components=True``. An architecture file can never turn them on by
itself.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import sys
import threading
from contextlib import contextmanager
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from ._component import Accelerator, Component, GpuUnit
from ._warnings import ComponentError

log = logging.getLogger("simpipe.hw")

_lock = threading.Lock()
_enabled = 0  # > 0: on (enable() sets a permanent count, enabled() nests)
_permanent = False
_torch_done = False
#: The only Python units that may be imported, as ``(name, impl, real
#: path)`` (None: any; see :func:`restrict`).
_approved: Optional[FrozenSet[Tuple[str, str, str]]] = None


def enable() -> None:
    """Allow Python hardware components in this process (simulations whose
    configuration names ``python:`` units then run them)."""
    global _permanent
    with _lock:
        _permanent = True


def disable() -> None:
    """Disallow Python hardware components again (the default)."""
    global _permanent, _enabled
    with _lock:
        _permanent = False
        _enabled = 0


@contextmanager
def enabled() -> Iterator[None]:
    """Allow Python hardware components inside a ``with`` block."""
    global _enabled
    with _lock:
        _enabled += 1
    try:
        yield
    finally:
        with _lock:
            _enabled = max(0, _enabled - 1)


def is_enabled() -> bool:
    """Whether Python hardware components are allowed in this process."""
    return _permanent or _enabled > 0


def available() -> bool:
    """Whether Python components can run here (NumPy is installed)."""
    try:
        return importlib.util.find_spec("numpy") is not None
    except (ImportError, ValueError):  # a finder that refuses it, or a broken entry in sys.modules
        return False


def python_units(tree: Mapping[str, Any], gpu: bool = False) -> List[Tuple[str, str]]:
    """``(name, impl)`` of the ``python:`` units of a configuration tree:
    a GPU tree's ``custom_units``, or a CPU tree's ``custom.units`` and the
    units of its heterogeneous GPU (``gpu.set``), as the engine's own scan
    finds them (the one the command line, the app and ``arch install``
    use)."""
    from .. import _core

    return [(n, i) for n, i, _ in _core.python_units(json.dumps(tree), gpu)]


def restrict(units: Optional[Iterable[Sequence[str]]]) -> None:
    """Import only the Python units ``(name, impl, path)`` listed from now
    on (``None``: no restriction). ``python -m simpipe delegate`` sets the
    units its client found and checked, so that a configuration can never
    make it import code the client did not approve."""
    global _approved
    with _lock:
        _approved = None if units is None else frozenset(_unit_key(*u) for u in units)


def _unit_key(name: Any, impl: Any, path: Any) -> Tuple[str, str, str]:
    p = str(path or "")
    return (str(name), str(impl), os.path.realpath(p) if p else "")


def setup(
    tree: Mapping[str, Any], python_components: Optional[bool], components: Optional[Mapping[str, Any]], gpu: bool = False
) -> Optional["Provider"]:
    """The provider for a simulation of configuration ``tree`` (None when
    it has no Python units), after the opt-in check."""
    names = python_units(tree, gpu)
    if not names:
        return None
    gate(names, python_components)
    return Provider(components)


def reraise(provider: Optional["Provider"], e: BaseException) -> None:
    """Raise the error of an engine call that failed in a component: a
    :class:`ComponentError` chained from the component's own exception (an
    interrupt is raised as is). Returns for other errors."""
    if provider is None:
        return
    orig, provider.last_error = provider.last_error, None
    if isinstance(orig, (KeyboardInterrupt, SystemExit)):
        raise orig
    if orig is not None or str(e).startswith("custom unit `"):
        raise ComponentError(str(e)) from (orig if orig is not None else e)


def gate(names: List[Tuple[str, str]], python_components: Optional[bool]) -> None:
    """Raise :class:`ComponentError` unless Python components are allowed
    for a configuration that needs ``names``."""
    if not names:
        return
    if python_components or (python_components is None and is_enabled()):
        return
    listed = ", ".join(f"`{n}` ({i})" for n, i in names)
    raise ComponentError(
        f"this architecture uses Python component(s) {listed}, which are off: pass "
        "python_components=True, call simpipe.hw.enable() or use `with simpipe.hw.enabled():`. "
        "Python components run user code and slow the simulation down."
    )


def _torch_setup() -> None:
    """Single-threaded, deterministic PyTorch once a component imported it
    (never imported here)."""
    global _torch_done
    if _torch_done or "torch" not in sys.modules:
        return
    _torch_done = True
    torch = sys.modules["torch"]
    try:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.use_deterministic_algorithms(True, warn_only=True)
        log.info("simpipe.hw: PyTorch set to one thread and deterministic algorithms")
    except Exception as e:  # pragma: no cover - depends on the torch build
        log.info("simpipe.hw: could not configure PyTorch: %s", e)


class Provider:
    """Builds the component instances of one simulation or device.

    ``components`` maps unit names to component classes given in memory
    (a notebook): they override the ``impl`` string of those units.
    """

    def __init__(self, components: Optional[Mapping[str, Any]] = None) -> None:
        self.components: Dict[str, Any] = dict(components or {})
        #: The original exception of the last failed component call.
        self.last_error: Optional[BaseException] = None
        self.runtimes: List[Any] = []
        self._gpu: Dict[str, Any] = {}

    def resolve(self, unit: Mapping[str, Any], kind: str) -> Any:
        """The component class (or instance) of a unit."""
        name = str(unit.get("name", ""))
        impl = str(unit.get("impl", ""))
        base = Accelerator if kind == "cpu" else GpuUnit
        want = "hw.Accelerator" if kind == "cpu" else "hw.GpuUnit"
        if name in self.components:
            obj = self.components[name]
        else:
            if not impl.startswith("python:") or impl.count(":") != 2:
                raise ComponentError(f"custom unit `{name}`: impl {impl!r} is not of the form python:<module>:<Class>")
            _, mod, qual = impl.split(":")
            path = str(unit.get("path") or "")
            approved = _approved
            if approved is not None and _unit_key(name, impl, path) not in approved:
                where = f" from {path}" if path else ""
                raise ComponentError(
                    f"custom unit `{name}`: {impl}{where} is not one of the Python units the client checked "
                    "before the run; it is not imported"
                )
            if path:
                path = os.path.abspath(path)
                if not os.path.isdir(path):
                    raise ComponentError(f"custom unit `{name}`: path {path!r} is not a directory")
                if path not in sys.path:
                    sys.path.insert(0, path)
            try:
                m = importlib.import_module(mod)
            except ModuleNotFoundError as e:
                where = f" (path {path})" if path else ""
                raise ComponentError(f"custom unit `{name}`: cannot import module {mod!r}{where}: {e}") from e
            except Exception as e:
                raise ComponentError(f"custom unit `{name}`: importing {mod!r} failed: {type(e).__name__}: {e}") from e
            obj = m
            for part in qual.split("."):
                try:
                    obj = getattr(obj, part)
                except AttributeError:
                    raise ComponentError(f"custom unit `{name}`: module {mod!r} has no {qual!r}") from None
            _torch_setup()
        cls = obj if isinstance(obj, type) else type(obj)
        if not (isinstance(cls, type) and issubclass(cls, Component)):
            raise ComponentError(f"custom unit `{name}`: {impl or obj!r} is not a component (subclass {want})")
        if not issubclass(cls, base):
            raise ComponentError(f"custom unit `{name}`: {cls.__name__} is not a {want} (a {kind.upper()} unit)")
        return obj

    def _instantiate(self, obj: Any, unit: Mapping[str, Any]) -> Component:
        if not isinstance(obj, type):
            return obj  # an instance given in memory (shared)
        for pkg in getattr(obj, "requires", ()):
            if importlib.util.find_spec(pkg) is None:
                from ._runtime import install_hint

                if pkg == "numpy":
                    raise ComponentError(install_hint("Python components need NumPy"))
                extra = "torch" if pkg == "torch" else pkg
                raise ComponentError(
                    f"component {obj.__name__} needs the package {pkg!r}: pip install {extra!r} "
                    "(PyTorch: the CPU wheel is enough)"
                )
        params = dict(unit.get("params") or {})
        try:
            return obj(**params)
        except TypeError as e:
            raise ComponentError(f"custom unit `{unit.get('name')}`: {obj.__name__}(**{params!r}) failed: {e}") from e

    def bind(self, kind: str, unit_json: str, index: int, sg_size: int = 0) -> Any:
        """The runtime of a unit for core ``index`` (CPU) or CU ``index``
        (GPU: one runtime per device, shared by its CUs)."""
        from ._runtime import Runtime, numpy

        numpy()
        unit = json.loads(unit_json)
        name = str(unit.get("name", ""))
        if kind == "gpu" and name in self._gpu:
            return self._gpu[name]
        try:
            obj = self.resolve(unit, kind)
            rt = Runtime(self, self._instantiate(obj, unit), unit, kind, index, sg_size)
        except ComponentError as e:
            self.last_error = e
            raise
        except Exception as e:
            self.last_error = e
            raise ComponentError(f"custom unit `{name}`: binding failed: {type(e).__name__}: {e}") from e
        self.runtimes.append(rt)
        if kind == "gpu":
            self._gpu[name] = rt
        return rt

    def __repr__(self) -> str:
        return f"<simpipe.hw provider: {len(self.runtimes)} bound component(s)>"
