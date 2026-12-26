"""Engine defaults, read once from ``simpipe._core``.

The builder's defaults are the values of the ``ooo-medium`` (CPU) and
``edu-small`` (GPU) presets, so they never drift from the engine.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from typing import Any, Dict, List, Tuple

from .. import _core

CPU_DEFAULT = "ooo-medium"
GPU_DEFAULT = "edu-small"


@lru_cache(maxsize=None)
def _cpu(name: str) -> str:
    return _core.preset_config(name)


@lru_cache(maxsize=None)
def _gpu(name: str) -> str:
    return _core.gpu_preset_config(name)


def cpu_tree(name: str = CPU_DEFAULT) -> Dict[str, Any]:
    """The complete config tree of CPU preset ``name`` (a fresh copy)."""
    return json.loads(_cpu(name))


def gpu_tree(name: str = GPU_DEFAULT) -> Dict[str, Any]:
    """The complete config tree of GPU preset ``name`` (a fresh copy)."""
    return json.loads(_gpu(name))


@lru_cache(maxsize=None)
def cpu_presets() -> Tuple[str, ...]:
    return tuple(n for n, _ in _core.presets())


@lru_cache(maxsize=None)
def gpu_presets() -> Tuple[str, ...]:
    return tuple(_core.gpu_presets())


@lru_cache(maxsize=None)
def dram_presets() -> Tuple[str, ...]:
    return tuple(n for n, _ in _core.dram_presets())


def apply_dram_preset(dram: Dict[str, Any], name: str, core_ghz: float) -> Dict[str, Any]:
    """``dram`` with DRAM technology ``name`` loaded at core clock ``core_ghz``."""
    return json.loads(_core.apply_dram_preset(json.dumps(dram), name, float(core_ghz)))


CPU: Dict[str, Any] = cpu_tree()
GPU: Dict[str, Any] = gpu_tree()


def at(tree: Dict[str, Any], path: str) -> Any:
    """A deep copy of the value at dotted ``path`` of ``tree``."""
    node: Any = tree
    for p in path.split("."):
        node = node[p]
    return copy.deepcopy(node)


def leaves(tree: Any, prefix: str = "") -> List[Tuple[str, Any]]:
    """Every ``(dotted path, value)`` leaf; lists are leaves."""
    if isinstance(tree, dict) and tree:
        out: List[Tuple[str, Any]] = []
        for k, v in tree.items():
            out.extend(leaves(v, f"{prefix}.{k}" if prefix else k))
        return out
    return [(prefix, tree)]
