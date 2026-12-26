"""Simulations on a thread pool that Ctrl-C stops.

Ctrl-C (and a Jupyter kernel interrupt) raises ``KeyboardInterrupt`` in the
main thread only: a run on a pool thread never sees it, and leaving a
``with ThreadPoolExecutor(...)`` block waits for every queued run. Here the
interrupt stops the runs in progress, drops the queued ones and is raised
again once the threads are idle.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TYPE_CHECKING, Any, Callable, Iterable, List, Set, TypeVar

if TYPE_CHECKING:  # pragma: no cover
    from .sim import Simulator
    from .stats import Stats

T = TypeVar("T")
R = TypeVar("R")


class Runs:
    """The simulations running on pool threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: Set[Any] = set()
        self._stopped = False

    def run(self, sim: "Simulator") -> "Stats":
        """``sim.run()``, stopped by :meth:`stop` (with ``KeyboardInterrupt``)."""
        with self._lock:
            if self._stopped:
                raise KeyboardInterrupt
            self._live.add(sim)
        try:
            return sim.run()
        finally:
            with self._lock:
                self._live.discard(sim)

    def stop(self) -> None:
        """Interrupt the runs in progress; later :meth:`run` calls raise."""
        with self._lock:
            self._stopped = True
            live = list(self._live)
        for sim in live:
            sim.interrupt()


#: Seconds between the calling thread's checks for Ctrl-C while it waits
#: for a run, on Windows; elsewhere the wait itself is interrupted.
_POLL = 0.1 if os.name == "nt" else None


def _results(futures: List["Future[R]"]) -> List[R]:
    """The futures' results, in order; the pending ones are cancelled if
    one fails or the wait is interrupted. On Windows, older Python versions
    do not interrupt a wait on a lock for Ctrl-C, so the wait is cut into
    short ones: between them the interpreter raises ``KeyboardInterrupt``."""
    out: List[R] = []
    try:
        for f in futures:
            while True:
                try:
                    out.append(f.result(_POLL))
                    break
                except FutureTimeout:
                    continue
    finally:
        for f in futures:
            f.cancel()
    return out


def pool_map(fn: Callable[[T], R], items: Iterable[T], jobs: int, runs: Runs) -> List[R]:
    """``list(map(fn, items))`` on ``jobs`` threads, in order. An interrupt
    in the calling thread stops every run of ``runs`` and drops the queued
    items before it propagates."""
    ex = ThreadPoolExecutor(max_workers=jobs)
    try:
        return _results([ex.submit(fn, x) for x in items])
    except BaseException as e:
        if not isinstance(e, Exception):  # KeyboardInterrupt, SystemExit
            runs.stop()
            ex.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        ex.shutdown(wait=True)
