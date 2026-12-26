"""Writes to a pipe whose reader has gone, recognised on every system.

On POSIX such a write fails with ``EPIPE`` (:class:`BrokenPipeError`). On
Windows the C runtime reports the pipe's ``ERROR_NO_DATA`` ("the pipe is
being closed") as ``EINVAL``, a plain :class:`OSError` with errno 22.
"""

import errno
import os
import stat
from typing import Optional

#: ``ERROR_BROKEN_PIPE`` and ``ERROR_NO_DATA``, as an ``OSError.winerror``.
_WIN_CLOSED_PIPE = (109, 232)
_WINDOWS = os.name == "nt"


def closed_pipe(e: BaseException, fd: Optional[int] = None) -> bool:
    """Whether ``e``, raised by a write to file descriptor ``fd``, means
    the reader of the pipe has gone. The Windows ``EINVAL`` counts only when
    ``fd`` is given and is a pipe: other calls report ``EINVAL`` for other
    reasons."""
    if isinstance(e, BrokenPipeError):
        return True
    if not isinstance(e, OSError):
        return False
    if getattr(e, "winerror", None) in _WIN_CLOSED_PIPE:
        return True
    if not _WINDOWS or e.errno != errno.EINVAL or e.filename is not None or fd is None:
        return False
    try:
        return stat.S_ISFIFO(os.fstat(fd).st_mode)
    except (OSError, ValueError):
        return False
