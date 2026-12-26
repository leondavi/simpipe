"""Text files the same way on every system.

Python's text files default to the locale's encoding, which on Windows is
often a legacy code page (cp1252) rather than UTF-8, and they write ``\\r\\n``
line endings there. simpipe's files (configurations, statistics, Kanata logs,
basic-block vectors) are UTF-8 with ``\\n`` everywhere, like those of the
``simpipe`` command, so they read back the same on any host.
"""

import errno
import os
import stat
from pathlib import Path
from typing import Union

PathLike = Union[str, Path]

#: Size limit of configurations, architectures, statistics and other text
#: files (as the engine's): 256 MiB.
MAX_TEXT_BYTES = 256 << 20
#: Size limit of the files a program reads (``files=``): 4 GiB.
MAX_INPUT_BYTES = 4 << 30


def read_bytes(path: PathLike, limit: int = MAX_INPUT_BYTES) -> bytes:
    """The contents of a regular file or a pipe, up to ``limit`` bytes.

    A directory, a device (``/dev/zero`` never ends) or a socket raises
    ``OSError`` at once, as does a file larger than ``limit``."""
    st = os.stat(path)
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(errno.EISDIR, "is a directory, not a file", str(path))
    regular = stat.S_ISREG(st.st_mode)
    if not regular and not stat.S_ISFIFO(st.st_mode):
        raise OSError(errno.EINVAL, "not a regular file (a device or socket, which may never end)", str(path))
    if regular and st.st_size > limit:
        raise OSError(errno.EFBIG, f"is {st.st_size} bytes, more than the limit of {limit} bytes", str(path))
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise OSError(errno.EFBIG, f"holds more than the limit of {limit} bytes", str(path))
    return data


def read_text(path: PathLike, limit: int = MAX_TEXT_BYTES) -> str:
    """The contents of a UTF-8 text file (any line endings read as ``\\n``),
    checked as :func:`read_bytes` checks it."""
    text = read_bytes(path, limit).decode("utf-8")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def write_text(path: PathLike, text: str) -> None:
    """Write ``text`` as UTF-8 with ``\\n`` line endings on every system."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
