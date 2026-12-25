"""Text files the same way on every system.

Python's text files default to the locale's encoding, which on Windows is
often a legacy code page (cp1252) rather than UTF-8, and they write ``\\r\\n``
line endings there. simpipe's files (configurations, statistics, Kanata logs,
basic-block vectors) are UTF-8 with ``\\n`` everywhere, like those of the
``simpipe`` command, so they read back the same on any host.
"""

from pathlib import Path
from typing import Union

PathLike = Union[str, Path]


def read_text(path: PathLike) -> str:
    """The contents of a UTF-8 text file (any line endings read as ``\\n``)."""
    with open(path, encoding="utf-8") as f:
        return f.read()


def write_text(path: PathLike, text: str) -> None:
    """Write ``text`` as UTF-8 with ``\\n`` line endings on every system."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
