"""
Which files under some folders a block of code opens, including those opened by compiled readers (HDF5, polars, GDAL).

Python's own audit hook misses the latter, so this asks the Linux kernel (inotify). It also records files that another
program opens in those folders while the block runs.
"""

import ctypes
import os
import struct

from pathlib import Path
from types import TracebackType
from typing import Self

OPENED = 0x00000020
OVERFLOW = 0x00004000
FOLDER = 0x40000000
HEADER = struct.Struct("iIII")  # watch, mask, cookie, length of the name that follows


class FileLog:
    """Context manager; ``files()`` lists what was opened since it was entered. Folders made meanwhile are not seen."""

    def __init__(self, roots: list[Path], ignore: list[Path] | None = None) -> None:
        self.roots = roots
        self.ignore = ignore or []
        self.folders: dict[int, Path] = {}
        self.seen: set[Path] = set()

    def __enter__(self) -> Self:
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.handle = self.libc.inotify_init1(os.O_NONBLOCK)
        if self.handle < 0:
            raise OSError(ctypes.get_errno(), "inotify is not available")
        for root in self.roots:
            for folder, _, _ in os.walk(root, followlinks=True):
                watch = self.libc.inotify_add_watch(self.handle, os.fsencode(folder), OPENED)
                if watch < 0:
                    raise OSError(ctypes.get_errno(), f"cannot watch {folder}")
                self.folders[watch] = Path(folder)
        return self

    def __exit__(
        self, kind: type[BaseException] | None, value: BaseException | None, trace: TracebackType | None
    ) -> None:
        os.close(self.handle)

    def _drain(self) -> None:
        while True:
            try:
                events = os.read(self.handle, 1 << 16)
            except BlockingIOError:
                return
            offset = 0
            while offset < len(events):
                watch, mask, _, length = HEADER.unpack_from(events, offset)
                offset += HEADER.size
                name = events[offset : offset + length].rstrip(b"\0")
                offset += length
                if mask & OVERFLOW:
                    raise RuntimeError("too many file events: the list of files read would be incomplete")
                if name and not mask & FOLDER:
                    self.seen.add(self.folders[watch] / os.fsdecode(name))

    def files(self) -> list[Path]:
        self._drain()
        return sorted(p for p in self.seen if p.is_file() and not any(p.is_relative_to(i) for i in self.ignore))
