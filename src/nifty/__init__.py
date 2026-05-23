"""Pure Python implementation of the nifty segmentation library."""

from __future__ import annotations

import time

from . import graph, tools, ufd
from ._configuration import Configuration, LogLevel

__all__ = ["Configuration", "LogLevel", "Timer", "graph", "tools", "ufd"]


class Timer:
    def __init__(self, name: str | None = None, verbose: bool = True):
        self.name = name
        self.verbose = verbose
        self.start = 0.0
        self.end = 0.0
        self.elapsedTime = 0.0

    def __enter__(self) -> Timer:
        if self.verbose and self.name is not None:
            print(self.name, "...")
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        self.end = time.perf_counter()
        self.elapsedTime = self.end - self.start
        if self.verbose:
            if self.name is not None:
                print(self.name, "took", self.elapsedTime, "sec")
            else:
                print("took", self.elapsedTime, "sec")
