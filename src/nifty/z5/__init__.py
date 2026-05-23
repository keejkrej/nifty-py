from __future__ import annotations

from .. import Configuration

if Configuration.WITH_Z5:
    import zarr

    def openZ5(path: str, mode: str = "a"):
        return zarr.open(path, mode=mode)

else:
    def openZ5(*args, **kwargs):
        raise ImportError("nifty.z5 requires zarr; install with: uv sync --extra z5")

__all__ = ["openZ5"]
