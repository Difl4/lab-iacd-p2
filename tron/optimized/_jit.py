"""The only place Numba is imported.

Compiled functions are cached on disk next to their source (`__pycache__`), so a process pays the
compile once per change. Set TRON_NUMBA_CACHE=0 to compile in memory only (a read-only folder).
"""

import os

from numba import njit as _njit
from numba import prange

CACHE = os.environ.get("TRON_NUMBA_CACHE", "1") != "0"


def njit(*args, **kwargs):
    kwargs.setdefault("cache", CACHE)
    return _njit(*args, **kwargs)


__all__ = ["njit", "prange", "CACHE"]
