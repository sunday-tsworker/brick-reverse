"""Tiny filesystem helpers (stdlib only, safe to import from any module)."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Union

PathLike = Union[str, "os.PathLike[str]"]


def replace_with_retry(src: PathLike, dst: PathLike, attempts: int = 5, delay: float = 0.1) -> None:
    """os.replace(src, dst), retrying on PermissionError/OSError (Windows file locks).

    Sleeps delay, 2*delay, ... between attempts; re-raises the last error when all attempts fail.
    On success at the first attempt it behaves exactly like os.replace.
    """
    attempts = max(1, int(attempts))
    for attempt in range(1, attempts + 1):
        try:
            os.replace(src, dst)
            return
        except OSError:
            if attempt >= attempts:
                raise
            time.sleep(delay * attempt)
