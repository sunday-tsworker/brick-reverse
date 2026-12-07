"""Thin, fail-soft client for the public Brickognize API (https://api.brickognize.com).

Only image crops are sent. No API key. Usage is kept modest: on-disk cache keyed by the sha256 of
the image bytes, a global requests-per-second limiter, small timeouts and few retries.
Image content is never logged.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.brickognize.com"
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_RETRIES = 2
DEFAULT_MAX_RPS = 3.0
MAX_WORKERS = 4
CACHE_DIR = Path(os.path.expanduser("~/.cache/brick-reverse-ai/brickognize"))

ImageInput = Union[bytes, str, Path]


class BrickognizeError(RuntimeError):
    """Raised for a failed request (after retries). Message never contains image data."""


class _RateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self, rps: float) -> None:
        interval = 1.0 / max(rps, 0.1)
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + interval
        delay = slot - now
        if delay > 0:
            time.sleep(delay)


_LIMITER = _RateLimiter()


def _max_rps() -> float:
    try:
        return max(0.1, float(os.environ.get("BRICKOGNIZE_MAX_RPS", DEFAULT_MAX_RPS)))
    except ValueError:
        return DEFAULT_MAX_RPS


def _base_url() -> str:
    return os.environ.get("BRICKOGNIZE_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/") or DEFAULT_BASE_URL


def _to_bytes(item: ImageInput) -> bytes:
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    return Path(item).read_bytes()


def _cache_key(data: bytes, endpoint: str, top_k: int, predict_color: bool) -> str:
    h = hashlib.sha256(data).hexdigest()
    return f"{endpoint.strip('/').replace('/', '-')}_{top_k}_{int(predict_color)}_{h}"


def _cache_read(key: str) -> Optional[Dict[str, Any]]:
    try:
        p = CACHE_DIR / f"{key}.json"
        if p.is_file():
            obj = json.loads(p.read_text(encoding='utf-8'))
            return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        pass
    return None


def _cache_write(key: str, obj: Dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(json.dumps(obj), encoding='utf-8')
    except OSError:
        pass


def _post(endpoint: str, data: bytes, params: Dict[str, Any], timeout: float, retries: int) -> Dict[str, Any]:
    import requests

    url = f"{_base_url()}/{endpoint.strip('/')}/"
    last = "unknown error"
    for attempt in range(retries + 1):
        _LIMITER.wait(_max_rps())
        try:
            resp = requests.post(
                url,
                params=params,
                files=[("query_image", ("crop.png", data, "image/png"))],
                timeout=timeout,
            )
            if resp.status_code == 200:
                body = resp.json()
                return body if isinstance(body, dict) else {}
            last = f"HTTP {resp.status_code}"
            if resp.status_code < 500 and resp.status_code != 429:
                break  # client error: retrying will not help
        except Exception as exc:  # network, timeout, bad JSON
            last = type(exc).__name__
        if attempt < retries:
            time.sleep(0.6 * (2**attempt))
    raise BrickognizeError(f"Brickognize request failed: {last}")


def predict_one(
    image: ImageInput,
    top_k: int = 5,
    predict_color: bool = True,
    endpoint: str = "predict/parts",
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """One image -> raw response dict (extra fields kept). Raises BrickognizeError on failure."""
    data = _to_bytes(image)
    key = _cache_key(data, endpoint, top_k, predict_color)
    if use_cache:
        hit = _cache_read(key)
        if hit is not None:
            return hit
    params: Dict[str, Any] = {"top_k_items": int(top_k), "predict_color": "true" if predict_color else "false"}
    out = _post(endpoint, data, params, timeout, retries)
    if use_cache:
        _cache_write(key, out)
    return out


def predict_parts(
    images: Union[ImageInput, Sequence[ImageInput]],
    top_k: int = 5,
    predict_color: bool = True,
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    deadline: Optional[float] = None,
) -> List[Optional[Dict[str, Any]]]:
    """Predict parts for one or several images. Returns one response (or None on failure) per input.

    ``deadline`` is a time.monotonic() value; requests not started before it are skipped (None).
    Never raises for network/HTTP problems.
    """
    items: List[ImageInput]
    if isinstance(images, (bytes, bytearray, str, Path)):
        items = [images]  # type: ignore[list-item]
    else:
        items = list(images)

    def _run(img: ImageInput) -> Optional[Dict[str, Any]]:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        try:
            return predict_one(img, top_k=top_k, predict_color=predict_color, timeout=timeout, retries=retries)
        except Exception as exc:
            logger.warning("Brickognize call failed: %s", exc)
            return None

    if len(items) <= 1:
        return [_run(i) for i in items]
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(items))) as ex:
        return list(ex.map(_run, items))


def predict_sets_debug(image: ImageInput, top_k: int = 3) -> Optional[Dict[str, Any]]:
    """Whole-image /predict/sets/ call for debug logging only. Fail-soft."""
    try:
        return predict_one(image, top_k=top_k, predict_color=False, endpoint="predict/sets")
    except Exception as exc:
        logger.warning("Brickognize sets call failed: %s", exc)
        return None
