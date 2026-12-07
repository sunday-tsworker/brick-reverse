"""Small Rebrickable API v3 client: 1 req/s, 429 handling, on-disk JSON cache. Never logs the API key."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

BASE_URL = "https://rebrickable.com/api/v3"
CACHE_DIR = Path(os.path.expanduser("~/.cache/brick-reverse-ai/rebrickable"))
MIN_INTERVAL_S = 1.05
MAX_CONSECUTIVE_429 = 3
MAX_RETRY_AFTER_S = 120.0
TIMEOUT_S = 30.0


class RebrickableError(RuntimeError):
    pass


class RebrickableAuthError(RebrickableError):
    def __init__(self, status: int):
        super().__init__(f"Rebrickable authentication failed (HTTP {status})")
        self.status = status


class RebrickableRateLimited(RebrickableError):
    pass


def load_api_key() -> Optional[str]:
    """REBRICKABLE_API_KEY from the environment, falling back to the project .env (parsed in-process)."""
    key = os.environ.get("REBRICKABLE_API_KEY", "").strip()
    if key:
        return key
    env_path = Path(__file__).resolve().parent.parent / ".env"
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("REBRICKABLE_API_KEY="):
                val = line.split("=", 1)[1].strip().strip("'\"")
                if val:
                    return val
    except OSError:
        pass
    return None


class RebrickableClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        min_interval: float = MIN_INTERVAL_S,
    ) -> None:
        self._key = api_key if api_key is not None else load_api_key()
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
        self._session = session
        self._sleep = sleep
        self._clock = clock
        self._min_interval = min_interval
        self._last_request = -1e9
        self.requests_made = 0
        self.cache_hits = 0

    @property
    def has_key(self) -> bool:
        return bool(self._key)

    def _cache_path(self, url: str, params: Dict[str, Any]) -> Path:
        raw = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        return self.cache_dir / "http" / (hashlib.sha1(raw.encode()).hexdigest() + ".json")

    def _http(self) -> Any:
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """GET an endpoint path (or full next-page URL); each distinct URL hits the network once."""
        params = dict(params or {})
        url = path if path.startswith("http") else f"{BASE_URL}/{path.lstrip('/')}"
        cpath = self._cache_path(url, params)
        if cpath.is_file():
            try:
                data = json.loads(cpath.read_text(encoding="utf-8"))
                self.cache_hits += 1
                return data
            except (OSError, ValueError):
                pass
        if not self._key:
            raise RebrickableError("REBRICKABLE_API_KEY is not set")
        headers = {"Authorization": f"key {self._key}", "Accept": "application/json"}
        consecutive_429 = 0
        attempt = 0
        while True:
            wait = self._min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()
            self.requests_made += 1
            try:
                resp = self._http().get(url, params=params, headers=headers, timeout=TIMEOUT_S)
            except Exception as exc:  # network error: exponential backoff (message omitted: may echo headers)
                attempt += 1
                if attempt > 3:
                    raise RebrickableError(f"Rebrickable request failed: {type(exc).__name__}") from None
                self._sleep(2.0**attempt)
                continue
            status = resp.status_code
            if status in (401, 403):
                raise RebrickableAuthError(status)
            if status == 429:
                consecutive_429 += 1
                if consecutive_429 >= MAX_CONSECUTIVE_429:
                    raise RebrickableRateLimited("Rebrickable returned HTTP 429 repeatedly; stopping")
                try:
                    delay = float(resp.headers.get("Retry-After", ""))
                except (TypeError, ValueError):
                    delay = 2.0**consecutive_429 * 5
                self._sleep(min(max(delay, 1.0), MAX_RETRY_AFTER_S))
                continue
            if status >= 500:
                attempt += 1
                if attempt > 3:
                    raise RebrickableError(f"Rebrickable server error (HTTP {status})")
                self._sleep(2.0**attempt)
                continue
            if status != 200:
                raise RebrickableError(f"Rebrickable request failed (HTTP {status})")
            data = resp.json()
            try:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = cpath.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(cpath)
            except OSError as exc:
                logger.debug("Rebrickable cache write failed: %s", exc)
            return data

    def get_all(self, path: str, params: Optional[Dict[str, Any]] = None, max_pages: int = 20) -> List[Dict[str, Any]]:
        """Follow 'next' links and return concatenated results."""
        params = dict(params or {})
        params.setdefault("page_size", 1000)
        out: List[Dict[str, Any]] = []
        data = self.get(path, params)
        for _ in range(max_pages):
            out.extend(data.get("results", []))
            nxt = data.get("next")
            if not nxt:
                break
            data = self.get(nxt)
        return out

    def get_parts(self, part_nums: List[str]) -> List[Dict[str, Any]]:
        """Batched part details (incl. external_ids)."""
        return self.get_all(
            "lego/parts/", {"part_nums": ",".join(part_nums), "inc_part_details": 1, "page_size": 1000}
        )
