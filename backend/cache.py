from __future__ import annotations

import hashlib
import os
from typing import Iterable, Optional
from urllib.parse import quote

import redis


class RedisCache:
    TTL = 3600
    RESPONSE_PREFIX = "rag:response:"
    FILENAME_PREFIX = "rag:filename:"

    def __init__(self, redis_url: str | None = None) -> None:
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://redis:6379/0")
        self.client = redis.Redis.from_url(self.redis_url, decode_responses=True)

    @staticmethod
    def build_cache_key(query: str, filenames: Iterable[str]) -> str:
        joined_filenames = "||".join(sorted(filenames))
        return hashlib.md5(f"{query}::{joined_filenames}".encode("utf-8")).hexdigest()

    def _response_key(self, key: str) -> str:
        return f"{self.RESPONSE_PREFIX}{key}"

    @staticmethod
    def _filename_token(filename: str) -> str:
        return quote(filename, safe="")

    def _filename_index_key(self, filename: str, key: str) -> str:
        return f"{self.FILENAME_PREFIX}{self._filename_token(filename)}:{key}"

    def get_cached_response(self, key: str) -> Optional[str]:
        return self.client.get(self._response_key(key))

    def set_cached_response(
        self,
        key: str,
        response: str,
        filenames: Optional[list[str]] = None,
    ) -> None:
        pipeline = self.client.pipeline()
        pipeline.setex(self._response_key(key), self.TTL, response)
        for filename in filenames or []:
            pipeline.setex(self._filename_index_key(filename, key), self.TTL, "1")
        pipeline.execute()

    def invalidate_by_filename(self, filename: str) -> int:
        pattern = f"{self.FILENAME_PREFIX}{self._filename_token(filename)}:*"
        response_keys = []
        index_keys = []

        for index_key in self.client.scan_iter(match=pattern):
            index_keys.append(index_key)
            cache_key = index_key.rsplit(":", 1)[-1]
            response_keys.append(self._response_key(cache_key))

        if not index_keys and not response_keys:
            return 0

        return int(self.client.delete(*index_keys, *response_keys))
