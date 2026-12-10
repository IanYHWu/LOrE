"""Append-only, fingerprint-aware JSONL persistence and resume support."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .parsing import stable_hash
from .schema import JsonRecord, RecordKey

T = TypeVar("T", bound=JsonRecord)


@dataclass
class StoredEnvelope:
    phase: str
    key: dict[str, Any]
    input_hash: str
    config_hash: str
    prompt_hash: str
    route_hash: str
    record: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class JsonlStore:
    """One phase log.  Old records remain auditable after prompt/config changes."""

    def __init__(self, out_dir: str | Path, phase: str) -> None:
        self.phase = phase
        self.path = Path(out_dir) / phase / "records.jsonl"
        self._lock = threading.Lock()
        self._index: dict[tuple[Any, ...], StoredEnvelope] | None = None

    @staticmethod
    def _index_key(
        key: RecordKey,
        input_hash: str,
        config_hash: str,
        prompt_hash: str,
        route_hash: str,
    ) -> tuple[Any, ...]:
        return (
            *key.as_tuple(),
            input_hash,
            config_hash,
            prompt_hash,
            route_hash,
        )

    def _ensure_index(self) -> dict[tuple[Any, ...], StoredEnvelope]:
        if self._index is not None:
            return self._index
        index: dict[tuple[Any, ...], StoredEnvelope] = {}
        for envelope in self.envelopes():
            key = RecordKey.from_dict(envelope.key)
            index[
                self._index_key(
                    key,
                    envelope.input_hash,
                    envelope.config_hash,
                    envelope.prompt_hash,
                    envelope.route_hash,
                )
            ] = envelope
        self._index = index
        return index

    def append(
        self,
        record: JsonRecord,
        *,
        key: RecordKey,
        input_hash: str,
        config_hash: str,
        prompt_hash: str,
        route_hash: str,
    ) -> StoredEnvelope:
        envelope = StoredEnvelope(
            phase=self.phase,
            key=key.to_dict(),
            input_hash=input_hash,
            config_hash=config_hash,
            prompt_hash=prompt_hash,
            route_hash=route_hash,
            record=record.to_dict(),
        )
        line = json.dumps(envelope.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
            try:
                os.write(fd, line.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            self._ensure_index()[
                self._index_key(key, input_hash, config_hash, prompt_hash, route_hash)
            ] = envelope
        return envelope

    def envelopes(self) -> Iterator[StoredEnvelope]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                yield StoredEnvelope(**json.loads(line))

    def find(
        self,
        *,
        key: RecordKey,
        input_hash: str,
        config_hash: str,
        prompt_hash: str,
        route_hash: str,
        record_type: type[T],
    ) -> T | None:
        found = self._ensure_index().get(
            self._index_key(key, input_hash, config_hash, prompt_hash, route_hash)
        )
        return record_type.from_dict(found.record) if found else None

    def content_hash(self) -> str:
        if not self.path.exists():
            return stable_hash([])
        return stable_hash(self.path.read_text(encoding="utf-8"))
