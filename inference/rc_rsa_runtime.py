"""Shared async-vLLM and endpoint runtime for RC and RSA inference."""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from inference.engine import AsyncVLLM, VLLMEngineConfig, default_sampling
from inference.chat_endpoint import ChatEndpointEngine


@dataclass(frozen=True)
class RoleConfig:
    temperature: float
    top_p: float
    max_tokens: int
    thinking: bool | None


class SharedModelGenerator:
    """Route every role through one continuously-batched AsyncVLLM engine."""

    def __init__(
        self,
        engine: AsyncVLLM,
        roles: Mapping[str, RoleConfig],
        *,
        max_concurrency: int | None,
        retries: int,
    ) -> None:
        if retries < 0:
            raise ValueError("retries must be non-negative")
        self.engine = engine
        self.roles = dict(roles)
        self.retries = retries
        self._semaphore = (
            asyncio.Semaphore(max_concurrency) if max_concurrency else None
        )

    async def generate(self, user_prompt: str, *, role: str, seed: int) -> str:
        try:
            role_config = self.roles[role]
        except KeyError as exc:
            raise ValueError(f"no sampling configuration for role {role!r}") from exc
        prompt = self.engine.format_chat(
            [{"role": "user", "content": user_prompt}],
            enable_thinking=role_config.thinking,
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            sampling = default_sampling(
                temperature=role_config.temperature,
                top_p=role_config.top_p,
                max_tokens=role_config.max_tokens,
                seed=(seed + attempt) & 0xFFFFFFFF,
            )
            try:
                if self._semaphore is None:
                    return await self.engine.generate(prompt, sampling)
                async with self._semaphore:
                    return await self.engine.generate(prompt, sampling)
            except Exception as exc:  # retries are an inference-runtime policy
                last_error = exc
        assert last_error is not None
        raise last_error

    async def count_tokens(self, text: str, *, role: str = "actor") -> int:
        return self.engine.count_tokens(text)


class EndpointModelGenerator:
    """Route model roles through one OpenAI-compatible model server.

    Actor and summarizer clients share the same served checkpoint but carry
    independent reasoning-effort and thinking-template settings. This matters
    for base-model RC: the actor uses high effort, while the summarizer uses
    low effort (or explicit no-thinking for Qwen).
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        roles: Mapping[str, RoleConfig],
        *,
        reasoning_efforts: Mapping[str, str],
        thinking_kwarg: str,
        max_concurrency: int | None,
        retries: int,
    ) -> None:
        if retries < 0:
            raise ValueError("retries must be non-negative")
        self.roles = dict(roles)
        self.engines = {
            role: ChatEndpointEngine(
                endpoint,
                model,
                reasoning_effort=reasoning_efforts[role],
                thinking=bool(config.thinking),
                explicit_thinking=config.thinking is not None,
                thinking_kwarg=thinking_kwarg,
                max_retries=retries,
            )
            for role, config in self.roles.items()
        }
        self._semaphore = (
            asyncio.Semaphore(max_concurrency) if max_concurrency else None
        )

    async def generate(self, user_prompt: str, *, role: str, seed: int) -> str:
        try:
            config = self.roles[role]
            engine = self.engines[role]
        except KeyError as exc:
            raise ValueError(f"no sampling configuration for role {role!r}") from exc
        prompt = engine.format_chat([{"role": "user", "content": user_prompt}])
        sampling = default_sampling(
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            seed=seed,
        )
        if self._semaphore is None:
            return await engine.generate(prompt, sampling)
        async with self._semaphore:
            return await engine.generate(prompt, sampling)

    async def count_tokens(self, text: str, *, role: str = "actor") -> int:
        try:
            engine = self.engines[role]
        except KeyError as exc:
            raise ValueError(f"no tokenizer configured for role {role!r}") from exc
        return await engine.count_tokens(text)

    async def shutdown(self) -> None:
        await asyncio.gather(*(engine.shutdown() for engine in self.engines.values()))


class RoleRoutedGenerator:
    """Dispatch each role to its own generator.

    RC training may use a trainable actor and a different frozen summarizer.
    Keeping this adapter at the generator boundary preserves the inference
    pipeline while allowing those two serving topologies to match training.
    """

    def __init__(self, generators: Mapping[str, object]) -> None:
        self.generators = dict(generators)

    async def generate(self, user_prompt: str, *, role: str, seed: int) -> str:
        try:
            generator = self.generators[role]
        except KeyError as exc:
            raise ValueError(f"no generator configured for role {role!r}") from exc
        return await generator.generate(user_prompt, role=role, seed=seed)

    async def count_tokens(self, text: str, *, role: str = "actor") -> int:
        try:
            generator = self.generators[role]
        except KeyError as exc:
            raise ValueError(f"no tokenizer configured for role {role!r}") from exc
        return await generator.count_tokens(text, role=role)

    async def shutdown(self) -> None:
        unique = {id(generator): generator for generator in self.generators.values()}
        await asyncio.gather(*(generator.shutdown() for generator in unique.values()))


def parse_thinking(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    if normalized == "on":
        return True
    if normalized == "off":
        return False
    raise ValueError(f"invalid thinking mode: {value!r}")


def add_engine_args(parser: argparse.ArgumentParser, *, max_model_len: int) -> None:
    parser.add_argument("--model", required=True,
                        help="HF id or local checkpoint used by the model roles.")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dp", type=int, default=1,
                        help="vLLM data-parallel replicas in this one async engine.")
    parser.add_argument("--max-model-len", type=int, default=max_model_len)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--kv-cache-dtype", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-concurrency", type=int, default=256,
                        help="Maximum individual generations submitted at once.")
    parser.add_argument("--max-trajectories", type=int, default=None,
                        help="Optional cap on problem trajectories in flight.")
    parser.add_argument("--max-num-seqs", type=int, default=0,
                        help="Forward to vLLM when positive; 0 uses its default.")
    parser.add_argument("--max-num-batched-tokens", type=int, default=0,
                        help="Forward to vLLM when positive; 0 uses its default.")
    parser.add_argument("--no-prefix-caching", dest="prefix_caching",
                        action="store_false", default=True)
    parser.add_argument("--enforce-eager", action="store_true", default=False)
    parser.add_argument("--language-model-only", action="store_true", default=False)
    parser.add_argument("--mamba-cache-mode", default=None)
    parser.add_argument("--mamba-block-size", type=int, default=-1)
    parser.add_argument("--speculative-config", type=json.loads, default=None,
                        help="JSON object forwarded to vLLM speculative_config.")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--endpoint", default=None,
                        help="Use one already-running OpenAI-compatible server.")
    parser.add_argument("--endpoint-model", default=None,
                        help="Served model name; defaults to --model.")
    parser.add_argument(
        "--endpoint-thinking-kwarg",
        choices=("thinking", "enable_thinking"),
        default="thinking",
        help="Model-specific chat-template key for explicit thinking on/off.",
    )


def build_engine(args: argparse.Namespace) -> AsyncVLLM:
    extra = {"data_parallel_size": args.dp}
    if args.language_model_only:
        extra["language_model_only"] = True
    if args.max_num_seqs > 0:
        extra["max_num_seqs"] = args.max_num_seqs
    if args.max_num_batched_tokens > 0:
        extra["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.speculative_config is not None:
        if not isinstance(args.speculative_config, dict):
            raise ValueError("--speculative-config must be a JSON object")
        extra["speculative_config"] = args.speculative_config
    return AsyncVLLM(
        VLLMEngineConfig(
            model=args.model,
            tokenizer=args.tokenizer,
            tensor_parallel_size=args.tp,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            kv_cache_dtype=args.kv_cache_dtype,
            seed=args.seed,
            enable_prefix_caching=args.prefix_caching,
            enforce_eager=args.enforce_eager,
            mamba_cache_mode=(
                None
                if args.mamba_cache_mode in (None, "", "none")
                else args.mamba_cache_mode
            ),
            mamba_block_size=(
                None if args.mamba_block_size < 0 else args.mamba_block_size
            ),
            extra_engine_kwargs=extra,
        )
    )


def read_problems(path: str, *, limit: int = 0) -> list[dict]:
    records = []
    with open(path) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("problem"), str) or not record["problem"].strip():
                raise ValueError(
                    f"{path}:{line_number} is missing a non-empty 'problem' string"
                )
            records.append(record)
            if limit > 0 and len(records) >= limit:
                break
    return records


def existing_keys(path: Path) -> set[tuple[object, int]]:
    """Read completed keys and repair only a malformed final JSONL fragment."""
    if not path.exists():
        return set()
    keys: set[tuple[object, int]] = set()
    size = path.stat().st_size
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except Exception as exc:
                if handle.tell() != size:
                    raise RuntimeError(
                        f"invalid JSON before EOF in {path} at byte {offset}"
                    ) from exc
                with path.open("r+b") as repair:
                    repair.truncate(offset)
                print(f"[resume] repaired incomplete tail in {path}", flush=True)
                break
            keys.add((record.get("problem_id"), int(record.get("sample_idx", 0))))
    return keys


__all__ = [
    "EndpointModelGenerator",
    "RoleRoutedGenerator",
    "RoleConfig",
    "SharedModelGenerator",
    "add_engine_args",
    "build_engine",
    "existing_keys",
    "parse_thinking",
    "read_problems",
]
