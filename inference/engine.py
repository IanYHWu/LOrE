"""Thin async wrapper around vLLM's ``AsyncLLMEngine``.

Single engine instance, many concurrent ``generate`` callers. vLLM batches
requests internally via its continuous-batching scheduler — caller-side we
just create a unique ``request_id`` per call and await the final
``RequestOutput``.

Designed for the meta-reasoning orchestrator: each MR / E / MR_final step is
one ``generate`` call. Many trajectories share the engine and yield to it
between awaits, giving vLLM the largest possible in-flight pool to schedule.
"""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Sequence

from transformers import AutoTokenizer
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams


@dataclass
class VLLMEngineConfig:
    model: str
    tokenizer: str | None = None  # default = model
    tensor_parallel_size: int = 1
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.92
    dtype: str = "auto"
    kv_cache_dtype: str | None = None
    block_size: int | None = None
    seed: int = 0
    enable_prefix_caching: bool = True
    trust_remote_code: bool = True
    enable_expert_parallel: bool = False
    enforce_eager: bool = False
    # Qwen3.5 is a hybrid (linear-attention + full-attention) model; default
    # to the cache mode it supports. Override via extra_engine_kwargs if you're
    # running a different architecture.
    mamba_cache_mode: str | None = "align"
    # Mamba/GDN block size — required for hybrid models in vLLM ≥0.20.
    # Setting to None lets vLLM pick its default (when supported).
    mamba_block_size: int | None = 1024
    # Extra kwargs forwarded as-is to ``AsyncEngineArgs``.
    extra_engine_kwargs: dict = field(default_factory=dict)

    def to_async_engine_args(self) -> AsyncEngineArgs:
        kw = dict(
            model=self.model,
            tokenizer=self.tokenizer or self.model,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            dtype=self.dtype,
            seed=self.seed,
            enable_prefix_caching=self.enable_prefix_caching,
            trust_remote_code=self.trust_remote_code,
            enable_expert_parallel=self.enable_expert_parallel,
            enforce_eager=self.enforce_eager,
        )
        if self.max_model_len is not None:
            kw["max_model_len"] = self.max_model_len
        if self.kv_cache_dtype is not None:
            kw["kv_cache_dtype"] = self.kv_cache_dtype
        if self.block_size is not None:
            kw["block_size"] = self.block_size
        if self.mamba_cache_mode is not None:
            kw["mamba_cache_mode"] = self.mamba_cache_mode
        if self.mamba_block_size is not None:
            kw["mamba_block_size"] = self.mamba_block_size
        kw.update(self.extra_engine_kwargs)
        # Filter unknown kwargs so we tolerate vLLM version drift across
        # checkouts (e.g. disable_log_requests was renamed).
        import inspect
        accepted = set(inspect.signature(AsyncEngineArgs).parameters.keys())
        unknown = [k for k in kw if k not in accepted]
        if unknown:
            print(f"[engine] ignoring unsupported AsyncEngineArgs kwargs: {unknown}",
                  flush=True)
            for k in unknown:
                kw.pop(k)
        return AsyncEngineArgs(**kw)


def _register_text_only_aliases() -> None:
    """Best-effort registration of text-only Qwen3.5 architecture names.

    Qwen3.5 SFT'd from the text-only base ships with config
    ``Qwen3_5ForConditionalGeneration`` (the multimodal class) but no visual
    weights. vLLM's loader insists every parameter of the architecture be
    present, which fails. ``Qwen3_5ForCausalLM`` is defined in the same
    module as a text-only class but not registered. Register it here so we
    can override the architecture in the model config to point at it.

    Qwen3.5 also mixes linear-attention + full-attention layers, so the
    text-only class needs ``is_hybrid=True`` for vLLM's KV cache manager to
    treat it as a hybrid model. Patch that attribute too.
    """
    try:
        from vllm.model_executor.models import ModelRegistry
        for arch in ("Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM"):
            try:
                ModelRegistry.register_model(arch, f"vllm.model_executor.models.qwen3_5:{arch}")
            except Exception:
                pass
        # Mark Qwen3_5ForCausalLM / Qwen3_5MoeForCausalLM as hybrid so the KV
        # cache manager picks the right code path.
        try:
            from vllm.model_executor.models import qwen3_5 as _q35
            for cls_name in ("Qwen3_5ForCausalLM", "Qwen3_5ForCausalLMBase",
                             "Qwen3_5MoeForCausalLM"):
                cls = getattr(_q35, cls_name, None)
                if cls is not None and not getattr(cls, "is_hybrid", False):
                    cls.is_hybrid = True
        except Exception:
            pass
    except Exception:
        pass


_register_text_only_aliases()


def _maybe_patch_text_only_arch(model_path: str) -> None:
    """If the local checkpoint dir advertises the multimodal architecture but
    has no visual weights, rewrite its config to the text-only counterpart.

    This is a one-shot in-place edit of ``config.json`` — idempotent.
    """
    import json, os
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        return
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
    except Exception:
        return
    archs = cfg.get("architectures") or []
    swaps = {
        "Qwen3_5ForConditionalGeneration": "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration": "Qwen3_5MoeForCausalLM",
    }
    new_archs = [swaps.get(a, a) for a in archs]
    if new_archs != archs:
        cfg["architectures"] = new_archs
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"[engine] patched {cfg_path}: {archs} → {new_archs}", flush=True)


class AsyncVLLM:
    """Convenience wrapper: load engine + tokenizer, expose ``generate``."""

    def __init__(self, config: VLLMEngineConfig):
        self.config = config
        # Architecture autopatch disabled: for Qwen3.5 we keep the
        # conditional-generation arch (pass --language-model-only for
        # text-only checkpoints). Re-enable if you have a truly text-only
        # checkpoint without visual weights.
        # _maybe_patch_text_only_arch(config.model)
        self.engine = AsyncLLMEngine.from_engine_args(config.to_async_engine_args())
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer or config.model,
            trust_remote_code=config.trust_remote_code,
        )

    # ----- prompt formatting -----

    def format_chat(self, messages: Sequence[dict],
                    add_generation_prompt: bool = True,
                    enable_thinking: bool | None = None) -> str:
        """Apply the model's chat template, returning the raw text prompt.

        ``add_generation_prompt=True`` adds the assistant-turn opener so the
        model continues with the response. Whether the template auto-emits
        ``<think>`` after the opener is model-dependent — we don't add one
        ourselves. Set ``enable_thinking`` for tokenizers, such as Qwen3.5's,
        that expose an explicit template switch; leave it as ``None`` to retain
        the tokenizer's default behavior.
        """
        kwargs = dict(
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return self.tokenizer.apply_chat_template(list(messages), **kwargs)

    def count_tokens(self, text: str) -> int:
        """Count tokens in raw text without adding model special tokens."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    # ----- generation -----

    async def generate(self, prompt: str, sampling: SamplingParams,
                       request_id: str | None = None) -> str:
        """Submit one prompt, return the final completion text (no prompt echo)."""
        rid = request_id or f"req-{uuid.uuid4().hex[:12]}"
        final = None
        async for out in self.engine.generate(prompt, sampling, rid):
            final = out  # last emission is the terminal RequestOutput
        if final is None or not final.outputs:
            raise RuntimeError(f"empty generation for request {rid}")
        return final.outputs[0].text

    async def generate_full(self, prompt: str, sampling: SamplingParams,
                            request_id: str | None = None):
        """Like ``generate`` but return the terminal ``RequestOutput`` itself.

        Used when the caller needs more than the decoded text -- e.g. per-token
        ``logprobs`` (set ``sampling.logprobs=K``) to measure generation entropy.
        The text is still ``out.outputs[0].text``; nothing else about generation
        changes, so this is a pure superset of ``generate``.
        """
        rid = request_id or f"req-{uuid.uuid4().hex[:12]}"
        final = None
        async for out in self.engine.generate(prompt, sampling, rid):
            final = out
        if final is None or not final.outputs:
            raise RuntimeError(f"empty generation for request {rid}")
        return final

    async def shutdown(self) -> None:
        """Best-effort engine teardown."""
        shutdown = getattr(self.engine, "shutdown", None)
        if callable(shutdown):
            res = shutdown()
            # vLLM's shutdown is sync on some versions, async on others.
            if hasattr(res, "__await__"):
                await res


def default_sampling(*, temperature: float = 0.6, top_p: float = 0.95,
                     max_tokens: int = 8192, stop: list[str] | None = None,
                     seed: int | None = None) -> SamplingParams:
    """Reasonable defaults for an SFT'd reasoning model."""
    kw = dict(temperature=temperature, top_p=top_p, max_tokens=max_tokens)
    if stop is not None:
        kw["stop"] = stop
    if seed is not None:
        kw["seed"] = seed
    return SamplingParams(**kw)


__all__ = ["AsyncVLLM", "VLLMEngineConfig", "default_sampling"]
