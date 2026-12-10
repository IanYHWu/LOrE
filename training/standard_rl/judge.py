"""Reward adapter for standard single-turn RL on top of Miles' async judge transport."""
from __future__ import annotations

import asyncio
import json
from functools import lru_cache
from pathlib import Path
from weakref import WeakKeyDictionary

from miles.rollout.llm_judge import ChatRequest, JudgeRuntime
from miles.utils.function_registry import load_function

from training.meta_reason_rl.flat_rollout import _problem_from_raw_prompt
from training.meta_reason_rl.judge import CorrectnessJudge
from training.meta_reason_rl.judges import BinaryAnswerJudge

_states: WeakKeyDictionary = WeakKeyDictionary()


def make_rubric_judge(config: dict) -> CorrectnessJudge:
    """Factory returning a rubric prompt/parser judge (HTTP transport is owned by Miles' JudgeRuntime)."""
    cfg = dict(config or {})
    cfg.setdefault("endpoint_url", "http://unused.local/v1/chat/completions")
    cfg.setdefault("model", "unused")
    return CorrectnessJudge(cfg)


def make_binary_judge(config: dict) -> BinaryAnswerJudge:
    """Factory returning a binary prompt/parser judge (HTTP transport is owned by Miles' JudgeRuntime)."""
    cfg = dict(config or {})
    cfg.setdefault("endpoint_url", "http://unused.local/v1/chat/completions")
    cfg.setdefault("model", "unused")
    return BinaryAnswerJudge(cfg)


class StandardRLJudgeAdapter:
    """Routes single-turn responses to rubric or binary judges based on `metadata.score_type`."""

    def __init__(self, config: dict, tokenizer=None):
        self.config = config
        self.tokenizer = tokenizer
        self.parser = load_function(config["answer_parser_path"], sync_required=True)
        self.judges = {
            name: load_function(spec["factory"], sync_required=True)(spec["config"])
            for name, spec in config["judges"].items()
        }
        if config.get("max_input_tokens", 32768) < 1:
            raise ValueError("judge max_input_tokens must be positive")

    def prepare(self, sample):
        info = sample.metadata or {}
        kind = str(info.get("score_type") or "rubric").strip().lower()
        if kind not in self.judges:
            raise ValueError(f"No judge configured for score_type={kind!r}")
        label = sample.label
        rubric = label.get("ground_truth", "") if isinstance(label, dict) else str(label or "")
        reference = str(info.get("reference_answer") or "")
        if kind == "binary" and not reference.strip():
            raise ValueError("Binary judge requires metadata.reference_answer")
        if kind == "rubric" and not rubric.strip():
            raise ValueError("Rubric judge requires a nonempty rubric")
        readout = self.parser(sample.response)
        if readout.fault:
            return {
                "score": 0.0,
                "judged": 0.0,
                "truncated": float(readout.fault == "truncated"),
            }
        answer = readout.answer
        if self.tokenizer is not None:
            ids = self.tokenizer.encode(answer, add_special_tokens=False)
            cap = self.config.get("max_input_tokens", 32768)
            if len(ids) > cap:
                answer = self.tokenizer.decode(ids[:cap], skip_special_tokens=False)
                answer += "\n\n[...response truncated for grader budget...]"
        problem = info.get("raw_problem")
        if not problem:
            prompt = sample.prompt
            if isinstance(prompt, str):
                problem = prompt
            elif isinstance(prompt, list):
                problem = _problem_from_raw_prompt(prompt)
        if not problem or not str(problem).strip():
            raise ValueError("Judge requires metadata.raw_problem or a non-empty prompt")
        prompt = self.judges[kind].build_prompt(str(problem), rubric, reference, answer)
        return ChatRequest(messages=[{"role": "user", "content": prompt}], context=kind)

    def parse_reply(self, content: str, context: str) -> dict:
        parsed = self.judges[context].parse_reply(content)
        return {
            "score": float(parsed["reward"]),
            "judged": float(parsed["ok"]),
            "truncated": 0.0,
        }


def transport_config(config: dict) -> dict:
    names = (
        "model",
        "endpoint_url",
        "api_key_env",
        "max_concurrency",
        "timeout_s",
        "max_attempts",
        "retry_initial_s",
        "retry_max_s",
        "block_on_failure",
        "retry_bad_requests",
        "error_log_dir",
    )
    result = {name: config[name] for name in names if name in config}
    result.setdefault("retry_initial_s", 5.0)
    result.setdefault("block_on_failure", True)
    result.setdefault("retry_bad_requests", True)
    generation = {
        "max_completion_tokens": config.get("max_output_tokens", 24576),
        "temperature": 1.0,
        "top_p": 1.0,
    }
    if config.get("reasoning_effort") is not None:
        generation["reasoning_effort"] = config["reasoning_effort"]
    generation.update(config.get("generation_kwargs", {}))
    result["generation_kwargs"] = generation
    return result


def make_runtime(config: dict, tokenizer=None) -> JudgeRuntime:
    return JudgeRuntime(transport_config(config), StandardRLJudgeAdapter(config, tokenizer))


@lru_cache
def _load_config(path: str) -> dict:
    return json.loads(Path(path).read_text())


async def reward(args, sample, **kwargs):
    if not args.llm_judge_config:
        raise ValueError("--llm-judge-config is required")
    loop_states = _states.setdefault(asyncio.get_running_loop(), {})
    key = (args.llm_judge_config, args.hf_checkpoint)
    if key not in loop_states:
        from miles.utils.processing_utils import load_tokenizer

        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=False)
        loop_states[key] = make_runtime(_load_config(args.llm_judge_config), tokenizer)
    return await loop_states[key].score(sample)
