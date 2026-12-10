"""Configuration and logical model routing for midtraining v4."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelRoute:
    provider: str
    model: str
    endpoint: str | None = None
    api_key_env: str | None = None
    concurrency_group: str | None = None
    reasoning_effort: str | None = None
    max_tokens: int = 32768
    temperature: float = 1.0
    top_p: float = 1.0
    concurrency: int = 32
    retries: int = 3
    timeout_s: float = 7200.0
    stream: bool = False

    def __post_init__(self) -> None:
        if self.provider not in {"openai", "deepseek"}:
            raise ValueError(f"unsupported provider: {self.provider}")
        if not self.model:
            raise ValueError("model route requires a model")
        if self.provider == "deepseek" and not self.endpoint:
            raise ValueError("deepseek route requires an OpenAI-compatible endpoint")
        if self.max_tokens <= 0 or self.concurrency <= 0 or self.retries < 0:
            raise ValueError("invalid model-route budget")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "api_key_env": self.api_key_env,
            "concurrency_group": self.concurrency_group,
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "concurrency": self.concurrency,
            "retries": self.retries,
            "timeout_s": self.timeout_s,
            "stream": self.stream,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelRoute:
        return cls(**data)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def generation_fingerprint(self) -> str:
        """Hash only settings capable of changing generated content."""

        payload = {
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


DEFAULT_PHASE_ROUTES = {
    "f0": "deepseek_high",
    "f1": "terra_high",
    "f2": "luna_xhigh",
    "f3": "deepseek_high",
    "f4": "deepseek_high",
    "f4_escalate": "deepseek_high",
    "f5": "deepseek_high",
    "f5_confirm": "deepseek_high",
    "guided": "terra_high",
    "final_answer": "deepseek_high",
    "final_judge": "luna_high",
    "mr_stocktake": "deepseek_high",
    "mr_deliberation": "deepseek_high",
    "termination_cot": "deepseek_high",
}


@dataclass
class RunConfig:
    out_dir: str
    routes: dict[str, ModelRoute]
    phase_routes: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_PHASE_ROUTES)
    )
    min_layers: int = 3
    max_steps: int = 8
    guided_max_steps: int = 3
    max_candidates: int = 5
    max_selected: int = 3
    execution_retries: int = 1
    trajectories_per_problem: int = 1
    final_score_threshold: float = 0.75
    allow_uncertain_f0: bool = False
    require_termination_for_sft: bool = True
    seed: int = 0
    max_trajectories_in_flight: int = 0
    tokenizer: str = ""
    max_training_tokens: int = 65536

    def __post_init__(self) -> None:
        if self.min_layers < 0 or self.max_steps <= 0 or self.guided_max_steps < 0:
            raise ValueError("invalid layer limits")
        if not 1 <= self.max_selected <= min(3, self.max_candidates):
            raise ValueError("max_selected must be in [1, min(3, max_candidates)]")
        for phase, route_name in self.phase_routes.items():
            if route_name not in self.routes:
                raise ValueError(
                    f"phase {phase!r} references missing route {route_name!r}"
                )
        group_limits: dict[str, int] = {}
        for route_name, route in self.routes.items():
            group = route.concurrency_group or route_name
            old_limit = group_limits.setdefault(group, route.concurrency)
            if old_limit != route.concurrency:
                raise ValueError(
                    f"routes in concurrency group {group!r} must share one limit"
                )

    def route(self, phase: str) -> ModelRoute:
        try:
            return self.routes[self.phase_routes[phase]]
        except KeyError as exc:
            raise KeyError(f"no model route configured for phase {phase!r}") from exc

    def route_name(self, phase: str) -> str:
        try:
            return self.phase_routes[phase]
        except KeyError as exc:
            raise KeyError(f"no model route configured for phase {phase!r}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": self.out_dir,
            "routes": {k: v.to_dict() for k, v in self.routes.items()},
            "phase_routes": self.phase_routes,
            "min_layers": self.min_layers,
            "max_steps": self.max_steps,
            "guided_max_steps": self.guided_max_steps,
            "max_candidates": self.max_candidates,
            "max_selected": self.max_selected,
            "execution_retries": self.execution_retries,
            "trajectories_per_problem": self.trajectories_per_problem,
            "final_score_threshold": self.final_score_threshold,
            "allow_uncertain_f0": self.allow_uncertain_f0,
            "require_termination_for_sft": self.require_termination_for_sft,
            "seed": self.seed,
            "max_trajectories_in_flight": self.max_trajectories_in_flight,
            "tokenizer": self.tokenizer,
            "max_training_tokens": self.max_training_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        values = dict(data)
        values["routes"] = {
            name: ModelRoute.from_dict(spec) for name, spec in data["routes"].items()
        }
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()
