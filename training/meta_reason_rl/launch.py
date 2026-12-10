"""CLI launcher for LOrE multi-turn orchestration RL via Miles.

Examples:
    # Full LOrE RL (context buffer + early exploration bonus enabled):
    python -m training.meta_reason_rl.launch --print-command

    # Disable the context buffer (train from scratch):
    python -m training.meta_reason_rl.launch --disable-buffer

    # Disable the exploration bonus (outcome reward only):
    python -m training.meta_reason_rl.launch --disable-exploration-bonus
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path


def _env(name: str, default) -> str:
    return os.environ.get(name, str(default))


def build_miles_command(
    *,
    disable_buffer: bool = False,
    disable_exploration_bonus: bool = False,
    extra=(),
) -> list[str]:
    from miles.utils.external_utils.model_args_utils import load_model_args
    from omegaconf import OmegaConf

    model = os.environ.get("HF_MODEL_PATH")
    if not model:
        raise ValueError("Set HF_MODEL_PATH to the local midtrained policy checkpoint")
    train_spec = os.environ.get("MR_TRAIN_SPEC")
    if not train_spec:
        raise ValueError("Set MR_TRAIN_SPEC to the RL training dataset (.parquet, .jsonl, or HF repo)")

    name = _env("EXPERIMENT_NAME", "lore_rl")
    save = _env("DEFAULT_LOCAL_DIR", Path("./checkpoints") / name)
    groups = int(_env("PPO_MINI_BATCH_SIZE", 32))
    siblings = int(_env("ROLLOUT_N", 8))

    cmd = [sys.executable, "-m", "training.meta_reason_rl.backends.miles.main", "--mr-scaffold", "lore"]
    cmd += shlex.split(load_model_args(_env("MILES_MODEL_TYPE", "qwen3.5-9B")))
    values = {
        "--hf-checkpoint": model,
        "--ref-load": model,
        "--load": _env("RESUME_FROM_PATH", model),
        "--save": save,
        "--mr-train-spec": train_spec,
        "--num-rollout": _env("TOTAL_ROLLOUT_STEPS", 200),
        "--rollout-batch-size": groups,
        "--n-samples-per-prompt": siblings,
        "--global-batch-size": groups * siblings,
        "--rollout-max-prompt-len": _env("MAX_PROMPT_LENGTH", 131072),
        "--rollout-max-response-len": _env("FA_MAX_TOKENS", 49152),
        "--rollout-max-context-len": _env("MAX_MODEL_LEN", 200000),
        "--rollout-temperature": _env("ROLLOUT_TEMPERATURE", 1.0),
        "--rollout-top-p": _env("ROLLOUT_TOP_P", 1.0),
        "--rollout-top-k": -1,
        "--pause-generation-mode": "in_place",
        "--update-weights-interval": _env("TRIGGER_SYNC", 2),
        "--async-max-concurrent-samples": _env("MILES_MAX_CONCURRENT_SAMPLES", 256),
        "--max-weight-staleness": _env("MILES_MAX_WEIGHT_STALENESS", 2),
        "--async-unused-samples-handler": "retry",
        "--advantage-estimator": "grpo",
        "--policy-loss-type": _env("POLICY_LOSS_MODE", "cispo"),
        "--eps-clip": _env("CLIP_RATIO_LOW", 10.0),
        "--eps-clip-high": _env("CLIP_RATIO_HIGH", 4.0),
        "--entropy-coef": 0,
        "--kl-coef": 0,
        "--kl-loss-coef": 0,
        "--optimizer": "adam",
        "--lr": _env("ACTOR_LR", 1e-6),
        "--lr-decay-style": "constant",
        "--weight-decay": 0.01,
        "--adam-beta1": 0.9,
        "--adam-beta2": 0.999,
        "--clip-grad": 1.0,
        "--tensor-model-parallel-size": _env("TRAIN_TP", 4),
        "--context-parallel-size": _env("TRAIN_CP", 1),
        "--pipeline-model-parallel-size": 1,
        "--micro-batch-size": 1,
        "--max-tokens-per-gpu": _env("MILES_MAX_TOKENS_PER_GPU", 200000),
        "--recompute-granularity": "full",
        "--recompute-method": "uniform",
        "--recompute-num-layers": 1,
        "--log-probs-chunk-size": 256,
        "--attention-dropout": 0,
        "--hidden-dropout": 0,
        "--attention-backend": "flash",
        "--num-gpus-per-node": _env("NUM_GPUS_PER_NODE", 8),
        "--actor-num-nodes": _env("TRAIN_NNODES", 1),
        "--actor-num-gpus-per-node": _env("TRAIN_GPUS", 8),
        "--rollout-num-gpus": int(_env("ROLLOUT_NNODES", 1)) * int(_env("ROLLOUT_GPUS", 8)),
        "--rollout-num-gpus-per-engine": _env("ROLLOUT_TP", 1),
        "--sglang-context-length": _env("MAX_MODEL_LEN", 200000),
        "--sglang-mem-fraction-static": _env("MILES_POLICY_MEM_FRACTION", 0.80),
        "--sglang-max-running-requests": _env("MILES_POLICY_MAX_REQUESTS", 32),
        "--sglang-chunked-prefill-size": 8192,
        "--save-interval": _env("SAVE_FREQ", 5),
    }
    for flag, value in values.items():
        cmd += [flag, str(value)]
    cmd += [
        "--fully-async",
        "--use-rollout-logprobs",
        "--skip-actor-forward-only",
        "--calculate-per-token-loss",
        "--observe-training-entropy",
        "--use-dynamic-batch-size",
        "--sequence-parallel",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
        "--use-precision-aware-optimizer",
        "--rollout-shuffle",
        "--namespaced-radix-cache",
    ]
    if _env("MILES_OPTIMIZER_CPU_OFFLOAD", 1) not in ("0", "false", "False"):
        cmd += ["--optimizer-cpu-offload", "--overlap-cpu-optimizer-d2h-h2d"]
    if os.environ.get("WANDB_PROJECT"):
        cmd += ["--use-wandb", "--wandb-project", os.environ["WANDB_PROJECT"], "--wandb-group", name]
        if os.environ.get("WANDB_ENTITY"):
            cmd += ["--wandb-team", os.environ["WANDB_ENTITY"]]
    if os.environ.get("MR_VAL_SPEC"):
        cmd += [
            "--mr-val-spec",
            os.environ["MR_VAL_SPEC"],
            "--eval-interval",
            _env("TEST_FREQ", 30),
            "--n-samples-per-eval-prompt",
            _env("VAL_N", 3),
            "--skip-eval-before-train",
        ]
    if os.environ.get("MR_SCAFFOLD_CONFIG"):
        cmd += ["--mr-config", os.environ["MR_SCAFFOLD_CONFIG"]]

    overrides = {
        "meta_reasoning.e_model.model": _env("E_MODEL_NAME", model),
        "meta_reasoning.e_model.endpoint_url": _env("E_MODEL_ENDPOINT_URL", ""),
        "meta_reasoning.dump_dir": _env("ROLLOUT_DUMP_DIR", Path("./outputs/rl_rollout_dumps") / name),
        "reward.reward_kwargs.judge.endpoint_url": _env(
            "JUDGE_ENDPOINT_URL", "https://api.openai.com/v1/chat/completions"
        ),
        "reward.reward_kwargs.judge.model": _env("JUDGE_MODEL", "gpt-5.6-luna"),
    }
    mapping = {
        "MAX_LAYERS": "meta_reasoning.max_layers",
        "MAX_DIRECTIONS_PER_LAYER": "meta_reasoning.max_directions_per_layer",
        "MR_MAX_TOKENS": "meta_reasoning.mr_max_tokens",
        "FA_MAX_TOKENS": "meta_reasoning.fa_max_tokens",
        "E_MAX_TOKENS": "meta_reasoning.e_max_tokens",
        "TRAIN_PROMPT_LEN": "meta_reasoning.train_prompt_len",
        "PROMPT_SET": "meta_reasoning.prompt_set",
        "E_PROMPT_SET": "meta_reasoning.e_prompt_set",
        "FROZEN_ROLES": "meta_reasoning.frozen_roles",
        "E_TIMEOUT_S": "meta_reasoning.e_model.timeout_s",
        "E_TRANSPORT_MAX_RETRIES": "meta_reasoning.e_model.max_retries",
        "E_MAX_CONCURRENCY": "meta_reasoning.e_model.max_concurrency",
        "E_TEMPERATURE": "meta_reasoning.e_model.temperature",
        "E_TOP_P": "meta_reasoning.e_model.top_p",
        "MR_BUFFER_ENABLE": "meta_reasoning.buffer.enable",
        "MR_BUFFER_WARMSTART": "meta_reasoning.buffer.warmstart_path",
        "MR_BUFFER_MAX_SAMPLED_STEP": "meta_reasoning.buffer.max_sampled_step",
        "DIRECTION_JUDGE_ENABLED": "meta_reasoning.direction_judge.enabled",
        "DIRECTION_PROGRESS_BONUS": "meta_reasoning.direction_judge.progress_bonus_per_direction",
        "DIRECTION_PROGRESS_BONUS_UNTIL_STEP": "meta_reasoning.direction_judge.progress_bonus_until_step",
        "DIRECTION_MAX_BONUS_DIRECTIONS": "meta_reasoning.direction_judge.max_bonus_directions",
        "DIRECTION_JUDGE_MODEL": "meta_reasoning.direction_judge.judge.model",
        "DIRECTION_JUDGE_ENDPOINT_URL": "meta_reasoning.direction_judge.judge.endpoint_url",
        "DIRECTION_JUDGE_REASONING_EFFORT": "meta_reasoning.direction_judge.judge.reasoning_effort",
        "DIRECTION_JUDGE_MAX_CONCURRENCY": "meta_reasoning.direction_judge.judge.max_concurrency",
        "JUDGE_REASONING_EFFORT": "reward.reward_kwargs.judge.reasoning_effort",
        "JUDGE_MAX_OUTPUT_TOKENS": "reward.reward_kwargs.judge.max_output_tokens",
        "BINARY_JUDGE_REASONING_EFFORT": "reward.reward_kwargs.binary_judge.reasoning_effort",
        "ADV_DROP_STD": "meta_reasoning.adv_drop_std",
        "USE_DUMMY": "meta_reasoning.use_dummy",
        "DUMP_K": "meta_reasoning.dump_k",
        "DUMP_ALL_ROLLOUTS": "meta_reasoning.dump_all_rollouts",
    }
    for env_key, cfg_key in mapping.items():
        if env_key in os.environ:
            val = OmegaConf.from_dotlist(["value=" + os.environ[env_key]]).value
            if OmegaConf.is_config(val):
                val = OmegaConf.to_container(val, resolve=True)
            overrides[cfg_key] = val

    if "E_MAX_TOKENS" in os.environ:
        overrides["meta_reasoning.e_model.max_output_tokens"] = int(os.environ["E_MAX_TOKENS"])

    # Explicit CLI switches take precedence over env vars.
    if disable_buffer:
        overrides["meta_reasoning.buffer.enable"] = False
        overrides["meta_reasoning.buffer.warmstart_path"] = None
    if disable_exploration_bonus:
        overrides["meta_reasoning.direction_judge.enabled"] = False
        overrides["meta_reasoning.direction_judge.progress_bonus_per_direction"] = 0.0

    # Multi-node frozen executor fleet: E_MODEL_ENDPOINT_URL_0, E_MODEL_ENDPOINT_URL_1, ...
    endpoints = []
    i = 0
    while os.environ.get(f"E_MODEL_ENDPOINT_URL_{i}"):
        endpoints.append(
            {
                "name": f"e{i}",
                "endpoint_url": os.environ[f"E_MODEL_ENDPOINT_URL_{i}"],
                "model": overrides["meta_reasoning.e_model.model"],
                "dp_size": int(_env("E_DP_SIZE", 8)),
            }
        )
        i += 1
    if endpoints:
        overrides["meta_reasoning.e_model.endpoints"] = endpoints

    for key, value in overrides.items():
        cmd += ["--mr-set", f"{key}={json.dumps(value)}"]
    cmd += shlex.split(os.environ.get("MILES_EXTRA_ARGS", ""))
    return cmd + list(extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--print-command", action="store_true", help="Print the composed Miles command and exit.")
    parser.add_argument(
        "--disable-buffer",
        action="store_true",
        help="Disable context-buffer prefix reuse (roll out every trajectory from scratch).",
    )
    parser.add_argument(
        "--disable-exploration-bonus",
        action="store_true",
        help="Disable the exploration bonus regularizer (optimize outcome reward only).",
    )
    args, extra = parser.parse_known_args(argv)
    if extra[:1] == ["--"]:
        extra = extra[1:]
    cmd = build_miles_command(
        disable_buffer=args.disable_buffer,
        disable_exploration_bonus=args.disable_exploration_bonus,
        extra=extra,
    )
    if args.print_command:
        print(shlex.join(cmd))
        return
    os.execvpe(cmd[0], cmd, os.environ)


if __name__ == "__main__":
    main()
