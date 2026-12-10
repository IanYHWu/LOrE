"""Standard single-turn CISPO RL launcher via Miles (Section 5.3 baselines).

Example:
    python -m training.standard_rl.train_rl \\
        --model-dir /path/to/models \\
        --model-name Qwen3.5-9B \\
        --data-dir /path/to/rl_data \\
        --judge-config training/standard_rl/example_judge_config.json
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import typer
from miles.utils.external_utils import command_utils as U


def _repo_pythonpath(repo_root: str) -> str:
    entries = [repo_root]
    existing = os.environ.get("PYTHONPATH", "")
    for part in existing.split(":"):
        if part and part not in entries:
            entries.append(part)
    return ":".join(entries)


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=lambda: U.create_run_id())
    family: Literal["qwen3.5-9B", "qwen3.6-27B", "qwen3.5-122B-A10B"] = "qwen3.5-9B"
    model_dir: str = "/path/to/models"
    model_name: str = "Qwen3.5-9B"
    data_dir: str = "/path/to/rl_data"
    judge_config: str = "training/standard_rl/example_judge_config.json"
    megatron_path: str = "/root/Megatron-LM"
    repo_root: str = str(Path(__file__).resolve().parents[2])
    num_gpus_per_node: int = 8
    actor_num_nodes: int = 1
    actor_gpus: int = 8
    rollout_gpus: int = 8
    train_tp: int = 4
    train_cp: int = 1
    train_ep: int = 1
    optimizer_cpu_offload: bool = True
    rollout_tp: int = 1
    rollout_dp: int = 1
    rollout_ep: int = 1
    rollout_max_running_requests: int = 64
    rollout_max_mamba_cache_size: int | None = None
    rollout_router_policy: Literal["cache_aware", "round_robin"] = "cache_aware"
    num_rollout: int = 300
    rollout_batch_size: int = 32
    samples_per_prompt: int = 16
    response_length: int = 92160
    prompt_length: int = 2048
    context_length: int = 94464
    lr: float = 1e-6
    clip_low: float = 10.0
    clip_high: float = 4.0
    update_interval: int = 2
    max_weight_staleness: int | None = None
    keep_latest_checkpoint: bool = True
    concurrency: int = 512
    eval_interval: int = 30
    save_interval: int = 5
    skip_eval_before_train: bool = True
    load: str = ""
    checkpoint_dir: str = ""
    extra_args: str = ""
    wandb_project: str = ""
    wandb_entity: str = ""

    def __post_init__(self):
        train_gpus = self.actor_num_nodes * self.actor_gpus
        if min(self.actor_num_nodes, self.actor_gpus, self.train_tp, self.train_cp, self.train_ep, self.rollout_tp) < 1:
            raise ValueError("Parallel sizes and GPU counts must be positive")
        if train_gpus % (self.train_tp * self.train_cp) or train_gpus % self.train_ep:
            raise ValueError("Training GPUs must be divisible by TP * CP and by EP")
        dp = train_gpus // (self.train_tp * self.train_cp)
        if (self.rollout_batch_size * self.samples_per_prompt) % dp:
            raise ValueError(f"Global batch must be divisible by training DP size ({dp})")
        if self.rollout_gpus % self.rollout_tp:
            raise ValueError("Rollout GPUs must be divisible by rollout_tp")
        if self.family != "qwen3.5-122B-A10B" and (self.train_ep != 1 or self.rollout_ep != 1 or self.rollout_dp != 1):
            raise ValueError("Dense models require train_ep=1, rollout_ep=1, rollout_dp=1")


def _train_args(args: ScriptArgs) -> str:
    q = shlex.quote
    model = f"{args.model_dir}/{args.model_name}" if args.model_name else args.model_dir
    moe = args.family == "qwen3.5-122B-A10B"
    checkpoint_dir = args.checkpoint_dir or f"{args.output_dir}/{args.run_id}/checkpoints"
    checkpoint = (
        f"--hf-checkpoint {q(model)} --ref-load {q(model)} --load {q(args.load or model)} "
        f"--save {q(checkpoint_dir)} --save-interval {args.save_interval} "
    )
    if args.load:
        checkpoint += "--use-checkpoint-opt-param-scheduler "
    if args.keep_latest_checkpoint:
        retain_interval = args.save_interval * (args.num_rollout // args.save_interval + 1)
        checkpoint += f"--save-retain-interval {retain_interval} "

    rollout = (
        f"--prompt-data {q(args.data_dir + '/train.parquet')} --input-key prompt "
        "--label-key reward_model --metadata-key extra_info --apply-chat-template --rollout-shuffle "
        "--custom-rm-path training.standard_rl.judge.reward --reward-key score "
        f"--llm-judge-config {q(args.judge_config)} --num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} --n-samples-per-prompt {args.samples_per_prompt} "
        f"--global-batch-size {args.rollout_batch_size * args.samples_per_prompt} "
        f"--rollout-max-response-len {args.response_length} --rollout-max-prompt-len {args.prompt_length} "
        "--rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 --balance-data "
        "--fully-async --pause-generation-mode in_place "
        f"--update-weights-interval {args.update_interval} "
        f"--async-max-concurrent-samples {args.concurrency} "
    )
    if args.max_weight_staleness is not None:
        rollout += f"--max-weight-staleness {args.max_weight_staleness} "

    algorithm = (
        "--advantage-estimator grpo --policy-loss-type cispo --use-rollout-logprobs "
        "--skip-actor-forward-only --calculate-per-token-loss --observe-training-entropy "
        f"--eps-clip {args.clip_low} --eps-clip-high {args.clip_high} --entropy-coef 0 --kl-coef 0 "
    )
    optimizer = (
        f"--optimizer adam --lr {args.lr} --lr-decay-style constant --weight-decay 0.01 "
        "--adam-beta1 0.9 --adam-beta2 0.999 --clip-grad 1 "
    )
    if args.optimizer_cpu_offload:
        optimizer += "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer "
    else:
        optimizer += "--use-precision-aware-optimizer --main-params-dtype fp32 --exp-avg-dtype fp32 --exp-avg-sq-dtype fp32 "

    performance = (
        f"--seed 42 --tensor-model-parallel-size {args.train_tp} --sequence-parallel "
        f"--pipeline-model-parallel-size 1 --context-parallel-size {args.train_cp} --micro-batch-size 1 "
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        "--log-probs-chunk-size 256 --attention-dropout 0 --hidden-dropout 0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash "
    )
    engines = (
        f"--num-gpus-per-node {args.num_gpus_per_node} --actor-num-nodes {args.actor_num_nodes} "
        f"--actor-num-gpus-per-node {args.actor_gpus} --rollout-num-gpus {args.rollout_gpus} "
        f"--rollout-num-gpus-per-engine {args.rollout_tp} --sglang-context-length {args.context_length} "
        f"--sglang-mem-fraction-static 0.85 --sglang-max-running-requests {args.rollout_max_running_requests} "
        "--sglang-chunked-prefill-size 8192 --namespaced-radix-cache "
    )
    if args.rollout_dp > 1:
        engines += f"--sglang-enable-dp-attention --sglang-data-parallel-size {args.rollout_dp} "
    if args.rollout_ep > 1:
        engines += f"--sglang-ep-size {args.rollout_ep} "
    if args.rollout_max_mamba_cache_size is not None:
        engines += f"--sglang-max-mamba-cache-size {args.rollout_max_mamba_cache_size} "
    if args.rollout_router_policy != "cache_aware":
        engines += f"--sglang-router-policy {args.rollout_router_policy} "
    if moe:
        engines += "--use-rollout-routing-replay "
        performance += f"--expert-model-parallel-size {args.train_ep} --expert-tensor-parallel-size 1 "

    val_path = Path(args.data_dir) / "val.parquet"
    evaluation = ""
    if val_path.exists():
        evaluation = (
            f"--eval-prompt-data validation {q(str(val_path))} --eval-interval {args.eval_interval} "
            f"--n-samples-per-eval-prompt 3 --eval-max-response-len {args.response_length} "
            "--eval-temperature 1 --eval-top-p 1 --eval-top-k -1 "
        )
        if args.skip_eval_before_train:
            evaluation += "--skip-eval-before-train "

    return checkpoint + rollout + algorithm + optimizer + performance + engines + evaluation + args.extra_args


def execute(args: ScriptArgs) -> None:
    wandb = []
    if args.wandb_project:
        wandb = ["--use-wandb", "--wandb-project", args.wandb_project, "--wandb-group", args.run_id]
        if args.wandb_entity:
            wandb += ["--wandb-team", args.wandb_entity]
    args.create_backend().execute_train(
        train_args=_train_args(args) + (" " + shlex.join(wandb) if wandb else ""),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.family,
        train_script="train_async.py",
        megatron_path=args.megatron_path,
        job_lifetime="launcher",
        extra_env_vars={
            "PYTHONPATH": _repo_pythonpath(args.repo_root),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
