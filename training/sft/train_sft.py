"""LOrE midtraining (SFT) launcher via Miles' synchronous SFT driver.

Supports Qwen3.5-9B, Qwen3.6-27B, and Qwen3.5-122B-A10B with assistant-only
cross-entropy loss over 65,536-token contexts (Table 12 in the paper).

Example:
    python -m training.sft.train_sft \\
        --family qwen3.5-9B \\
        --model-dir /path/to/models \\
        --model-name Qwen3.5-9B-LOrE-init \\
        --data-dir /path/to/sft_data \\
        --checkpoint-dir /path/to/checkpoints/lore-midt-9b \\
        --actor-num-nodes 2 --train-tp 4 --train-cp 1 --train-pp 1 --train-ep 1
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import typer
from miles.utils.external_utils import command_utils as U

FAMILIES = {
    "qwen3.5-9B": dict(layers=32, experts=0),
    "qwen3.6-27B": dict(layers=64, experts=0),
    "qwen3.5-122B-A10B": dict(layers=48, experts=256),
}
SEQ_LENGTH = 65536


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
    data_dir: str = "/path/to/sft_data"
    validation_data: str = ""
    checkpoint_dir: str = "./checkpoints/lore-sft"
    repo_root: str = str(Path(__file__).resolve().parents[2])
    data_source_path: str = "training.sft.data.EpochDataSource"
    validation_data_source_path: str = "miles.rollout.data_source.RolloutDataSource"
    rollout_function_path: str = "training.sft.data.generate_rollout"
    megatron_path: str = "/root/Megatron-LM"
    train_script: str = "train_sft.py"
    num_gpus_per_node: int = 8
    actor_num_nodes: int = 2
    train_tp: int = 4
    train_cp: int = 1
    train_pp: int = 1
    train_ep: int = 1
    # Paper defaults (Table 12): 6 epochs, cosine 2e-5 -> 2e-6, 3% warmup, GBS 128.
    # Leave num_rollout=None to train for exactly num_epoch epochs; set num_rollout to cap updates.
    num_rollout: int | None = None
    num_epoch: int = 6
    global_batch_size: int = 128
    lr: float = 2e-5
    min_lr: float = 2e-6
    warmup_iters: int = 120
    save_interval: int = 200
    eval_interval: int = 200
    keep_best: bool = True
    # Dynamic packing: 0 keeps 1 example per microbatch; >0 packs up to this per-GPU token budget.
    max_tokens_per_gpu: int = 0
    balance_by_flops: bool = False
    recompute: Literal["full", "full-block", "selective", "none"] = "full"
    recompute_num_layers: int = 1
    log_probs_backend: Literal["fused", "fused_lm_head"] = "fused"
    log_probs_chunk_size: int = 256
    mtp: bool = False
    mtp_loss_scale: float = 0.1
    linear_attention_backend: Literal["fla", "flashqla"] = "fla"
    overlap_comm: bool = False
    precision_aware_optimizer: bool = True
    wandb_project: str = ""
    wandb_entity: str = ""
    extra_args: str = ""

    def __post_init__(self):
        family = FAMILIES[self.family]
        world = self.actor_num_nodes * self.num_gpus_per_node
        model_parallel = self.train_tp * self.train_cp * self.train_pp
        if not self.validation_data:
            raise ValueError("--validation-data is required by Miles' train_sft.py")
        if min(world, model_parallel, self.train_ep, self.num_epoch) <= 0 or world % model_parallel:
            raise ValueError("World size must be divisible by TP * CP * PP")
        if self.num_rollout is not None and self.num_rollout <= 0:
            raise ValueError("num_rollout must be positive when set")
        dp = world // model_parallel
        if self.global_batch_size % dp:
            raise ValueError(
                f"Global batch {self.global_batch_size} must be divisible by data parallel size {dp}"
            )
        if family["layers"] % self.train_pp:
            raise ValueError("Layer count must be divisible by pipeline parallel size")
        if family["experts"]:
            if family["experts"] % self.train_ep or world % (self.train_ep * self.train_pp):
                raise ValueError("Layer/expert counts must be divisible by the chosen topology")
        elif self.train_ep != 1:
            raise ValueError("Dense models require train_ep=1")
        if self.max_tokens_per_gpu and self.max_tokens_per_gpu * self.train_cp < SEQ_LENGTH:
            raise ValueError(f"max_tokens_per_gpu * CP must be >= {SEQ_LENGTH}")
        if self.balance_by_flops and not self.max_tokens_per_gpu:
            raise ValueError("balance_by_flops requires max_tokens_per_gpu > 0")
        if self.linear_attention_backend == "flashqla" and self.train_cp > 1:
            raise ValueError("flashqla does not support context parallelism > 1")


def _recompute_args(args: ScriptArgs) -> str:
    if args.recompute == "none":
        return ""
    if args.recompute == "selective":
        return "--recompute-granularity selective "
    method = "uniform" if args.recompute == "full" else "block"
    return (
        f"--recompute-granularity full --recompute-method {method} "
        f"--recompute-num-layers {args.recompute_num_layers} "
    )


def _train_args(args: ScriptArgs) -> str:
    q = shlex.quote
    model = f"{args.model_dir}/{args.model_name}" if args.model_name else args.model_dir
    batching = (
        f"--use-dynamic-batch-size --max-tokens-per-gpu {args.max_tokens_per_gpu} "
        if args.max_tokens_per_gpu
        else ""
    ) + ("--balance-by-flops " if args.balance_by_flops else "")
    val_flags = (
        f"--sft-validation-data {q(args.validation_data)} "
        f"--sft-validation-data-source-path {q(args.validation_data_source_path)} "
        f"--sft-eval-interval {args.eval_interval} "
        if args.validation_data
        else ""
    )
    horizon_flags = (
        f"--num-rollout {args.num_rollout} "
        if args.num_rollout is not None
        else f"--num-epoch {args.num_epoch} "
    )
    flags = (
        f"--hf-checkpoint {q(model)} --ref-load {q(model)} "
        f"--load {q(args.checkpoint_dir)} --save {q(args.checkpoint_dir)} --save-interval {args.save_interval} "
        f"--rollout-function-path {q(args.rollout_function_path)} --data-source-path {q(args.data_source_path)} "
        f"--prompt-data {q(args.data_dir)} "
        + val_flags
        + "--input-key messages --loss-mask-type qwen3 --rollout-shuffle --rollout-seed 1 "
        + horizon_flags
        + f"--rollout-batch-size {args.global_batch_size} "
        f"--n-samples-per-prompt 1 --global-batch-size {args.global_batch_size} --micro-batch-size 1 "
        + batching
        + "--loss-type sft_loss --calculate-per-token-loss --disable-compute-advantages-and-returns "
        "--debug-train-only --balance-data "
        f"--tensor-model-parallel-size {args.train_tp} --sequence-parallel "
        f"--pipeline-model-parallel-size {args.train_pp} --context-parallel-size {args.train_cp} "
        f"--expert-model-parallel-size {args.train_ep} --expert-tensor-parallel-size 1 "
        + _recompute_args(args)
        + f"--seq-length {SEQ_LENGTH} "
        f"--log-probs-backend {args.log_probs_backend} --log-probs-chunk-size {args.log_probs_chunk_size} "
        f"--linear-attention-backend {args.linear_attention_backend} "
        f"--optimizer adam --lr {args.lr} --lr-decay-style cosine --min-lr {args.min_lr} "
        f"--lr-warmup-iters {args.warmup_iters} "
        "--weight-decay 0.01 --adam-beta1 0.9 --adam-beta2 0.999 --clip-grad 1 --seed 42 "
        + (
            "--use-precision-aware-optimizer --main-params-dtype fp32 --exp-avg-dtype fp32 --exp-avg-sq-dtype fp32 "
            if args.precision_aware_optimizer
            else ""
        )
        + "--attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 --attention-backend flash "
        f"--actor-num-nodes {args.actor_num_nodes} --actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
    )
    if args.mtp:
        flags += f"--enable-mtp-training --mtp-num-layers 1 --mtp-loss-scaling-factor {args.mtp_loss_scale} "
    if args.overlap_comm:
        flags += "--overlap-grad-reduce "
    return flags + ("--sft-keep-best " if args.keep_best and args.validation_data else "") + args.extra_args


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
        megatron_path=args.megatron_path,
        train_script=args.train_script,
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
