"""Run Miles' asynchronous RL trainer with the LOrE multi-turn orchestration plugin."""
from __future__ import annotations

import asyncio
import importlib.util
import os
from pathlib import Path

from omegaconf import OmegaConf

from training.meta_reason_rl.backends.miles.config import scaffold_config

ROLLOUT = "training.meta_reason_rl.backends.miles.rollout.MetaReasoningRolloutFn"
REWARDS = "training.meta_reason_rl.backends.miles.samples.precomputed_rewards"
FILTER = "training.meta_reason_rl.backends.miles.samples.keep_trainable_group"


def add_arguments(parser):
    parser.add_argument("--mr-scaffold", choices=["lore"], default="lore")
    parser.add_argument(
        "--mr-preflight",
        action="store_true",
        help="Validate configuration and datasets without launching GPU workers",
    )
    parser.add_argument("--mr-config", help="Optional YAML overrides on top of config/lore_rl.yaml")
    parser.add_argument("--mr-set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--mr-train-spec", help="Raw training dataset (HF ID or local parquet/jsonl)")
    parser.add_argument("--mr-val-spec", help="Optional raw validation dataset")
    parser.add_argument("--mr-eval-concurrency", type=int, default=32)
    return parser


def prepare_args(args):
    """Serialize LOrE scaffold configuration and adapt raw datasets before Miles validation."""
    if getattr(args, "megatron_config", None) is not None:
        raise ValueError("LOrE supports one trainable orchestrator policy")
    if args.partial_rollout or not args.rollout_global_dataset:
        raise ValueError("LOrE uses complete scaffold groups from the global dataset")
    if args.train_backend != "megatron":
        raise ValueError("LOrE Miles RL requires Megatron for variable-row rollout scheduling")
    if not args.fully_async or args.apply_chat_template:
        raise ValueError("use --fully-async and leave --apply-chat-template off (the scaffold renders each turn)")
    if args.advantage_estimator != "grpo" or args.normalize_advantages or not args.calculate_per_token_loss:
        raise ValueError("LOrE requires GRPO, precomputed branch advantages, and --calculate-per-token-loss")
    if args.kl_coef or args.kl_loss_coef or args.entropy_coef:
        raise ValueError("LOrE uses zero KL/entropy coefficients")
    if not args.use_rollout_logprobs or args.use_tis:
        raise ValueError("use --use-rollout-logprobs for the async behavior-policy objective")
    if not args.use_dynamic_batch_size or args.use_dynamic_global_batch_size:
        raise ValueError("use dynamic microbatches with a fixed global batch measured in branches")
    if args.global_batch_size != args.rollout_batch_size * args.n_samples_per_prompt:
        raise ValueError("global_batch_size must equal rollout_batch_size * n_samples_per_prompt")
    if args.mr_eval_concurrency < 1 or args.group_rm or args.reward_key:
        raise ValueError("use positive eval concurrency and scaffold-owned scalar rewards")
    for key in (
        "custom_generate_function_path",
        "custom_convert_samples_to_train_data_path",
        "custom_reward_post_process_path",
        "dynamic_sampling_filter_path",
        "rollout_function_path",
    ):
        if getattr(args, key, None):
            raise ValueError(f"{key} is owned by the LOrE backend")
    if args.rollout_top_logprobs_num or args.use_rollout_routing_replay or args.use_rollout_indexer_replay:
        raise ValueError("LOrE adapter exports selected-token probabilities for dense policies")
    if getattr(args, "multi_lora", False) or getattr(args, "lora_rank", 0):
        raise ValueError("LOrE backend supports full-model policy training")

    if args.ref_load is None:
        args.ref_load = args.hf_checkpoint
    cfg = scaffold_config(
        args.mr_scaffold,
        model=args.hf_checkpoint,
        overrides=args.mr_set,
        config_path=args.mr_config,
    )
    ro = cfg.actor_rollout_ref.rollout
    ro.temperature, ro.top_p, ro.top_k = args.rollout_temperature, args.rollout_top_p, args.rollout_top_k
    if args.rollout_max_context_len and cfg.meta_reasoning.train_prompt_len >= args.rollout_max_context_len:
        raise ValueError("train_prompt_len must leave response space in rollout_max_context_len")
    caps = [cfg.meta_reasoning.mr_max_tokens, cfg.meta_reasoning.fa_max_tokens]
    if args.rollout_max_context_len and cfg.meta_reasoning.train_prompt_len + max(caps) > args.rollout_max_context_len:
        raise ValueError("policy context must fit train_prompt_len plus each full role response cap")
    args.mr_scaffold_config = OmegaConf.to_container(cfg, resolve=True)
    args.rollout_max_prompt_len = args.eval_max_prompt_len = None
    args.custom_reward_post_process_path = REWARDS
    args.dynamic_sampling_filter_path = FILTER
    args.disable_rollout_trim_samples = True

    if args.mr_val_spec and not args.mr_train_spec:
        raise ValueError("--mr-val-spec requires --mr-train-spec")
    if args.mr_train_spec:
        if not args.save:
            raise ValueError("--save is required to store the adapted dataset")
        from training.meta_reason_rl.data import build_dataset

        data_dir = Path(args.save) / "mr_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for split, spec in [("train", args.mr_train_spec), ("val", args.mr_val_spec)]:
            if not spec:
                continue
            columns = ["score_type", "source"] if split == "train" else ["score_type"]
            ds = build_dataset(spec, extra_info_columns=columns)
            path = data_dir / f"{split}.parquet"
            ds.to_parquet(str(path))
            if split == "train":
                args.prompt_data = str(path)
            else:
                args.eval_prompt_data = ["validation", str(path)]
        args.input_key, args.label_key, args.metadata_key = "prompt", "reward_model", "extra_info"
    if not args.prompt_data:
        raise ValueError("supply --mr-train-spec or an adapted --prompt-data dataset")


def install_rollout_plugin(args):
    from miles.utils.arguments import FULLY_ASYNC_ROLLOUT_PATH

    if args.rollout_function_path != FULLY_ASYNC_ROLLOUT_PATH:
        raise ValueError("Miles did not select the fully-async rollout lifecycle")
    if args.eval_function_path != args.rollout_function_path:
        raise ValueError("use shared-engine scaffold evaluation")
    args.rollout_function_path = args.eval_function_path = ROLLOUT
    args.rollout_max_prompt_len = args.eval_max_prompt_len = None
    if args.eval_reward_key:
        raise ValueError("scaffold evaluation returns a scalar correctness reward")


def _load_miles_train_async():
    import miles

    script = Path(miles.__file__).resolve().parents[1] / "train_async.py"
    spec = importlib.util.spec_from_file_location("miles_train_async", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    from miles.utils.arguments import parse_args
    from miles.utils.async_utils import with_disposer
    from training.meta_reason_rl.backends.miles.data import validate_datasets

    args = parse_args(add_custom_arguments=add_arguments, preprocess_args=prepare_args)
    install_rollout_plugin(args)
    validate_datasets(args)
    if args.mr_preflight:
        print("LOrE Miles preflight passed.", flush=True)
        return
    os.environ.setdefault("RAY_ADDRESS", "auto")
    train_async = _load_miles_train_async()
    asyncio.run(with_disposer(train_async.train, args))


if __name__ == "__main__":
    main()
