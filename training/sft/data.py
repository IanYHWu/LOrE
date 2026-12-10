"""LOrE SFT data source and assistant-only loss masking for Miles.

Supports either a directory containing `train-*.parquet` shards (or a single
`.parquet` / `.jsonl` file) where each row has a `messages` field with
`[{"role": "user", ...}, {"role": "assistant", ...}]`.
"""
from __future__ import annotations

import json
from pathlib import Path

from miles.rollout.data_source import RolloutDataSource
from miles.utils.data import Dataset
from miles.utils.mask_utils import MultiTurnLossMaskGenerator
from miles.utils.processing_utils import load_tokenizer

DEFAULT_MAX_SEQ_LEN = 65536


class EpochDataSource(RolloutDataSource):
    """Shard loading, deterministic per-epoch shuffling, drop-last batches, and cursor saves."""

    def __init__(self, args):
        self.args = args
        self.epoch_id = self.sample_group_index = self.sample_index = self.sample_offset = 0
        self.metadata = {}
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        root = Path(args.prompt_data)
        if root.is_dir():
            paths = sorted(root.glob("train-*.parquet"))
            if not paths and (root / "train.parquet").is_file():
                paths = [root / "train.parquet"]
            if not paths:
                paths = sorted(
                    p for p in root.glob("*.parquet")
                    if not p.name.startswith(("val", "validation"))
                )
            if not paths:
                paths = sorted(root.glob("train-*.jsonl"))
            if not paths and (root / "train.jsonl").is_file():
                paths = [root / "train.jsonl"]
            if not paths:
                paths = sorted(
                    p for p in root.glob("*.jsonl")
                    if not p.name.startswith(("val", "validation"))
                )
        elif root.is_file():
            paths = [root]
        else:
            raise ValueError(f"Training data path does not exist: {root}")
        if not paths:
            raise ValueError(f"No training shards found in {root}")

        self.dataset = None
        for path in paths:
            shard = Dataset(
                str(path),
                tokenizer=tokenizer,
                processor=None,
                max_length=None,
                prompt_key="messages",
                seed=args.rollout_seed,
            )
            if self.dataset is None:
                self.dataset = shard
            else:
                self.dataset.origin_samples.extend(shard.origin_samples)

        manifest = root / "split_manifest.json" if root.is_dir() else None
        if manifest and manifest.is_file():
            expected = json.loads(manifest.read_text()).get("train_rows")
            if expected is not None and len(self.dataset) != expected:
                raise ValueError(f"Expected {expected} training rows, found {len(self.dataset)}")
        if args.rollout_shuffle:
            self.dataset.shuffle(0)

    def get_samples(self, num_samples):
        if num_samples != self.args.rollout_batch_size:
            raise ValueError("SFT data source requires complete batches")
        if self.sample_offset + num_samples > len(self.dataset):
            self.epoch_id += 1
            self.sample_offset = 0
            if self.args.rollout_shuffle:
                self.dataset.shuffle(self.epoch_id)
        return super().get_samples(num_samples)


_TOKENIZER = None
_MASK = None


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    global _TOKENIZER, _MASK
    if _TOKENIZER is None:
        _TOKENIZER = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        _MASK = MultiTurnLossMaskGenerator(_TOKENIZER, tokenizer_type="qwen3")
    max_seq_len = int(getattr(args, "seq_length", DEFAULT_MAX_SEQ_LEN) or DEFAULT_MAX_SEQ_LEN)
    groups = data_buffer.get_samples(args.rollout_batch_size)
    for (sample,) in groups:
        if [m["role"] for m in sample.prompt] != ["user", "assistant"]:
            raise ValueError("SFT rows must contain exactly [user, assistant] messages")
        tokens, mask = _MASK.get_loss_mask(sample.prompt)
        tokens, mask = tokens[:max_seq_len], mask[:max_seq_len]
        length = _MASK.get_response_lengths([mask])[0]
        if not length:
            raise ValueError("SFT row has no supervised assistant tokens")
        sample.tokens = tokens
        sample.response_length = length
        sample.loss_mask = mask[-length:]
        sample.reward = 0
    return groups
