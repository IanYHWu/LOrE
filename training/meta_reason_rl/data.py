"""Unified dataset loader: HuggingFace hub id *or* local parquet/jsonl.

Source row schema (assumed; adapt at load time if your dataset names
columns differently — see ``DEFAULT_COLUMN_MAP``):

  {
    "problem": "<str>",
    "rubric":  "<str>",                  # always present
    "reference_answer": "<str>" | None,  # optional
    ...other fields ignored...
  }

Verl row schema (what we emit, consumed by ``RLHFDataset`` +
``LLMJudgeRewardManager`` downstream):

  {
    "prompt": [{"role": "user", "content": <problem>}],
    "data_source": <hf_id_or_filename>,
    "reward_model": {"ground_truth": <rubric>, "style": "rule"},
    "extra_info": {"reference_answer": <ref?>, "index": <row_idx>},
  }
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# Default mapping of source columns → our canonical names. Override by
# passing ``column_map`` to ``build_dataset``.
DEFAULT_COLUMN_MAP: dict[str, str] = {
    "problem": "problem",
    "rubric": "rubric",
    "reference_answer": "reference_answer",
}


def _is_local_path(spec: str) -> bool:
    """Heuristic: does ``spec`` look like a local file/directory path?

    HF dataset ids are of the form "user/name" with no leading "/" and no
    file extension. Anything that exists on disk or has an extension we
    recognize is treated as local.
    """
    if spec.startswith("/") or spec.startswith("./") or spec.startswith("../"):
        return True
    if os.path.exists(spec):
        return True
    ext = Path(spec).suffix.lower()
    return ext in {".parquet", ".jsonl", ".json", ".csv", ".arrow"}


def _local_load(spec: str, split: str | None):
    """Load a local file via the ``datasets`` library."""
    from datasets import load_dataset

    ext = Path(spec).suffix.lower()
    if ext == ".parquet":
        ds = load_dataset("parquet", data_files=spec, split="train")
    elif ext in {".jsonl", ".json"}:
        ds = load_dataset("json", data_files=spec, split="train")
    elif ext == ".csv":
        ds = load_dataset("csv", data_files=spec, split="train")
    elif ext == ".arrow":
        from datasets import Dataset

        ds = Dataset.from_file(spec)
    else:
        # Assume it's a directory of parquet shards or similar.
        ds = load_dataset(spec, split=split or "train")
    return ds


def _hf_load(spec: str, split: str | None):
    """Load an HF dataset.

    Spec may include an optional config name: ``repo_id:config_name``.
    Useful for datasets like ``AI-Math-TCS/tcs_dataset_v2`` whose configs
    correspond to per-year subsets.
    """
    from datasets import load_dataset

    if ":" in spec:
        repo_id, config_name = spec.split(":", 1)
    else:
        repo_id, config_name = spec, None
    return load_dataset(repo_id, config_name, split=split or "train")


def _adapt_row(row: dict[str, Any], idx: int, data_source: str,
               column_map: dict[str, str],
               extra_info_columns: tuple[str, ...] = ()) -> dict[str, Any]:
    problem = row.get(column_map["problem"])
    rubric = row.get(column_map["rubric"])
    reference = row.get(column_map["reference_answer"])
    if reference is None and column_map["reference_answer"] == "reference_answer":
        reference = row.get("ref_answer")
    if problem is None:
        raise KeyError(
            f"Row {idx} missing '{column_map['problem']}' (source column for 'problem'). "
            f"Available keys: {list(row.keys())}"
        )
    if rubric is None:
        raise KeyError(
            f"Row {idx} missing '{column_map['rubric']}' (rubric is required per spec). "
            f"Available keys: {list(row.keys())}"
        )
    extra_info = {
        "reference_answer": str(reference) if reference is not None else "",
        "index": idx,
    }
    # Carry a `details` provenance struct (e.g. MR_rl_v1) into extra_info if present.
    details = row.get("details")
    if isinstance(details, dict):
        extra_info["details"] = {k: ("" if v is None else str(v)) for k, v in details.items()}
    # Plain source columns the rollout manager routes on (e.g. MR_rl_v5's
    # `score_type` / `source`). Required once named: a silently absent routing
    # column would send every problem down the default path.
    for column in extra_info_columns:
        if column in ("reference_answer", "index", "details"):
            raise ValueError(f"extra_info column {column!r} collides with a reserved key")
        if column not in row:
            raise KeyError(
                f"Row {idx} missing extra_info column '{column}'. "
                f"Available keys: {list(row.keys())}"
            )
        extra_info[column] = "" if row[column] is None else str(row[column])
    return {
        "prompt": [{"role": "user", "content": str(problem)}],
        "data_source": data_source,
        "reward_model": {"ground_truth": str(rubric), "style": "rule"},
        "extra_info": extra_info,
    }


def build_dataset(
    spec: str,
    split: str | None = None,
    *,
    column_map: dict[str, str] | None = None,
    limit: int | None = None,
    extra_info_columns: tuple[str, ...] | list[str] | None = None,
):
    """Load + adapt a dataset for verl GRPO training.

    Args:
        spec: HF dataset id (e.g. ``AI-Math-TCS/tcs_dataset_v2``) **or** a
              local file path (parquet / jsonl / csv) **or** a local
              directory of dataset shards.
        split: Optional split name. HF datasets default to ``train``;
              local files always live under ``train``.
        column_map: Override the source column names (defaults map
              ``problem``/``rubric``/``reference_answer`` to themselves).
        limit: Optional row cap, useful for smoke tests.
        extra_info_columns: Source columns copied verbatim (as strings) into
              ``extra_info`` for the rollout manager, e.g. ``score_type``.

    Returns:
        A ``datasets.Dataset`` with verl-format rows.
    """
    cmap = {**DEFAULT_COLUMN_MAP, **(column_map or {})}
    extra_columns = tuple(extra_info_columns or ())

    if _is_local_path(spec):
        logger.info(f"[data] loading local dataset: {spec}")
        raw = _local_load(spec, split)
        data_source = Path(spec).stem
    else:
        logger.info(f"[data] loading HF dataset: {spec} (split={split or 'train'})")
        raw = _hf_load(spec, split)
        data_source = spec

    if limit is not None and limit > 0:
        raw = raw.select(range(min(limit, len(raw))))

    indices = list(range(len(raw)))
    adapted = raw.map(
        lambda row, idx: _adapt_row(row, idx, data_source, cmap, extra_columns),
        with_indices=True,
        remove_columns=raw.column_names,  # drop source columns; keep only adapted ones
        desc="adapting rows",
    )
    return adapted


def materialize_to_parquet(dataset, out_path: str) -> str:
    """Write the adapted dataset to a parquet file consumable by verl.

    ``RLHFDataset`` reads parquet directly via ``data.train_files``, so
    materializing once per run is the simplest integration point.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(out))
    return str(out)
