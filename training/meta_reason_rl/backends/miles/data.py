"""Validate problem/judge metadata before creating training workers."""
from __future__ import annotations

from miles.utils.data import read_file
from training.meta_reason_rl.flat_rollout import _problem_from_raw_prompt
from training.meta_reason_rl.judges import BINARY, normalize_score_type


def validate_dataset(path, *, input_key, label_key, metadata_key, default_score_type="rubric"):
    count = 0
    for count, row in enumerate(read_file(path), 1):
        prompt = row.get(input_key)
        if isinstance(prompt, str):
            problem = prompt
        elif isinstance(prompt, list) and len(prompt) == 1 and prompt[0].get("role") == "user":
            problem = _problem_from_raw_prompt(prompt)
        else:
            raise ValueError(f"{path} row {count}: expected a raw problem or one user message")
        info = row.get(metadata_key) or {}
        label = row.get(label_key)
        rubric = label.get("ground_truth") if isinstance(label, dict) else label
        score_type, recognized = normalize_score_type(info.get("score_type"), default_score_type)
        if not problem.strip() or not recognized:
            raise ValueError(f"{path} row {count}: empty problem or unknown score_type")
        if score_type == BINARY:
            if not str(info.get("reference_answer") or "").strip():
                raise ValueError(f"{path} row {count}: binary problem without a reference answer")
        elif not str(rubric or "").strip():
            raise ValueError(f"{path} row {count}: rubric problem without a rubric")
    if not count:
        raise ValueError(f"{path}: dataset is empty")
    return count


def validate_datasets(args):
    default_score_type = args.mr_scaffold_config["meta_reasoning"].get("default_score_type", "rubric")
    validate_dataset(
        args.prompt_data,
        input_key=args.input_key,
        label_key=args.label_key,
        metadata_key=args.metadata_key,
        default_score_type=default_score_type,
    )
    for dataset in args.eval_datasets:
        if dataset.custom_generate_function_path:
            raise ValueError("per-dataset generation overrides bypass the LOrE evaluation scaffold")
        validate_dataset(
            dataset.path,
            input_key=dataset.input_key,
            label_key=dataset.label_key,
            metadata_key=dataset.metadata_key,
            default_score_type=default_score_type,
        )
