"""Prepare standardized JSONL evaluation inputs for the 5 paper benchmarks:
  1. TCSBench (`tcsbench`)
  2. ArxivMath-0626 (`arxivmath`)
  3. IMO-ProofBench (`imo_proofbench`)
  4. FrontierScience Olympiad (`frontierscience_olympiad`)
  5. HLE-Diamond (`hle_diamond`, text-only reasoning partition, n=347)

Each prepared JSONL record contains at least `problem_id` and `problem`, plus
benchmark-specific gold metadata (`gold_answer`, `rubric`, `reference_answer`,
etc.) required by the corresponding judge in `inference/judges/`.

Note on FrontierScience Olympiad:
  The original questions include a trailing "write your final answer ... FINAL ANSWER"
  instruction. Pass `--strip-fs-suffix` when preparing inputs for LOrE inference so
  the instruction does not interfere with executor `<summary>` formatting (keep it
  for direct CoT baselines).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset

FS_FINAL_ANSWER_SUFFIX_RE = re.compile(
    r"\n*\s*(?:Think step by step.*?FINAL ANSWER:?.*|Please write your final answer.*?FINAL ANSWER:?.*)$",
    re.IGNORECASE | re.DOTALL,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} problems -> {path}")


def prepare_tcsbench(out_path: Path, hf_repo: str, split: str = "test") -> None:
    ds = load_dataset(hf_repo, split=split)
    rows = []
    for idx, item in enumerate(ds):
        pid = str(item.get("problem_id") or item.get("id") or f"tcsbench:{idx}")
        rows.append(
            {
                "problem_id": pid,
                "problem": str(item["problem"]),
                "rubric": item.get("rubric", ""),
                "reference_answer": item.get("answer", item.get("reference_answer", "")),
            }
        )
    _write_jsonl(out_path, rows)


def prepare_arxivmath(out_path: Path, hf_repo: str = "MathArena/arxivmath-0626", split: str = "train") -> None:
    ds = load_dataset(hf_repo, split=split)
    rows = []
    for idx, item in enumerate(ds):
        pid = str(item.get("problem_idx") if item.get("problem_idx") is not None else idx)
        rows.append(
            {
                "problem_id": pid,
                "problem": str(item["problem"]),
                "gold_answer": str(item["answer"]),
            }
        )
    _write_jsonl(out_path, rows)


def prepare_imo_proofbench(out_path: Path, hf_repo: str, split: str = "train") -> None:
    ds = load_dataset(hf_repo, split=split)
    rows = []
    for idx, item in enumerate(ds):
        pid = str(item.get("Problem ID") or item.get("problem_id") or item.get("id") or f"imo:{idx}")
        rows.append(
            {
                "problem_id": pid,
                "problem": str(item.get("Problem") or item["problem"]),
                "reference_answer": str(item.get("Solution") or item.get("solution") or ""),
                "rubric": str(item.get("Grading_guidelines") or item.get("rubric") or ""),
            }
        )
    _write_jsonl(out_path, rows)


def prepare_frontierscience_olympiad(
    out_path: Path,
    hf_repo: str = "IanYHWu/rc",
    split: str = "frontierscience_olympiad",
    strip_suffix: bool = False,
) -> None:
    ds = load_dataset(hf_repo, split=split)
    rows = []
    for idx, item in enumerate(ds):
        pid = str(item.get("problem_id") or item.get("id") or f"fs_olympiad:{idx}")
        prob = str(item["problem"])
        if strip_suffix:
            prob = FS_FINAL_ANSWER_SUFFIX_RE.sub("", prob).strip()
        rows.append(
            {
                "problem_id": pid,
                "problem": prob,
                "gold_answer": str(item.get("answer") or item.get("gold_answer") or ""),
            }
        )
    _write_jsonl(out_path, rows)


def prepare_hle_diamond(out_path: Path, hf_repo: str, split: str = "test") -> None:
    """Prepare the text-only reasoning partition of HLE-Diamond (excluding image & knowledge questions)."""
    ds = load_dataset(hf_repo, split=split)
    rows = []
    for idx, item in enumerate(ds):
        if item.get("image") or item.get("image_preview"):
            continue
        category_type = str(item.get("question_type") or item.get("knowledge_or_reasoning") or "").strip().lower()
        if category_type == "knowledge":
            continue
        pid = str(item.get("id") or item.get("problem_id") or f"hle:{idx}")
        rows.append(
            {
                "problem_id": pid,
                "problem": str(item.get("question") or item["problem"]),
                "gold_answer": str(item.get("answer") or item.get("gold_answer") or ""),
                "category": str(item.get("category") or ""),
                "raw_subject": str(item.get("raw_subject") or ""),
            }
        )
    _write_jsonl(out_path, rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--benchmark",
        required=True,
        choices=("tcsbench", "arxivmath", "imo_proofbench", "frontierscience_olympiad", "hle_diamond"),
    )
    ap.add_argument("--out", required=True, help="Output JSONL path.")
    ap.add_argument("--hf-repo", default=None, help="Hugging Face dataset repository ID.")
    ap.add_argument("--split", default=None, help="Dataset split override.")
    ap.add_argument(
        "--strip-fs-suffix",
        action="store_true",
        default=False,
        help="Strip the trailing FINAL ANSWER instruction from FrontierScience Olympiad problems (recommended for LOrE).",
    )
    args = ap.parse_args()
    out = Path(args.out)

    if args.benchmark == "tcsbench":
        prepare_tcsbench(out, hf_repo=args.hf_repo or "HerrHruby/TCSBench-2026", split=args.split or "test")
    elif args.benchmark == "arxivmath":
        prepare_arxivmath(out, hf_repo=args.hf_repo or "MathArena/arxivmath-0626", split=args.split or "train")
    elif args.benchmark == "imo_proofbench":
        if not args.hf_repo:
            ap.error("--hf-repo is required for imo_proofbench")
        prepare_imo_proofbench(out, args.hf_repo, split=args.split or "train")
    elif args.benchmark == "frontierscience_olympiad":
        prepare_frontierscience_olympiad(
            out,
            hf_repo=args.hf_repo or "IanYHWu/rc",
            split=args.split or "frontierscience_olympiad",
            strip_suffix=args.strip_fs_suffix,
        )
    elif args.benchmark == "hle_diamond":
        if not args.hf_repo:
            ap.error("--hf-repo is required for hle_diamond (e.g. cais/hle or the HLE-Diamond dataset)")
        prepare_hle_diamond(out, args.hf_repo, split=args.split or "test")


if __name__ == "__main__":
    main()
