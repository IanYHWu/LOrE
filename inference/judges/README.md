# Evaluation Judges and Prompts

All evaluation judges are harness-agnostic: they consume the standard rollout JSONL schema (`finals[depth].final_raw`) produced by `inference.lore`, `inference.rc`, `inference.rsa`, and `inference.cot`, grading only the public text after the closing `</think>` tag. Missing `</think>` is scored 0 / incorrect without calling an API.

## Benchmark Judge Table (Appendix O, Table 15)

| Benchmark | Judge Script | Prompt File | Default Judge Model (Effort) | Scoring |
|---|---|---|---|---|
| **TCSBench** | `inference.judges.judge_tcsbench` | [`prompts/tcsbench_rubric_prompt.txt`](prompts/tcsbench_rubric_prompt.txt) | `gpt-5.6-luna` (`high`) | Rubric (0–7) |
| **IMO-ProofBench** | `inference.judges.judge_imo_gemini` | [`prompts/imo_proofbench_prompt.txt`](prompts/imo_proofbench_prompt.txt) | `gemini-3.1-pro-preview` (`high`) | Rubric (0/1/6/7) |
| **ArxivMath** | `inference.judges.judge_extracted_answer` | [`prompts/answer_recovery_prompt.txt`](prompts/answer_recovery_prompt.txt), [`prompts/extracted_answer_judge_prompt.txt`](prompts/extracted_answer_judge_prompt.txt) | `gpt-5.6-luna` (`medium`) | Binary final answer |
| **FrontierScience Olympiad** | `inference.judges.judge_binary --kind fs` | [`prompts/fs_olympiad_judge_prompt.txt`](prompts/fs_olympiad_judge_prompt.txt) | `gpt-5.6-luna` (`medium`) | Binary (`VERDICT:`) |
| **HLE-Diamond** | `inference.judges.judge_hle` | [`prompts/hle_judge_prompt.txt`](prompts/hle_judge_prompt.txt) | `gpt-5.6-luna` (`medium`) | Binary final answer |

For IMO-ProofBench judge calibration with OpenAI models (Appendix L), use `inference.judges.judge_imo_openai`.

## Example Commands

```bash
# TCSBench (rubric 0-7; grades all depths in finals automatically)
OPENAI_API_KEY=... python -m inference.judges.judge_tcsbench \
    --traj-jsonl outputs/lore_tcsbench.jsonl \
    --problems data/tcsbench.jsonl \
    --out outputs/lore_tcsbench.judged.jsonl \
    --model gpt-5.6-luna --reasoning-effort high --concurrency 16

# IMO-ProofBench (official rubric 0/1/6/7 via Gemini)
GEMINI_API_KEY=... python -m inference.judges.judge_imo_gemini \
    --traj outputs/lore_imo.jsonl \
    --problems data/imo_proofbench.jsonl \
    --out outputs/lore_imo.judged.jsonl \
    --model gemini-3.1-pro-preview --thinking-level high --concurrency 8 --resume

# ArxivMath (last-box extraction + reference-blind recovery + equivalence)
OPENAI_API_KEY=... python -m inference.judges.judge_extracted_answer \
    --traj outputs/lore_arxivmath.jsonl \
    --problems data/arxivmath.jsonl \
    --out outputs/lore_arxivmath.judged.jsonl \
    --model gpt-5.6-luna --effort medium --concurrency 16

# FrontierScience Olympiad
OPENAI_API_KEY=... python -m inference.judges.judge_binary --kind fs \
    --fs-prompt-file inference/judges/prompts/fs_olympiad_judge_prompt.txt \
    --traj outputs/lore_fs_olympiad.jsonl \
    --problems data/fs_olympiad.jsonl \
    --out outputs/lore_fs_olympiad.judged.jsonl \
    --model gpt-5.6-luna --effort medium

# HLE-Diamond
OPENAI_API_KEY=... python -m inference.judges.judge_hle \
    --traj outputs/lore_hle.jsonl \
    --problems data/hle_diamond.jsonl \
    --out outputs/lore_hle.judged.jsonl \
    --model gpt-5.6-luna --effort medium --concurrency 16
```

`judge_tcsbench` automatically grades every depth present in `finals`; pass `--all-depths` to `judge_imo_gemini`, `judge_imo_openai`, or `judge_extracted_answer` when grading multi-depth outputs from `inference.lore.force_fa_depths`.
