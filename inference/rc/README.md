# RC inference

This package runs one-branch Reasoning Cache inference with a single shared
`AsyncVLLM` instance.  Actor and summarizer calls use the same checkpoint and
are submitted to vLLM's continuous-batching scheduler alongside calls from all
other active problems.

Two prompt sets are available:

- `trained`: the exact RC actor and summarizer prompts used by the Reasoning
  Cache training implementation.
- `base`: equivalent sequential-reasoning language without unexplained RC/cache
  terminology.

Each input is a JSONL row with a non-empty `problem`; `id`, `row_id`, or
`problem_id` is preserved when present.  Outputs contain every raw prompt,
response, parsed answer, and propagated summary.  By default the final actor
response is not summarized because no later round consumes it.

```bash
python -m inference.rc.run \
  --model /path/to/checkpoint \
  --prompt-set trained \
  --problems /path/to/problems.jsonl \
  --out /path/to/rc-results.jsonl \
  --tp 1 --dp 8 --rounds 4 --resume
```

`--prompt-set base` selects the base-model prompts. Actor thinking follows the
tokenizer default; summary thinking is disabled by default, matching the
training setup. Both can be changed explicitly. The production 8-step setup,
for example, adds `--rounds 8 --actor-max-tokens 65536
--summary-max-tokens 4096 --actor-top-p 0.95 --summary-top-p 0.95`; choose a
`--max-model-len` large enough for the rendered prompt plus completion.

Use `--n-samples-per-problem` for independent trajectories and
`--max-trajectories` to bound the number of complete trajectories in flight.
`--max-concurrency` separately bounds individual model calls. `--resume` skips
already-written `(problem_id, sample_idx)` pairs and repairs only a malformed
final JSONL fragment.

The default local path uses one `AsyncVLLM` instance, so all actor and
summarizer calls share continuous batching. `--tp` and `--dp` set its tensor
and data parallelism. `--endpoint` instead targets an already-running
OpenAI-compatible server; use `--endpoint-thinking-kwarg enable_thinking` for
Qwen chat templates and `thinking` for templates using that key.
