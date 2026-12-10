# RSA inference

This package implements recursive self-aggregation with one shared
`AsyncVLLM` model. Round one submits `N` independent solutions. Every later
slot samples `K` distinct parents from the previous population and submits the
paper-style aggregation prompt. There is no judge-based filtering or parent
selection among candidates that have an eligible parent payload.

All slots in a round and all active problems are scheduled concurrently. Each
generation receives a distinct deterministic seed, including the identical
round-one prompts. Both propagation policies are supported. `--parent-text
full` is the canonical training-compatible mode and propagates complete traces,
including visible thinking. `--parent-text public` propagates only the answer
after an actual `</think>` close; tagless and capped responses are ineligible as
parents. Public parents longer than 16,384 tokens are also ineligible by default
(configure with `--public-parent-max-tokens`; they are never truncated). If
fewer than `K` eligible parents remain, the trajectory terminates as
`insufficient_valid_parents`. Full raw responses are preserved in either mode.
With `--final-aggregation`, all eligible candidates in the last population are
collapsed by one additional model call into the single answer used for grading.
This readout is separate from the configured recursive round count and does not
apply the transition subset size `K`.

```bash
python -m inference.rsa.run \
  --model /path/to/checkpoint \
  --problems /path/to/problems.jsonl \
  --out /path/to/rsa-results.jsonl \
  --tp 1 --dp 8 --population-size 8 --subset-size 4 --rounds 4 \
  --parent-text public --public-parent-max-tokens 16384 \
  --final-aggregation --resume
```

For the training-compatible algorithm, use `--parent-text full`; the public
mode shown above is an evaluation policy that excludes responses without an
actual `</think>` boundary and responses above the configured public-token
cap. `--allow-fewer-parents` permits a transition with fewer than `K` surviving
public parents. It never permits a transition with zero parents.

Without `--final-aggregation`, all final-population candidates are preserved
and slot 0 is exposed as the single compatibility answer; this is a fixed
choice, not quality-based selection. With it, one extra aggregation call reads
all eligible final candidates and supplies the answer for grading.

Use `--n-samples-per-problem`, `--max-trajectories`, `--max-concurrency`, and
`--resume` as in RC. The local path uses one continuously batched `AsyncVLLM`
engine; `--endpoint` can target one already-running OpenAI-compatible server.
