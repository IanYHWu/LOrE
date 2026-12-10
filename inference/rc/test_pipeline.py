import asyncio
import unittest

from inference.rc.pipeline import (
    RCConfig,
    extract_after_think_close,
    extract_post_think,
    run_batch,
    run_problem,
)
from inference.rc.prompts import load_prompt_set


class FakeGenerator:
    def __init__(self):
        self.calls = []

    async def generate(self, user_prompt, *, role, seed):
        self.calls.append((role, seed, user_prompt))
        if role == "summarizer":
            return f"<think>compress</think>\nnotes-{len(self.calls)}"
        return f"<think>solve</think>\nanswer-{len(self.calls)}"


class ScriptedSummaries(FakeGenerator):
    """Summarizer replies are taken in order from a script."""

    def __init__(self, summaries):
        super().__init__()
        self.summaries = list(summaries)

    async def generate(self, user_prompt, *, role, seed):
        if role == "summarizer":
            self.calls.append((role, seed, user_prompt))
            return self.summaries.pop(0)
        return await super().generate(user_prompt, role=role, seed=seed)


def _run_rc(generator, config):
    return asyncio.run(
        run_problem(
            generator,
            problem="Prove P.",
            problem_id="p1",
            sample_idx=0,
            prompts=load_prompt_set("base"),
            config=config,
        )
    )


class RCPipelineTests(unittest.TestCase):
    def test_post_think_parser_accepts_plain_and_rejects_unclosed(self):
        self.assertEqual(extract_post_think("plain answer"), "plain answer")
        self.assertEqual(extract_post_think("<think>x</think> final <|im_end|>"), "final")
        self.assertIsNone(extract_post_think("<think>unfinished"))
        self.assertIsNone(extract_post_think("  "))

    def test_after_think_close_never_returns_thinking(self):
        self.assertEqual(extract_after_think_close("<think>cot</think>\nnotes"), "notes")
        self.assertIsNone(extract_after_think_close("plain notes, no think"))
        self.assertIsNone(extract_after_think_close("<think>cot never closed"))
        self.assertIsNone(extract_after_think_close("<think>cot</think>  "))

    def test_trained_prompts_match_role_specific_empty_cache_text(self):
        prompts = load_prompt_set("trained")
        reasoning = prompts.render_reasoning(
            problem="P", cache="", round_number=1, total_rounds=8
        )
        summary = prompts.render_summary(
            problem="P", cache="", reasoning="R", round_number=1, total_rounds=8
        )
        self.assertIn("(empty — solve from scratch)", reasoning)
        self.assertIn("(empty)", summary)
        self.assertNotIn("(empty — solve from scratch)", summary)

    def test_rc_single_branch_propagates_summary_and_skips_final_summary(self):
        generator = FakeGenerator()
        result = _run_rc(generator, RCConfig(rounds=3, seed=9))
        self.assertEqual(
            [role for role, _seed, _prompt in generator.calls],
            ["actor", "summarizer", "actor", "summarizer", "actor"],
        )
        self.assertEqual(result.termination_reason, "completed")
        self.assertEqual(result.rounds_completed, 3)
        self.assertEqual(result.steps[0].cache_before, "")
        self.assertEqual(result.steps[0].summary, "notes-2")
        self.assertEqual(result.steps[1].cache_before, "notes-2")
        self.assertIn("notes-2", result.steps[1].reasoning_prompt)
        self.assertIsNone(result.steps[-1].summary_prompt)
        self.assertEqual(result.final_answer, "answer-5")

    def test_thinking_summary_retries_once_with_fresh_seed_then_succeeds(self):
        generator = ScriptedSummaries(["<think>ran out", "<think>ok</think>\nnotes"])
        config = RCConfig(rounds=2, summary_require_think_close=True, summary_attempts=2)
        result = _run_rc(generator, config)
        seeds = [seed for role, seed, _ in generator.calls if role == "summarizer"]
        self.assertEqual(len(seeds), 2)
        self.assertNotEqual(seeds[0], seeds[1])
        self.assertEqual(result.termination_reason, "completed")
        self.assertEqual(result.steps[0].summary, "notes")
        self.assertEqual(result.steps[0].summary_failed_raws, ["<think>ran out"])
        self.assertEqual(result.steps[1].cache_before, "notes")

    def test_thinking_summary_aborts_after_all_attempts_fail(self):
        generator = ScriptedSummaries(["<think>a", "plain text without close"])
        config = RCConfig(rounds=3, summary_require_think_close=True, summary_attempts=2)
        result = _run_rc(generator, config)
        self.assertEqual(result.termination_reason, "invalid_summary")
        self.assertEqual(result.rounds_completed, 1)
        self.assertIsNone(result.steps[0].summary)
        self.assertEqual(result.steps[0].summary_failed_raws, ["<think>a"])
        self.assertEqual(result.steps[0].summary_raw, "plain text without close")

    def test_rc_batch_resume_is_per_sample(self):
        async def collect():
            return [
                result
                async for result in run_batch(
                    FakeGenerator(),
                    [{"id": "p", "problem": "P"}],
                    prompts=load_prompt_set("trained"),
                    config=RCConfig(rounds=1),
                    n_samples_per_problem=2,
                    completed={("p", 0)},
                )
            ]

        results = asyncio.run(collect())
        self.assertEqual(
            [(result.problem_id, result.sample_idx) for result in results], [("p", 1)]
        )


if __name__ == "__main__":
    unittest.main()
