import asyncio
import unittest

from inference.rsa.pipeline import (
    RSAConfig,
    render_aggregation_prompt,
    run_problem,
    sample_parent_indices,
)


class FakeGenerator:
    def __init__(self):
        self.calls = []

    async def generate(self, user_prompt, *, role, seed):
        self.calls.append((role, seed, user_prompt))
        return f"<think>trace-{seed}</think>\nanswer-{seed}"

    async def count_tokens(self, text, *, role="actor"):
        return len(text.split())


class SequenceGenerator:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    async def generate(self, user_prompt, *, role, seed):
        self.calls.append((role, seed, user_prompt))
        return next(self.responses)

    async def count_tokens(self, text, *, role="actor"):
        return len(text.split())


def _run_rsa(generator, config):
    return asyncio.run(
        run_problem(
            generator,
            problem="Solve P.",
            problem_id="p1",
            sample_idx=0,
            config=config,
        )
    )


class RSAPipelineTests(unittest.TestCase):
    def test_parent_sampling_is_distinct_and_deterministic(self):
        first = sample_parent_indices(8, 4, 1, "problem", 2, 3)
        second = sample_parent_indices(8, 4, 1, "problem", 2, 3)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual(len(set(first)), 4)
        self.assertTrue(all(0 <= index < 8 for index in first))

    def test_aggregation_prompt_preserves_complete_candidate_traces(self):
        prompt = render_aggregation_prompt(
            "P", ["<think>a</think> A", "<think>b</think> B"]
        )
        self.assertIn("---- Solution 1 ----\n<think>a</think> A", prompt)
        self.assertIn("---- Solution 2 ----\n<think>b</think> B", prompt)
        self.assertIn("Problem:\nP", prompt)

    def test_rsa_builds_full_populations_with_unique_generation_seeds(self):
        generator = FakeGenerator()
        result = _run_rsa(
            generator,
            RSAConfig(population_size=4, subset_size=2, rounds=3, seed=7),
        )
        self.assertEqual(result.termination_reason, "completed")
        self.assertEqual(result.rounds_completed, 3)
        self.assertEqual([len(p) for p in result.populations], [4, 4, 4])
        self.assertEqual(len(generator.calls), 12)
        self.assertEqual(len({seed for _r, seed, _p in generator.calls[:4]}), 4)
        self.assertTrue(all(not c.parent_indices for c in result.populations[0]))
        self.assertTrue(
            all(
                len(c.parent_indices) == len(set(c.parent_indices)) == 2
                for pop in result.populations[1:]
                for c in pop
            )
        )
        self.assertIn("<think>trace-", result.populations[1][0].prompt)
        self.assertEqual(result.selected_final_index, 0)
        self.assertEqual(result.final_raw, result.populations[-1][0].raw)
        self.assertEqual(result.parent_text, "full")

    def test_public_parent_mode_excludes_thinking_from_aggregation_prompt(self):
        generator = FakeGenerator()
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=2,
                subset_size=2,
                rounds=2,
                seed=7,
                parent_text="public",
            ),
        )
        aggregation_prompts = [prompt for _r, _s, prompt in generator.calls[2:]]
        self.assertEqual(result.termination_reason, "completed")
        self.assertEqual(result.parent_text, "public")
        self.assertTrue(all("answer-" in prompt for prompt in aggregation_prompts))
        self.assertTrue(all("<think>" not in prompt for prompt in aggregation_prompts))

    def test_public_parent_mode_skips_capped_and_tagless_candidates(self):
        generator = SequenceGenerator(
            [
                "<think>capped",
                "tagless answer must not propagate",
                "<think>b</think>\nanswer-b",
                "<think>c</think>\nanswer-c",
                "<think>d</think>\nanswer-d",
                "<think>e</think>\nanswer-e",
                "<think>f</think>\nanswer-f",
                "<think>g</think>\nanswer-g",
            ]
        )
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=4,
                subset_size=2,
                rounds=2,
                seed=7,
                parent_text="public",
            ),
        )
        self.assertEqual(result.termination_reason, "completed")
        self.assertIsNone(result.populations[0][0].answer)
        self.assertIsNone(result.populations[0][1].answer)
        self.assertTrue(
            all(set(c.parent_indices) == {2, 3} for c in result.populations[1])
        )
        self.assertTrue(
            all(
                "capped" not in c.prompt and "tagless answer" not in c.prompt
                for c in result.populations[1]
            )
        )

    def test_public_parent_mode_excludes_overlength_answers_without_truncating(self):
        overlength = "one two three four five"
        generator = SequenceGenerator(
            [
                f"<think>a</think>\n{overlength}",
                "<think>b</think>\nanswer-b",
                "<think>c</think>\nanswer-c",
                "<think>d</think>\nanswer-d",
                "<think>e</think>\nanswer-e",
                "<think>f</think>\nanswer-f",
            ]
        )
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=3,
                subset_size=2,
                rounds=2,
                parent_text="public",
                public_parent_max_tokens=4,
            ),
        )
        self.assertEqual(result.termination_reason, "completed")
        self.assertEqual(result.populations[0][0].answer, overlength)
        self.assertEqual(result.populations[0][0].answer_tokens, 5)
        self.assertTrue(
            all(set(c.parent_indices) == {1, 2} for c in result.populations[1])
        )
        self.assertTrue(
            all(overlength not in c.prompt for c in result.populations[1])
        )

    def test_public_parent_mode_stops_when_too_few_public_candidates(self):
        generator = SequenceGenerator(
            ["<think>capped-a", "<think>b</think>\nanswer-b", "<think>capped-c"]
        )
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=3,
                subset_size=2,
                rounds=2,
                parent_text="public",
            ),
        )
        self.assertEqual(result.termination_reason, "insufficient_valid_parents")
        self.assertEqual(result.rounds_completed, 1)
        self.assertEqual(len(generator.calls), 3)

    def test_public_parent_mode_can_aggregate_all_surviving_candidates(self):
        generator = SequenceGenerator(
            [
                "<think>capped-a",
                "<think>b</think>\nanswer-b",
                "<think>capped-c",
                "<think>d</think>\nanswer-d",
                "<think>e</think>\nanswer-e",
                "<think>f</think>\nanswer-f",
            ]
        )
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=3,
                subset_size=2,
                rounds=2,
                parent_text="public",
                allow_fewer_parents=True,
            ),
        )
        self.assertEqual(result.termination_reason, "completed")
        self.assertTrue(result.allow_fewer_parents)
        self.assertEqual(result.rounds_completed, 2)
        self.assertTrue(
            all(c.parent_indices == [1] for c in result.populations[1])
        )
        self.assertTrue(
            all("answer-b" in c.prompt for c in result.populations[1])
        )

    def test_capped_selected_final_is_not_marked_completed(self):
        generator = SequenceGenerator(["<think>capped", "<think>b</think>\nanswer-b"])
        result = _run_rsa(
            generator, RSAConfig(population_size=2, subset_size=1, rounds=1)
        )
        self.assertEqual(result.termination_reason, "no_final_answer")
        self.assertEqual(result.final_raw, "<think>capped")
        self.assertIsNone(result.final_answer)

    def test_final_aggregation_collapses_all_public_finalists(self):
        generator = FakeGenerator()
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=4,
                subset_size=2,
                rounds=2,
                seed=7,
                parent_text="public",
                final_aggregation=True,
            ),
        )
        self.assertEqual(len(generator.calls), 9)
        self.assertEqual(result.termination_reason, "completed")
        self.assertEqual(result.rounds_completed, 2)
        self.assertTrue(result.final_aggregation_enabled)
        self.assertIsNotNone(result.final_aggregation)
        self.assertEqual(result.final_aggregation.round_number, 3)
        self.assertEqual(result.final_aggregation.parent_indices, [0, 1, 2, 3])
        self.assertIsNone(result.selected_final_index)
        self.assertEqual(result.final_raw, result.final_aggregation.raw)
        self.assertNotIn("<think>", result.final_aggregation.prompt)
        self.assertIs(result.to_dict()["finals"]["3"]["final_aggregation"], True)

    def test_aggregate_every_round_emits_one_final_per_round(self):
        generator = FakeGenerator()
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=4,
                subset_size=2,
                rounds=3,
                seed=7,
                parent_text="public",
                final_aggregation=True,
                aggregate_every_round=True,
            ),
        )
        record = result.to_dict()
        # 3 rounds x 4 slots + one aggregation per round (the last is the final).
        self.assertEqual(len(generator.calls), 15)
        self.assertEqual(len({seed for _r, seed, _p in generator.calls}), 15)
        self.assertEqual(sorted(record["finals"], key=int), ["2", "3", "4"])
        self.assertEqual(
            [record["finals"][k]["num_steps_used"] for k in ("2", "3", "4")],
            [2, 3, 4],
        )
        self.assertTrue(
            all(record["finals"][k]["final_aggregation"] for k in record["finals"])
        )
        for round_number, aggregation in enumerate(result.round_aggregations, 1):
            self.assertEqual(aggregation.round_number, round_number + 1)
            self.assertEqual(aggregation.parent_indices, [0, 1, 2, 3])
            self.assertEqual(
                record["finals"][str(round_number + 1)]["final_raw"], aggregation.raw
            )
        self.assertEqual(record["finals"]["4"]["final_raw"], result.final_aggregation.raw)
        self.assertEqual(result.final_answer, result.final_aggregation.answer)
        self.assertEqual(len(record["round_aggregations"]), 2)

    def test_round_aggregations_do_not_feed_later_rounds(self):
        result = _run_rsa(
            FakeGenerator(),
            RSAConfig(
                population_size=3,
                subset_size=3,
                rounds=2,
                seed=1,
                parent_text="public",
                final_aggregation=True,
                aggregate_every_round=True,
            ),
        )
        round1_agg = result.round_aggregations[0].answer
        self.assertTrue(all(round1_agg not in c.prompt for c in result.populations[1]))

        baseline = _run_rsa(
            FakeGenerator(),
            RSAConfig(
                population_size=3,
                subset_size=3,
                rounds=2,
                seed=1,
                parent_text="public",
                final_aggregation=True,
            ),
        )
        self.assertEqual(
            [[c.raw for c in pop] for pop in baseline.populations],
            [[c.raw for c in pop] for pop in result.populations],
        )
        self.assertEqual(baseline.final_aggregation.raw, result.final_aggregation.raw)
        self.assertEqual(set(baseline.to_dict()["finals"].keys()), {"3"})

    def test_round_without_eligible_candidates_has_no_intermediate_final(self):
        generator = SequenceGenerator(
            [
                "no think tag",
                "also none",  # round 1: nothing public
                "<think>x</think>A",
                "<think>y</think>B",  # unreachable
            ]
        )
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=2,
                subset_size=2,
                rounds=2,
                parent_text="public",
                final_aggregation=True,
                aggregate_every_round=True,
                allow_fewer_parents=True,
            ),
        )
        self.assertEqual(result.termination_reason, "insufficient_valid_parents")
        self.assertEqual(result.round_aggregations, [None])
        record = result.to_dict()
        # Only the zero-scoring placeholder of the stopped trajectory remains.
        self.assertEqual(record["finals"]["2"]["final_raw"], "")
        self.assertEqual(
            record["finals"]["2"]["termination_reason"], "insufficient_valid_parents"
        )
        self.assertIs(record["finals"]["2"]["final_aggregation"], True)

    def test_early_stop_placeholder_does_not_overwrite_a_round_aggregation(self):
        generator = SequenceGenerator(
            [
                "<think>x</think>A",
                "no tag",  # round 1: one public candidate
                "<think>z</think>AGG",  # its round aggregation
            ]
        )
        result = _run_rsa(
            generator,
            RSAConfig(
                population_size=2,
                subset_size=2,
                rounds=3,
                parent_text="public",
                final_aggregation=True,
                aggregate_every_round=True,
            ),
        )
        self.assertEqual(result.termination_reason, "insufficient_valid_parents")
        self.assertEqual(result.to_dict()["finals"]["2"]["final_answer"], "AGG")


if __name__ == "__main__":
    unittest.main()
