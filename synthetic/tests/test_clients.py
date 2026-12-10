from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from synthetic.clients import (
    AsyncModelRouter,
    GenerationResult,
    _PartialGenerationError,
)
from synthetic.config import ModelRoute, RunConfig
from synthetic.structured import validate_schema


class _FakeDelta:
    def __init__(self, content=None, reasoning=None):
        self.content = content
        self.reasoning_content = reasoning


class _FakeChoice:
    def __init__(self, delta):
        self.delta = delta


class _FakeChunk:
    def __init__(self, content=None, reasoning=None, usage=None):
        self.choices = (
            [_FakeChoice(_FakeDelta(content, reasoning))]
            if (content or reasoning)
            else []
        )
        self.usage = usage


class _FakeUsage:
    def __init__(self, prompt_tokens, completion_tokens, total_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks
        self.consumed = 0
        self.closed = False

    def __aiter__(self):
        async def gen():
            for chunk in self._chunks:
                self.consumed += 1
                yield chunk

        return gen()

    async def close(self):
        self.closed = True


def _streaming_router(temp: str, chunks):
    stream = _FakeStream(chunks)

    class _Completions:
        async def create(self, **_kwargs):
            return stream

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    spec = ModelRoute(
        provider="deepseek",
        model="m",
        endpoint="http://127.0.0.1:9/v1",
        max_tokens=90000,
        stream=True,
    )
    config = RunConfig(
        out_dir=temp,
        routes={"d": spec},
        phase_routes={"f0": "d"},
    )
    router = AsyncModelRouter(config)
    router._client = lambda _spec: _Client()
    return router, spec, stream


class ClientTests(unittest.TestCase):
    def _thinking_route(self, temp: str, transport, retries: int = 1):
        config = RunConfig(
            out_dir=temp,
            routes={
                "deepseek": ModelRoute(
                    "deepseek",
                    "fake",
                    endpoint="http://localhost:1/v1",
                    reasoning_effort="high",
                    retries=retries,
                )
            },
            phase_routes={"f0": "deepseek"},
        )
        return AsyncModelRouter(config, transports={"deepseek": transport})

    def test_deepseek_schema_failure_retries_with_fresh_seed(self):
        seeds: list[int | None] = []

        async def transport(**request):
            seeds.append(request["seed"])
            if len(seeds) == 1:
                return {
                    "text": json.dumps({"ok": "not-a-boolean"}),
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                }
            return {
                "text": json.dumps({"ok": True}),
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 6,
                    "total_tokens": 26,
                },
            }

        with tempfile.TemporaryDirectory() as temp:
            config = RunConfig(
                out_dir=temp,
                routes={
                    "deepseek": ModelRoute(
                        "deepseek",
                        "fake",
                        endpoint="http://localhost:1/v1",
                        retries=1,
                    )
                },
                phase_routes={"f0": "deepseek"},
            )
            router = AsyncModelRouter(config, transports={"deepseek": transport})
            schema = {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            }
            result = asyncio.run(
                router.generate("f0", "test", seed=41, response_schema=schema)
            )
            self.assertTrue(result.ok)
            self.assertEqual(result.parsed, {"ok": True})
            self.assertEqual(seeds, [41, 42])
            self.assertEqual(result.attempts, 2)
            self.assertEqual(result.input_tokens, 30)
            self.assertEqual(result.output_tokens, 11)
            self.assertEqual(result.total_tokens, 41)

    def test_retry_causes_are_recorded_per_attempt(self):
        attempt = 0

        async def transport(**request):
            nonlocal attempt
            attempt += 1
            if attempt == 1:  # degenerate loop
                return {"text": "Need " * 2000}
            if attempt == 2:  # parses, but violates the schema
                return {"text": '{"wrong_field": 1}'}
            return {"text": '{"answer": "done"}'}

        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        with tempfile.TemporaryDirectory() as temp:
            config = RunConfig(
                out_dir=temp,
                routes={
                    "deepseek": ModelRoute(
                        "deepseek", "fake", endpoint="http://localhost:1/v1", retries=2
                    )
                },
                phase_routes={"f3": "deepseek"},
            )
            router = AsyncModelRouter(config, transports={"deepseek": transport})
            result = asyncio.run(
                router.generate("f3", "test", seed=1, response_schema=schema)
            )
            self.assertTrue(result.ok)
            self.assertEqual(result.attempts, 3)
            self.assertEqual(
                result.attempt_errors, ["degenerate_repetition", "schema"]
            )
            record = json.loads(
                (Path(temp) / "generation_metrics.jsonl").read_text().splitlines()[-1]
            )
            self.assertEqual(
                record["attempt_errors"], ["degenerate_repetition", "schema"]
            )

    def test_partial_abort_usage_and_text_are_aggregated_across_retries(self):
        with tempfile.TemporaryDirectory() as temp:
            config = RunConfig(
                out_dir=temp,
                routes={
                    "deepseek": ModelRoute(
                        "deepseek",
                        "fake",
                        endpoint="http://localhost:1/v1",
                        retries=1,
                    )
                },
                phase_routes={"f3": "deepseek"},
            )
            router = AsyncModelRouter(config)
            calls = 0

            async def call(*_args, **_kwargs):
                nonlocal calls
                calls += 1
                partial = GenerationResult(
                    ok=False,
                    usage_estimated=True,
                    input_tokens=13,
                    output_tokens=21,
                    reasoning_tokens=8,
                    total_tokens=34,
                    failed_text=f"partial attempt {calls}",
                )
                raise _PartialGenerationError("repetition", partial)

            router._call = call
            result = asyncio.run(router.generate("f3", "test", seed=7))

            self.assertFalse(result.ok)
            self.assertEqual(result.failed_text, "partial attempt 2")
            self.assertFalse(result.usage_available)
            self.assertTrue(result.usage_estimated)
            self.assertFalse(result.usage_incomplete)
            self.assertEqual(result.input_tokens, 26)
            self.assertEqual(result.output_tokens, 42)
            self.assertEqual(result.reasoning_tokens, 16)
            self.assertEqual(result.total_tokens, 68)
            row = json.loads(
                (Path(temp) / "generation_metrics.jsonl").read_text().strip()
            )
            self.assertTrue(row["usage_estimated"])
            self.assertFalse(row["usage_incomplete"])

    def test_openai_output_is_not_repetition_checked(self):
        async def transport(**_request):
            return {"text": "Need " * 2000}

        with tempfile.TemporaryDirectory() as temp:
            config = RunConfig(
                out_dir=temp,
                routes={"terra": ModelRoute("openai", "gpt-5.6-terra", retries=0)},
                phase_routes={"f1": "terra"},
            )
            router = AsyncModelRouter(config, transports={"terra": transport})
            result = asyncio.run(router.generate("f1", "test", seed=1))
            self.assertTrue(result.ok)
            self.assertEqual(result.attempts, 1)

    def test_schema_validator_rejects_boolean_as_integer(self):
        with self.assertRaises(ValueError):
            validate_schema(True, {"type": "integer"})

    def test_usage_latency_and_metrics_are_recorded(self):
        async def transport(**_request):
            return {
                "text": "done",
                "usage": {
                    "input_tokens": 120,
                    "input_tokens_details": {"cached_tokens": 20},
                    "output_tokens": 45,
                    "output_tokens_details": {"reasoning_tokens": 30},
                    "total_tokens": 165,
                },
            }

        with tempfile.TemporaryDirectory() as temp:
            config = RunConfig(
                out_dir=temp,
                routes={"terra": ModelRoute("openai", "gpt-5.6-terra")},
                phase_routes={"f1": "terra"},
            )
            router = AsyncModelRouter(config, transports={"openai": transport})
            result = asyncio.run(router.generate("f1", "test", seed=7))
            self.assertTrue(result.usage_available)
            self.assertEqual(result.input_tokens, 120)
            self.assertEqual(result.cached_input_tokens, 20)
            self.assertEqual(result.output_tokens, 45)
            self.assertEqual(result.reasoning_tokens, 30)
            self.assertEqual(result.total_tokens, 165)
            self.assertGreaterEqual(result.latency_s, 0)
            self.assertEqual(len(result.attempt_latencies_s), 1)
            self.assertTrue(result.call_id)

            metrics_path = Path(temp) / "generation_metrics.jsonl"
            rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["call_id"], result.call_id)
            self.assertEqual(rows[0]["phase"], "f1")
            self.assertEqual(rows[0]["output_tokens"], 45)

    def test_thinking_route_retries_incomplete_responses(self):
        cases = [
            (
                "length_cutoff",
                {
                    "text": "<think>reasoning that ran out of room",
                    "finish_reason": "length",
                },
            ),
            (
                "missing_close_think",
                {"text": "<think>still thinking with no answer yet"},
            ),
            (
                "empty_after_close_think",
                {"text": "<think>reasoned at length</think>\n   \n"},
            ),
        ]
        for label, bad_reply in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temp:
                calls = 0

                async def transport(**_request):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        return bad_reply
                    return {
                        "text": '<think>done</think>\n{"validity": "valid"}',
                        "finish_reason": "stop",
                    }

                router = self._thinking_route(temp, transport)
                result = asyncio.run(router.generate("f0", "test", seed=3))
                self.assertTrue(result.ok)
                self.assertEqual(result.attempts, 2)
                self.assertEqual(calls, 2)

    def test_non_thinking_route_may_answer_without_a_think_block(self):
        async def transport(**_request):
            return {"text": '{"validity": "valid"}'}

        with tempfile.TemporaryDirectory() as temp:
            config = RunConfig(
                out_dir=temp,
                routes={
                    "deepseek": ModelRoute(
                        "deepseek", "fake", endpoint="http://localhost:1/v1", retries=0
                    )
                },
                phase_routes={"f0": "deepseek"},
            )
            router = AsyncModelRouter(config, transports={"deepseek": transport})
            result = asyncio.run(router.generate("f0", "test", seed=3))
            self.assertTrue(result.ok)
            self.assertEqual(result.attempts, 1)

    def test_streaming_abandons_a_degenerate_generation_before_the_token_cap(self):
        with tempfile.TemporaryDirectory() as temp:
            router, spec, stream = _streaming_router(
                temp, [_FakeChunk(content="The. " * 200) for _ in range(40)]
            )
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(
                    router._call_deepseek(
                        spec, [{"role": "user", "content": "x"}], 1, None
                    )
                )
            self.assertIn("degenerate repetition", str(ctx.exception))
            partial = ctx.exception.partial
            self.assertTrue(partial.failed_text)
            self.assertTrue(partial.usage_estimated)
            self.assertFalse(partial.usage_available)
            self.assertGreater(partial.output_tokens, 0)
            self.assertGreaterEqual(partial.total_tokens, partial.output_tokens)
            self.assertTrue(stream.closed)
            self.assertLess(stream.consumed, 40)

    def test_streaming_keeps_healthy_output_and_its_token_accounting(self):
        body = " ".join(
            f"step {i} yields the quantity {i * 7} exactly" for i in range(400)
        )
        with tempfile.TemporaryDirectory() as temp:
            router, spec, _ = _streaming_router(
                temp,
                [
                    _FakeChunk(reasoning="weighing the options carefully "),
                    _FakeChunk(content=body),
                    _FakeChunk(usage=_FakeUsage(11, 22, 33)),
                ],
            )
            raw = asyncio.run(
                router._call_deepseek(
                    spec, [{"role": "user", "content": "x"}], 1, None
                )
            )
            self.assertIn(body, raw["text"])
            self.assertIn("<think>", raw["text"])
            self.assertEqual(raw["usage"].prompt_tokens, 11)
            self.assertEqual(raw["usage"].completion_tokens, 22)


if __name__ == "__main__":
    unittest.main()
