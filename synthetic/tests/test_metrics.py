from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from synthetic.report_metrics import _price, build_report


class MetricsReportTests(unittest.TestCase):
    def test_long_context_multiplier_is_applied(self):
        record = {
            "model": "gpt-5.6-luna",
            "input_tokens": 300_000,
            "cached_input_tokens": 0,
            "output_tokens": 100_000,
        }
        pricing = {
            "per_million_tokens": {
                "gpt-5.6-luna": {
                    "input": 0.2,
                    "cached_input": 0.02,
                    "output": 1.2,
                    "long_context_threshold_input_tokens": 272_000,
                    "long_context_input_multiplier": 2.0,
                    "long_context_output_multiplier": 1.5,
                }
            }
        }
        self.assertAlmostEqual(_price(record, pricing), 0.3)

    def test_report_groups_and_prices_only_configured_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {
                    "phase": "f1",
                    "route_name": "terra_high",
                    "provider": "openai",
                    "model": "gpt-5.6-terra",
                    "reasoning_effort": "high",
                    "success": True,
                    "attempts": 1,
                    "usage_available": True,
                    "input_tokens": 100,
                    "cached_input_tokens": 20,
                    "output_tokens": 50,
                    "reasoning_tokens": 30,
                    "total_tokens": 150,
                    "latency_s": 2.0,
                    "queue_time_s": 0.2,
                },
                {
                    "phase": "f3",
                    "route_name": "deepseek_high",
                    "provider": "deepseek",
                    "model": "deepseek-v4-flash-0731",
                    "reasoning_effort": "high",
                    "success": True,
                    "attempts": 2,
                    "usage_available": True,
                    "input_tokens": 200,
                    "cached_input_tokens": 0,
                    "output_tokens": 80,
                    "reasoning_tokens": 60,
                    "total_tokens": 280,
                    "latency_s": 8.0,
                    "queue_time_s": 1.0,
                },
            ]
            (root / "generation_metrics.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            (root / "run_invocations.jsonl").write_text(
                json.dumps({"elapsed_s": 9.0, "problems": 1, "trajectories": 1}) + "\n",
                encoding="utf-8",
            )
            pricing = {
                "per_million_tokens": {
                    "gpt-5.6-terra": {
                        "input": 2.0,
                        "cached_input": 0.2,
                        "output": 12.0,
                    }
                }
            }
            pricing_path = root / "pricing.json"
            pricing_path.write_text(json.dumps(pricing), encoding="utf-8")

            report = build_report(root, pricing_path)
            overall = report["overall"]
            self.assertEqual(overall["calls"], 2)
            self.assertEqual(overall["attempts"], 3)
            self.assertEqual(overall["reasoning_tokens"], 90)
            self.assertAlmostEqual(overall["estimated_priced_api_cost_usd"], 0.000764)
            self.assertEqual(overall["unpriced_models"], ["deepseek-v4-flash-0731"])
            self.assertEqual(overall["recorded_driver_elapsed_s"], 9.0)
            self.assertEqual(report["by_phase"]["f1"]["calls"], 1)


if __name__ == "__main__":
    unittest.main()
