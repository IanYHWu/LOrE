import unittest

from inference.judges.judge_hle import deepest_raw, post_think


class JudgeHLETests(unittest.TestCase):
    def test_post_think_hard_gate_and_last_close(self):
        self.assertEqual(post_think("answer only"), (False, ""))
        self.assertEqual(post_think("<think>x</think> A"), (True, "A"))
        self.assertEqual(
            post_think("<think>x</think> old </think> final"), (True, "final")
        )

    def test_deepest_final_selection(self):
        record = {
            "finals": {
                "0": {"final_raw": "zero"},
                "12": {"final_raw": "twelve"},
                "2": {"final_raw": "two"},
            }
        }
        self.assertEqual(deepest_raw(record), "twelve")
        self.assertEqual(deepest_raw({"response": "fallback"}), "fallback")


if __name__ == "__main__":
    unittest.main()
