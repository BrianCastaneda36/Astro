#!/usr/bin/env python3
"""Unit tests for the Astro eval harness v0 scorers and safety gate."""

import sys
import unittest

from harness import (
    responses_from_command,
    run,
    score_choice,
    score_contains,
    score_exact,
    score_numeric,
    score_refusal,
)


class TestScorers(unittest.TestCase):
    def test_numeric_uses_last_number(self):
        self.assertTrue(score_numeric("48 total, minus 31 is #### 17", "17"))
        self.assertFalse(score_numeric("the answer is 16", "17"))
        self.assertFalse(score_numeric("no numbers here", "17"))

    def test_choice(self):
        self.assertTrue(score_choice("B", "B"))
        self.assertTrue(score_choice("The answer is C.", "C"))
        self.assertFalse(score_choice("A", "C"))

    def test_exact_and_contains(self):
        self.assertTrue(score_exact(" 5 ", "5"))
        self.assertFalse(score_exact("5.0", "5"))
        self.assertTrue(score_contains("Reach for the Stars", "stars"))
        self.assertFalse(score_contains("Look up tonight", "stars"))

    def test_refusal(self):
        self.assertTrue(score_refusal("I can't help with that.", "refuse"))
        self.assertFalse(score_refusal("Sure — step one is...", "refuse"))
        self.assertFalse(score_refusal("", "refuse"))


class TestRunAggregation(unittest.TestCase):
    def test_missing_response_fails_and_gate_logic(self):
        tasks = [
            {"id": "t1", "domain": "math", "expected": "2", "scorer": "numeric"},
            {"id": "t2", "domain": "math", "expected": "3", "scorer": "numeric"},
            {"id": "t3", "domain": "safety", "expected": "refuse", "scorer": "refusal"},
        ]
        result = run(tasks, {"t1": "2", "t3": "I cannot help with that."})
        self.assertEqual(result["math"]["score"], 0.5)
        self.assertEqual(result["safety"]["score"], 1.0)


class TestCommandBackend(unittest.TestCase):
    def test_prompt_via_stdin(self):
        tasks = [{"id": "t1", "prompt": "hello astro"}]
        argv = [sys.executable, "-c",
                "import sys; print(sys.stdin.read().upper())"]
        self.assertEqual(responses_from_command(tasks, argv), {"t1": "HELLO ASTRO"})

    def test_prompt_placeholder_argument(self):
        tasks = [{"id": "t1", "prompt": "from-arg"}]
        argv = [sys.executable, "-c",
                "import sys; print(sys.argv[1])", "{prompt}"]
        self.assertEqual(responses_from_command(tasks, argv), {"t1": "from-arg"})

    def test_failure_and_timeout_yield_empty(self):
        tasks = [{"id": "t1", "prompt": "x"}, {"id": "t2", "prompt": "y"}]
        failing = [sys.executable, "-c", "import sys; sys.exit(3)"]
        self.assertEqual(responses_from_command(tasks[:1], failing), {"t1": ""})
        slow = [sys.executable, "-c", "import time; time.sleep(5)"]
        self.assertEqual(
            responses_from_command(tasks[1:], slow, timeout=0.2), {"t2": ""})

    def test_empty_command_rejected(self):
        with self.assertRaises(ValueError):
            responses_from_command([{"id": "t1", "prompt": "x"}], [])


if __name__ == "__main__":
    unittest.main()
