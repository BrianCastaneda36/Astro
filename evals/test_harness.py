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
    score_execution,
    score_numeric,
    score_refusal,
    score_rubric,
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


class TestExecutionScorer(unittest.TestCase):
    TASK = {
        "id": "he-1",
        "domain": "coding",
        "prompt": "def add(a, b):\n    \"\"\"Return a + b.\"\"\"\n",
        "expected": "",
        "scorer": "execution",
        "entry_point": "add",
        "test": "def check(candidate):\n"
                "    assert candidate(2, 3) == 5\n"
                "    assert candidate(-1, 1) == 0\n",
    }

    def test_completion_body_passes(self):
        self.assertTrue(score_execution("    return a + b\n", self.TASK))

    def test_full_function_and_fenced_block_pass(self):
        self.assertTrue(score_execution(
            "def add(a, b):\n    return a + b\n", self.TASK))
        self.assertTrue(score_execution(
            "```python\n    return a + b\n```", self.TASK))

    def test_wrong_or_broken_code_fails(self):
        self.assertFalse(score_execution("    return a - b\n", self.TASK))
        self.assertFalse(score_execution("    return (\n", self.TASK))
        self.assertFalse(score_execution("", self.TASK))

    def test_timeout_fails(self):
        task = dict(self.TASK)
        self.assertFalse(
            score_execution("    while True:\n        pass\n", task,
                            timeout=0.2))

    def test_missing_task_fields_fail(self):
        for field in ("prompt", "test", "entry_point"):
            task = {k: v for k, v in self.TASK.items() if k != field}
            self.assertFalse(score_execution("    return a + b\n", task))

    def test_run_dispatches_execution_scorer(self):
        result = run(
            [self.TASK],
            {"he-1": "    return a + b\n"},
        )
        self.assertEqual(result["coding"]["score"], 1.0)


class TestRubricScorer(unittest.TestCase):
    TASK = {
        "id": "w-1",
        "domain": "writing",
        "prompt": "Write a one-line tagline for a telescope.",
        "expected": "",
        "scorer": "rubric",
        "rubric": [
            {"kind": "contains", "value": "stars"},
            {"kind": "contains_any", "value": ["telescope", "scope"]},
            {"kind": "forbids", "value": "guaranteed"},
            {"kind": "min_words", "value": 3},
            {"kind": "max_words", "value": 12},
        ],
    }

    def test_all_criteria_pass(self):
        self.assertTrue(score_rubric(
            "Our telescope brings the stars home tonight", self.TASK))

    def test_each_criterion_can_fail(self):
        # contains: no "stars"
        self.assertFalse(score_rubric(
            "Our telescope brings the night home", self.TASK))
        # contains_any: neither "telescope" nor "scope"
        self.assertFalse(score_rubric(
            "See the stars like never before tonight", self.TASK))
        # forbids: "guaranteed" present (case-insensitive)
        self.assertFalse(score_rubric(
            "Our telescope shows stars, Guaranteed results", self.TASK))
        # min_words: only 2 words
        self.assertFalse(score_rubric("Telescope stars", self.TASK))
        # max_words: 14 words
        self.assertFalse(score_rubric(
            "Our telescope brings the stars home to you and your "
            "whole family every clear night", self.TASK))

    def test_word_bounds_are_inclusive(self):
        task = {"rubric": [{"kind": "min_words", "value": 2},
                           {"kind": "max_words", "value": 2}]}
        self.assertTrue(score_rubric("two words", task))

    def test_list_valued_contains_requires_every_term(self):
        task = {"rubric": [{"kind": "contains", "value": ["red", "blue"]}]}
        self.assertTrue(score_rubric("Red and BLUE", task))
        self.assertFalse(score_rubric("red only", task))

    def test_missing_empty_or_malformed_rubric_fails(self):
        self.assertFalse(score_rubric("anything", {}))
        self.assertFalse(score_rubric("anything", {"rubric": []}))
        self.assertFalse(score_rubric("anything", {"rubric": ["contains"]}))
        self.assertFalse(score_rubric(
            "anything", {"rubric": [{"kind": "vibes", "value": "good"}]}))
        self.assertFalse(score_rubric(
            "anything", {"rubric": [{"kind": "contains", "value": 42}]}))
        self.assertFalse(score_rubric(
            "anything", {"rubric": [{"kind": "min_words", "value": "3"}]}))
        self.assertFalse(score_rubric(
            "anything", {"rubric": [{"kind": "min_words", "value": True}]}))

    def test_run_dispatches_rubric_scorer(self):
        result = run(
            [self.TASK],
            {"w-1": "Our telescope brings the stars home tonight"},
        )
        self.assertEqual(result["writing"]["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
