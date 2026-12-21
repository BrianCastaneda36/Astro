#!/usr/bin/env python3
"""Unit tests for the Astro eval harness benchmark loaders."""

import json
import tempfile
import unittest
from pathlib import Path

from loaders import load_arc, load_gsm8k, load_humaneval, load_mmlu, parse_gsm8k_answer

ROWS = [
    {"question": "2 + 3 = ?", "answer": "2 + 3 = 5\n#### 5"},
    {"question": "Big?", "answer": "work ... #### 1,000"},
]


def write_jsonl(rows) -> Path:
    fh = tempfile.NamedTemporaryFile(
        "w", suffix=".jsonl", delete=False, encoding="utf-8")
    with fh:
        for row in rows:
            fh.write(row if isinstance(row, str) else json.dumps(row) + "\n")
    return Path(fh.name)


class TestParseGsm8kAnswer(unittest.TestCase):
    def test_final_answer_after_marker(self):
        self.assertEqual(parse_gsm8k_answer("steps #### 17"), "17")

    def test_thousands_separator_removed_and_last_marker_wins(self):
        self.assertEqual(parse_gsm8k_answer("#### 9 then #### 1,234"), "1234")

    def test_missing_or_empty_marker_rejected(self):
        with self.assertRaises(ValueError):
            parse_gsm8k_answer("no marker here")
        with self.assertRaises(ValueError):
            parse_gsm8k_answer("steps #### ")


class TestLoadGsm8k(unittest.TestCase):
    def test_converts_rows_to_harness_tasks(self):
        tasks = load_gsm8k(write_jsonl(ROWS))
        self.assertEqual(tasks[0], {
            "id": "gsm8k-0000", "domain": "math", "prompt": "2 + 3 = ?",
            "expected": "5", "scorer": "numeric"})
        self.assertEqual(tasks[1]["expected"], "1000")
        self.assertEqual(tasks[1]["id"], "gsm8k-0001")

    def test_blank_lines_skipped_and_limit_applies(self):
        path = write_jsonl([ROWS[0], "", ROWS[1]])
        self.assertEqual(len(load_gsm8k(path)), 2)
        self.assertEqual(len(load_gsm8k(path, limit=1)), 1)
        with self.assertRaises(ValueError):
            load_gsm8k(path, limit=0)

    def test_malformed_row_names_its_line(self):
        path = write_jsonl([ROWS[0], {"question": "q", "answer": "no marker"}])
        with self.assertRaises(ValueError) as ctx:
            load_gsm8k(path)
        self.assertIn(":2:", str(ctx.exception))


ARC_ROWS = [
    {
        "id": "arc-1",
        "question": {
            "stem": "Which gas do plants absorb?",
            "choices": {
                "text": ["Oxygen", "Carbon dioxide", "Nitrogen", "Helium"],
                "label": ["A", "B", "C", "D"],
            },
        },
        "answerKey": "B",
    },
    {
        "id": "arc-2",
        "question": {
            "stem": "What is 2 + 2?",
            "choices": {"text": ["3", "4", "5"], "label": ["1", "2", "3"]},
        },
        "answerKey": "2",
    },
]


class TestLoadArc(unittest.TestCase):
    def test_converts_rows_to_harness_tasks(self):
        tasks = load_arc(write_jsonl(ARC_ROWS))
        self.assertEqual(tasks[0], {
            "id": "arc-0000", "domain": "science",
            "prompt": "Which gas do plants absorb?\n"
                      "A. Oxygen\nB. Carbon dioxide\nC. Nitrogen\nD. Helium",
            "expected": "B", "scorer": "choice"})

    def test_numeric_labels_normalised_to_letters(self):
        tasks = load_arc(write_jsonl(ARC_ROWS))
        self.assertEqual(tasks[1]["expected"], "B")
        self.assertIn("A. 3\nB. 4\nC. 5", tasks[1]["prompt"])

    def test_blank_lines_skipped_and_limit_applies(self):
        path = write_jsonl([ARC_ROWS[0], "", ARC_ROWS[1]])
        self.assertEqual(len(load_arc(path)), 2)
        self.assertEqual(len(load_arc(path, limit=1)), 1)
        with self.assertRaises(ValueError):
            load_arc(path, limit=0)

    def test_unknown_answer_key_names_its_line(self):
        bad = dict(ARC_ROWS[0], answerKey="E")
        path = write_jsonl([ARC_ROWS[0], bad])
        with self.assertRaises(ValueError) as ctx:
            load_arc(path)
        self.assertIn(":2:", str(ctx.exception))

    def test_mismatched_choices_rejected(self):
        bad = {
            "question": {
                "stem": "Q?",
                "choices": {"text": ["only"], "label": ["A", "B"]},
            },
            "answerKey": "A",
        }
        with self.assertRaises(ValueError):
            load_arc(write_jsonl([bad]))


HUMANEVAL_ROWS = [
    {
        "task_id": "HumanEval/0",
        "prompt": "def add(a, b):\n    \"\"\"Return the sum.\"\"\"\n",
        "canonical_solution": "    return a + b\n",
        "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n",
        "entry_point": "add",
    },
    {
        "task_id": "HumanEval/1",
        "prompt": "def neg(x):\n    \"\"\"Return -x.\"\"\"\n",
        "canonical_solution": "    return -x\n",
        "test": "def check(candidate):\n    assert candidate(2) == -2\n",
        "entry_point": "neg",
    },
]


class TestLoadHumaneval(unittest.TestCase):
    def test_converts_rows_to_harness_tasks(self):
        tasks = load_humaneval(write_jsonl(HUMANEVAL_ROWS))
        self.assertEqual(tasks[0], {
            "id": "humaneval-0000", "source_id": "HumanEval/0",
            "domain": "coding",
            "prompt": HUMANEVAL_ROWS[0]["prompt"],
            "expected": "return a + b", "scorer": "exact",
            "entry_point": "add",
            "test": HUMANEVAL_ROWS[0]["test"],
            "canonical_solution": HUMANEVAL_ROWS[0]["canonical_solution"]})
        self.assertEqual(tasks[1]["id"], "humaneval-0001")
        self.assertEqual(tasks[1]["source_id"], "HumanEval/1")

    def test_prompt_preserved_verbatim(self):
        tasks = load_humaneval(write_jsonl(HUMANEVAL_ROWS))
        self.assertTrue(tasks[0]["prompt"].endswith("\n"))
        self.assertIn("def add(a, b):", tasks[0]["prompt"])

    def test_blank_lines_skipped_and_limit_applies(self):
        path = write_jsonl([HUMANEVAL_ROWS[0], "", HUMANEVAL_ROWS[1]])
        self.assertEqual(len(load_humaneval(path)), 2)
        self.assertEqual(len(load_humaneval(path, limit=1)), 1)
        with self.assertRaises(ValueError):
            load_humaneval(path, limit=0)

    def test_malformed_row_names_its_line(self):
        bad = dict(HUMANEVAL_ROWS[0])
        del bad["test"]
        path = write_jsonl([HUMANEVAL_ROWS[0], bad])
        with self.assertRaises(ValueError) as ctx:
            load_humaneval(path)
        self.assertIn(":2:", str(ctx.exception))

    def test_entry_point_must_appear_in_prompt(self):
        bad = dict(HUMANEVAL_ROWS[0], entry_point="missing_fn")
        with self.assertRaises(ValueError):
            load_humaneval(write_jsonl([bad]))

    def test_empty_canonical_solution_rejected(self):
        bad = dict(HUMANEVAL_ROWS[0], canonical_solution="   ")
        with self.assertRaises(ValueError):
            load_humaneval(write_jsonl([bad]))


MMLU_ROWS = [
    {
        "question": "Which organ pumps blood?",
        "subject": "anatomy",
        "choices": ["Liver", "Heart", "Lung", "Kidney"],
        "answer": 1,
    },
    {
        "question": "Which planet is known as the Red Planet?",
        "subject": "astronomy",
        "choices": ["Venus", "Jupiter", "Mars", "Saturn"],
        "answer": 2,
    },
]


class TestLoadMmlu(unittest.TestCase):
    def test_converts_rows_to_harness_tasks(self):
        tasks = load_mmlu(write_jsonl(MMLU_ROWS))
        self.assertEqual(tasks[0], {
            "id": "mmlu-0000", "domain": "general",
            "prompt": "Which organ pumps blood?\n"
                      "A. Liver\nB. Heart\nC. Lung\nD. Kidney",
            "expected": "B", "scorer": "choice", "subject": "anatomy"})
        self.assertEqual(tasks[1]["expected"], "C")
        self.assertEqual(tasks[1]["id"], "mmlu-0001")

    def test_subject_filter_keeps_only_listed_subjects(self):
        tasks = load_mmlu(write_jsonl(MMLU_ROWS), subjects=["astronomy"])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["subject"], "astronomy")
        self.assertEqual(tasks[0]["id"], "mmlu-0000")
        with self.assertRaises(ValueError):
            load_mmlu(write_jsonl(MMLU_ROWS), subjects=[])

    def test_blank_lines_skipped_and_limit_applies(self):
        path = write_jsonl([MMLU_ROWS[0], "", MMLU_ROWS[1]])
        self.assertEqual(len(load_mmlu(path)), 2)
        self.assertEqual(len(load_mmlu(path, limit=1)), 1)
        with self.assertRaises(ValueError):
            load_mmlu(path, limit=0)

    def test_out_of_range_answer_names_its_line(self):
        bad = dict(MMLU_ROWS[0], answer=4)
        path = write_jsonl([MMLU_ROWS[0], bad])
        with self.assertRaises(ValueError) as ctx:
            load_mmlu(path)
        self.assertIn(":2:", str(ctx.exception))

    def test_letter_or_bool_answer_rejected(self):
        with self.assertRaises(ValueError):
            load_mmlu(write_jsonl([dict(MMLU_ROWS[0], answer="B")]))
        with self.assertRaises(ValueError):
            load_mmlu(write_jsonl([dict(MMLU_ROWS[0], answer=True)]))

    def test_wrong_choice_count_rejected(self):
        bad = dict(MMLU_ROWS[0], choices=["a", "b", "c"])
        with self.assertRaises(ValueError):
            load_mmlu(write_jsonl([bad]))


if __name__ == "__main__":
    unittest.main()
