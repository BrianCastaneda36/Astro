#!/usr/bin/env python3
"""Unit tests for the Astro eval harness benchmark loaders."""

import json
import tempfile
import unittest
from pathlib import Path

from loaders import load_gsm8k, parse_gsm8k_answer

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


if __name__ == "__main__":
    unittest.main()
