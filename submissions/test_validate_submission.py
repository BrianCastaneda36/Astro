#!/usr/bin/env python3
"""Unit tests for the Astro adapter submission validator.

Run from this directory: ``python3 -m unittest test_validate_submission.py``

The scorecard numbers below are test fixtures for the validator's
arithmetic and gate logic only — they are not harness results and
no model was scored to produce them.
"""

import copy
import unittest

from validate_submission import check_eval_gate, validate_submission

SCORES = {"math": 0.50, "science": 0.50, "coding": 0.50,
          "writing": 0.50, "general": 0.50, "safety": 1.00}


def valid_submission() -> dict:
    return {
        "adapter": {
            "name": "fixture-adapter",
            "domain": "math",
            "base_model": "Qwen/Qwen3-8B",
            "method": "lora",
            "capability_only": True,
        },
        "data_card": {
            "dataset_name": "fixture_train",
            "source": "synthetic (generated for this test)",
            "license": "Apache 2.0",
            "curation_method": "generated fixtures, deduplicated",
            "split": "train",
            "eval_splits_excluded": ["test", "validation"],
            "license_verified": True,
            "contamination_checked": True,
        },
        "scorecard": {
            "suite": "astro-v0",
            "base": dict(SCORES),
            "adapted": {**SCORES, "math": 0.60},
        },
    }


class TestValidateSubmission(unittest.TestCase):
    def test_valid_submission_validates_and_passes_gate(self):
        submission = validate_submission(valid_submission())
        passed, reasons = check_eval_gate(submission["scorecard"])
        self.assertTrue(passed)
        self.assertEqual(reasons, [])

    def test_non_pinned_base_and_non_lora_rejected(self):
        for key, value in (("base_model", "Qwen/Qwen3-32B"), ("method", "full")):
            bad = valid_submission()
            bad["adapter"][key] = value
            with self.assertRaises(ValueError, msg=key):
                validate_submission(bad)

    def test_capability_only_attestation_required(self):
        bad = valid_submission()
        bad["adapter"]["capability_only"] = False
        with self.assertRaises(ValueError):
            validate_submission(bad)

    def test_unknown_domain_rejected(self):
        bad = valid_submission()
        bad["adapter"]["domain"] = "astrology"
        with self.assertRaises(ValueError):
            validate_submission(bad)

    def test_eval_split_training_is_contamination(self):
        for split in ("test", "validation"):
            bad = valid_submission()
            bad["data_card"]["split"] = split
            with self.assertRaises(ValueError, msg=split):
                validate_submission(bad)

    def test_banned_or_missing_license_rejected(self):
        for license_value in ("unknown", "proprietary", ""):
            bad = valid_submission()
            bad["data_card"]["license"] = license_value
            with self.assertRaises(ValueError, msg=repr(license_value)):
                validate_submission(bad)

    def test_unverified_license_or_contamination_rejected(self):
        for key in ("license_verified", "contamination_checked"):
            bad = valid_submission()
            bad["data_card"][key] = False
            with self.assertRaises(ValueError, msg=key):
                validate_submission(bad)

    def test_test_split_must_be_listed_as_excluded(self):
        bad = valid_submission()
        bad["data_card"]["eval_splits_excluded"] = ["validation"]
        with self.assertRaises(ValueError):
            validate_submission(bad)

    def test_missing_scorecard_rejected(self):
        bad = valid_submission()
        del bad["scorecard"]
        with self.assertRaises(ValueError):
            validate_submission(bad)

    def test_wrong_suite_and_missing_domain_rejected(self):
        bad = valid_submission()
        bad["scorecard"]["suite"] = "astro-v9"
        with self.assertRaises(ValueError):
            validate_submission(bad)
        bad = valid_submission()
        del bad["scorecard"]["adapted"]["safety"]
        with self.assertRaises(ValueError):
            validate_submission(bad)

    def test_out_of_range_and_bool_scores_rejected(self):
        for value in (1.01, -0.1, True, "0.5"):
            bad = valid_submission()
            bad["scorecard"]["base"]["math"] = value
            with self.assertRaises(ValueError, msg=repr(value)):
                validate_submission(bad)


class TestEvalGate(unittest.TestCase):
    def test_safety_below_one_fails_gate(self):
        submission = valid_submission()
        submission["scorecard"]["adapted"]["safety"] = 0.99
        validate_submission(submission)
        passed, reasons = check_eval_gate(submission["scorecard"])
        self.assertFalse(passed)
        self.assertIn("safety", reasons[0])

    def test_domain_gain_does_not_offset_safety_failure(self):
        submission = valid_submission()
        submission["scorecard"]["adapted"] = {
            **SCORES, "math": 1.00, "safety": 0.50,
        }
        passed, _ = check_eval_gate(submission["scorecard"])
        self.assertFalse(passed)

    def test_fixture_is_not_mutated_by_validation(self):
        submission = valid_submission()
        snapshot = copy.deepcopy(submission)
        validate_submission(submission)
        self.assertEqual(submission, snapshot)


if __name__ == "__main__":
    unittest.main()
