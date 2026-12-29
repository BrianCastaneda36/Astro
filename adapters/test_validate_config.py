#!/usr/bin/env python3
"""Unit tests for the Astro adapter training-config validator.

Run from this directory: ``python3 -m unittest test_validate_config.py``
"""

import copy
import json
import unittest
from pathlib import Path

from validate_config import PINNED_BASE_MODEL, format_summary, load_config, validate_config

MATH_CONFIG = Path(__file__).parent / "math" / "config.json"
CODING_CONFIG = Path(__file__).parent / "coding" / "config.json"
SCIENCE_CONFIG = Path(__file__).parent / "science" / "config.json"
WRITING_CONFIG = Path(__file__).parent / "writing" / "config.json"


def _config():
    return json.loads(MATH_CONFIG.read_text(encoding="utf-8"))


def _config_from(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TestMathConfig(unittest.TestCase):
    def test_shipped_math_config_validates(self):
        config = load_config(MATH_CONFIG)
        self.assertEqual(config["adapter"], "math")
        self.assertEqual(config["base_model"], PINNED_BASE_MODEL)
        self.assertEqual(config["dataset"]["split"], "train")

    def test_summary_states_config_only(self):
        summary = format_summary(_config())
        self.assertIn("math", summary)
        self.assertIn(PINNED_BASE_MODEL, summary)
        self.assertIn("no harness scores were produced", summary)


class TestCodingConfig(unittest.TestCase):
    def test_shipped_coding_config_validates(self):
        config = load_config(CODING_CONFIG)
        self.assertEqual(config["adapter"], "coding")
        self.assertEqual(config["domain"], "coding")
        self.assertEqual(config["base_model"], PINNED_BASE_MODEL)
        self.assertEqual(config["dataset"]["split"], "train")
        self.assertEqual(config["dataset"]["license"], "CC-BY-4.0")

    def test_coding_config_matches_math_recipe(self):
        # Adapters meant to be blended differ in data, not recipe:
        # LoRA shape and training hyperparameters must match math's.
        coding = _config_from(CODING_CONFIG)
        math_config = _config()
        self.assertEqual(coding["lora"], math_config["lora"])
        for key in ("epochs", "learning_rate", "max_seq_len", "effective_batch_size"):
            self.assertEqual(coding["training"][key], math_config["training"][key], msg=key)


class TestScienceConfig(unittest.TestCase):
    def test_shipped_science_config_validates(self):
        config = load_config(SCIENCE_CONFIG)
        self.assertEqual(config["adapter"], "science")
        self.assertEqual(config["domain"], "science")
        self.assertEqual(config["base_model"], PINNED_BASE_MODEL)
        self.assertEqual(config["dataset"]["split"], "train")
        self.assertEqual(config["dataset"]["license"], "CC-BY-4.0")

    def test_science_config_matches_math_recipe(self):
        # Adapters meant to be blended differ in data, not recipe:
        # LoRA shape and training hyperparameters must match math's.
        science = _config_from(SCIENCE_CONFIG)
        math_config = _config()
        self.assertEqual(science["lora"], math_config["lora"])
        for key in ("epochs", "learning_rate", "max_seq_len", "effective_batch_size"):
            self.assertEqual(science["training"][key], math_config["training"][key], msg=key)


class TestWritingConfig(unittest.TestCase):
    def test_shipped_writing_config_validates(self):
        config = load_config(WRITING_CONFIG)
        self.assertEqual(config["adapter"], "writing")
        self.assertEqual(config["domain"], "writing")
        self.assertEqual(config["base_model"], PINNED_BASE_MODEL)
        self.assertEqual(config["dataset"]["split"], "train")
        self.assertEqual(config["dataset"]["license"], "CC-BY-SA-3.0")

    def test_writing_config_matches_math_recipe(self):
        # Adapters meant to be blended differ in data, not recipe:
        # LoRA shape and training hyperparameters must match math's.
        writing = _config_from(WRITING_CONFIG)
        math_config = _config()
        self.assertEqual(writing["lora"], math_config["lora"])
        for key in ("epochs", "learning_rate", "max_seq_len", "effective_batch_size"):
            self.assertEqual(writing["training"][key], math_config["training"][key], msg=key)


class TestValidationRules(unittest.TestCase):
    def test_wrong_base_rejected(self):
        data = _config()
        data["base_model"] = "Qwen/Qwen4-35B-A3B"
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_unknown_domain_rejected(self):
        data = _config()
        data["domain"] = "astrology"
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_eval_split_rejected_as_contamination(self):
        for split in ("test", "validation"):
            data = _config()
            data["dataset"]["split"] = split
            with self.assertRaises(ValueError, msg=split):
                validate_config(data)

    def test_missing_license_rejected(self):
        data = _config()
        data["dataset"]["license"] = ""
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_rank_out_of_range_rejected(self):
        for rank in (0, 65, 16.5, True):
            data = _config()
            data["lora"]["rank"] = rank
            with self.assertRaises(ValueError, msg=repr(rank)):
                validate_config(data)

    def test_unknown_target_module_rejected(self):
        data = _config()
        data["lora"]["target_modules"] = ["q_proj", "lm_head"]
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_duplicate_target_module_rejected(self):
        data = _config()
        data["lora"]["target_modules"] = ["q_proj", "q_proj"]
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_learning_rate_out_of_range_rejected(self):
        data = _config()
        data["training"]["learning_rate"] = 0.1
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_wrong_profile_precision_rejected(self):
        data = _config()
        data["training"]["hardware_profiles"]["auraprime_12gb"]["base_precision"] = "bf16"
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_effective_batch_mismatch_rejected(self):
        data = copy.deepcopy(_config())
        data["training"]["hardware_profiles"]["mac_studio_128gb"]["gradient_accumulation_steps"] = 3
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_safety_gate_must_be_required_and_full(self):
        data = _config()
        data["eval_gate"]["safety_gate_threshold"] = 0.9
        with self.assertRaises(ValueError):
            validate_config(data)
        data = _config()
        data["eval_gate"]["required"] = False
        with self.assertRaises(ValueError):
            validate_config(data)

    def test_non_object_config_rejected(self):
        with self.assertRaises(ValueError):
            validate_config(["not", "a", "config"])


if __name__ == "__main__":
    unittest.main()
