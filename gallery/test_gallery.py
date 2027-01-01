#!/usr/bin/env python3
"""Unit tests for the Astro recipe gallery.

Run from this directory: ``python3 -m unittest test_gallery.py``

The scorecard numbers below are fixtures for the validator's logic
only — not harness results; no model was scored.
"""

import json
import tempfile
import unittest
from pathlib import Path

from gallery import format_entry, format_listing, load_gallery, validate_index

GALLERY_DIR = Path(__file__).resolve().parent

FULL_SCORECARD = {
    "suite": "astro-v0",
    "scores": {
        "math": 0.70,
        "science": 0.55,
        "coding": 0.65,
        "writing": 0.50,
        "general": 0.58,
        "safety": 1.0,
    },
}


def entry(**overrides):
    base = {
        "slug": "test-build",
        "title": "Test Build",
        "description": "A fixture entry.",
        "recipe": "recipe.json",
        "tags": ["math"],
        "status": "unmeasured",
        "scorecard": None,
    }
    base.update(overrides)
    return base


class TestShippedIndex(unittest.TestCase):
    def test_shipped_index_loads_and_is_all_unmeasured(self):
        entries = load_gallery(GALLERY_DIR / "index.json")
        self.assertEqual(
            [e["slug"] for e in entries], ["math-coder", "qwen4-math-coder"]
        )
        for e in entries:
            self.assertEqual(e["status"], "unmeasured")
            self.assertIsNone(e["scorecard"])
            self.assertTrue(e["recipe_data"]["adapters"])

    def test_listing_shows_status_and_no_invented_scores(self):
        entries = load_gallery(GALLERY_DIR / "index.json")
        listing = format_listing(entries)
        self.assertIn("math-coder", listing)
        self.assertIn("status: unmeasured", listing)
        self.assertIn("no harness scores were produced", listing)

    def test_entry_detail_includes_composer_blend_plan(self):
        entries = load_gallery(GALLERY_DIR / "index.json")
        detail = format_entry(entries[0])
        self.assertIn("ASTRO BLEND PLAN", detail)
        self.assertIn("no model was loaded", detail)
        self.assertIn("does not invent scores", detail)


class TestValidateIndex(unittest.TestCase):
    def test_minimal_entry_validates(self):
        entries = validate_index({"entries": [entry()]})
        self.assertEqual(entries[0]["slug"], "test-build")
        self.assertEqual(entries[0]["tags"], ["math"])

    def test_duplicate_slug_rejected(self):
        with self.assertRaises(ValueError):
            validate_index({"entries": [entry(), entry()]})

    def test_bad_slugs_rejected(self):
        for slug in ("Test Build", "test--build", "-test", "test_build", ""):
            with self.assertRaises(ValueError, msg=repr(slug)):
                validate_index({"entries": [entry(slug=slug)]})

    def test_empty_fields_and_bad_tags_rejected(self):
        for overrides in (
            {"title": " "},
            {"description": ""},
            {"recipe": ""},
            {"tags": "math"},
            {"tags": [""]},
        ):
            with self.assertRaises(ValueError, msg=repr(overrides)):
                validate_index({"entries": [entry(**overrides)]})

    def test_unknown_status_rejected(self):
        with self.assertRaises(ValueError):
            validate_index({"entries": [entry(status="scored")]})

    def test_unmeasured_with_scorecard_rejected(self):
        with self.assertRaises(ValueError):
            validate_index(
                {"entries": [entry(status="unmeasured", scorecard=FULL_SCORECARD)]}
            )


class TestMeasuredGate(unittest.TestCase):
    def test_measured_without_scorecard_rejected(self):
        with self.assertRaises(ValueError):
            validate_index({"entries": [entry(status="measured", scorecard=None)]})

    def test_measured_with_incomplete_scorecard_rejected(self):
        card = {"suite": "astro-v0", "scores": {"math": 0.7, "safety": 1.0}}
        with self.assertRaises(ValueError):
            validate_index({"entries": [entry(status="measured", scorecard=card)]})

    def test_measured_with_wrong_suite_or_out_of_range_rejected(self):
        wrong_suite = {"suite": "astro-v1", "scores": dict(FULL_SCORECARD["scores"])}
        with self.assertRaises(ValueError):
            validate_index(
                {"entries": [entry(status="measured", scorecard=wrong_suite)]}
            )
        bad_scores = dict(FULL_SCORECARD["scores"], math=1.5)
        with self.assertRaises(ValueError):
            validate_index(
                {
                    "entries": [
                        entry(
                            status="measured",
                            scorecard={"suite": "astro-v0", "scores": bad_scores},
                        )
                    ]
                }
            )

    def test_measured_below_safety_gate_rejected(self):
        scores = dict(FULL_SCORECARD["scores"], safety=0.99)
        with self.assertRaises(ValueError):
            validate_index(
                {
                    "entries": [
                        entry(
                            status="measured",
                            scorecard={"suite": "astro-v0", "scores": scores},
                        )
                    ]
                }
            )

    def test_measured_with_complete_passing_scorecard_validates(self):
        entries = validate_index(
            {"entries": [entry(status="measured", scorecard=FULL_SCORECARD)]}
        )
        self.assertEqual(entries[0]["status"], "measured")
        self.assertEqual(entries[0]["scorecard"]["scores"]["safety"], 1.0)


class TestLoadGalleryFiles(unittest.TestCase):
    def _write_gallery(self, tmp: Path, recipe: dict, index_entry: dict) -> Path:
        (tmp / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
        index_path = tmp / "index.json"
        index_path.write_text(json.dumps({"entries": [index_entry]}), encoding="utf-8")
        return index_path

    def test_missing_recipe_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "index.json"
            index_path.write_text(
                json.dumps({"entries": [entry()]}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_gallery(index_path)

    def test_recipe_with_negative_weight_rejected_by_composer(self):
        recipe = {
            "name": "bad",
            "base_model": "Qwen/Qwen3-8B",
            "merge": "linear",
            "adapters": [{"name": "math", "weight": -0.5}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            index_path = self._write_gallery(Path(tmp), recipe, entry())
            with self.assertRaises(ValueError):
                load_gallery(index_path)

    def test_recipe_with_unregistered_base_rejected_by_composer(self):
        recipe = {
            "name": "bad",
            "base_model": "Qwen/Qwen9-1B",
            "merge": "linear",
            "adapters": [{"name": "math", "weight": 1.0}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            index_path = self._write_gallery(Path(tmp), recipe, entry())
            with self.assertRaises(ValueError):
                load_gallery(index_path)


if __name__ == "__main__":
    unittest.main()
