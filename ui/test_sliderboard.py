#!/usr/bin/env python3
"""Unit tests for the Astro slider-board core.

Run from this directory: ``python3 -m unittest test_sliderboard.py``
"""

import unittest

from sliderboard import (
    KNOWN_ADAPTERS,
    PINNED_BASE_MODEL,
    export_gguf,
    export_recipe,
    format_board,
    predict_scorecard,
    validate_sliders,
)

BASE = {"math": 0.50, "general": 0.60, "safety": 1.00}
ADAPTERS = {
    "math": {"math": 0.70, "general": 0.55, "safety": 1.00},
    "coding": {"math": 0.52, "general": 0.58, "safety": 1.00},
}


class TestValidateSliders(unittest.TestCase):
    def test_mapping_and_list_forms_validate(self):
        self.assertEqual(
            validate_sliders({"math": 0.85}),
            [{"name": "math", "weight": 0.85}],
        )
        sliders = validate_sliders(
            [{"name": name, "weight": 1.0} for name in KNOWN_ADAPTERS]
        )
        self.assertEqual(len(sliders), 4)

    def test_unknown_adapter_rejected(self):
        with self.assertRaises(ValueError):
            validate_sliders({"astrology": 1.0})

    def test_negative_and_over_max_weights_rejected(self):
        for weight in (-0.1, 2.01, float("nan"), True, "1.0"):
            with self.assertRaises(ValueError, msg=repr(weight)):
                validate_sliders({"math": weight})

    def test_duplicate_and_empty_rejected(self):
        with self.assertRaises(ValueError):
            validate_sliders(
                [{"name": "math", "weight": 1.0}, {"name": "math", "weight": 0.5}]
            )
        with self.assertRaises(ValueError):
            validate_sliders({})


class TestExportRecipe(unittest.TestCase):
    def test_recipe_shape_matches_composer_contract(self):
        recipe = export_recipe([{"name": "math", "weight": 0.85}], name="test-build")
        self.assertEqual(recipe["name"], "test-build")
        self.assertEqual(recipe["base_model"], PINNED_BASE_MODEL)
        self.assertEqual(recipe["merge"], "linear")
        self.assertEqual(recipe["adapters"], [{"name": "math", "weight": 0.85}])
        # Paths are omitted: the composer treats them as optional, and
        # a relative path would only be right from one location.
        self.assertNotIn("path", recipe["adapters"][0])


class TestPredictScorecard(unittest.TestCase):
    def test_no_measured_scores_no_prediction(self):
        sliders = [{"name": "math", "weight": 1.0}]
        with self.assertRaises(ValueError):
            predict_scorecard(None, ADAPTERS, sliders)
        with self.assertRaises(ValueError):
            predict_scorecard(BASE, None, sliders)

    def test_missing_adapter_scorecard_rejected(self):
        sliders = [{"name": "science", "weight": 1.0}]
        with self.assertRaises(ValueError):
            predict_scorecard(BASE, ADAPTERS, sliders)

    def test_linear_estimate_arithmetic(self):
        # weight 1.0 reproduces the measured single-adapter scores;
        # weight 0.5 lands halfway between base and adapter.
        full = predict_scorecard(BASE, ADAPTERS, [{"name": "math", "weight": 1.0}])
        self.assertAlmostEqual(full["math"], 0.70)
        self.assertAlmostEqual(full["general"], 0.55)
        half = predict_scorecard(BASE, ADAPTERS, [{"name": "math", "weight": 0.5}])
        self.assertAlmostEqual(half["math"], 0.60)

    def test_estimate_clamps_to_unit_range(self):
        predicted = predict_scorecard(
            BASE, ADAPTERS, [{"name": "math", "weight": 2.0}, {"name": "coding", "weight": 2.0}]
        )
        for score in predicted.values():
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_out_of_range_and_unknown_domain_scores_rejected(self):
        with self.assertRaises(ValueError):
            predict_scorecard({"math": 1.5}, ADAPTERS, [{"name": "math", "weight": 1.0}])
        with self.assertRaises(ValueError):
            predict_scorecard({"astrology": 0.5}, ADAPTERS, [{"name": "math", "weight": 1.0}])


class TestBoardAndGguf(unittest.TestCase):
    def test_board_without_scores_says_unavailable(self):
        board = format_board([{"name": "math", "weight": 0.85}])
        self.assertIn("unavailable", board)
        self.assertIn("does not invent scores", board)
        self.assertIn("no harness scores were produced", board)

    def test_board_with_prediction_labels_it_estimate(self):
        predicted = predict_scorecard(BASE, ADAPTERS, [{"name": "math", "weight": 1.0}])
        board = format_board([{"name": "math", "weight": 1.0}], predicted)
        self.assertIn("ESTIMATE", board)
        self.assertIn("not a harness run", board)

    def test_gguf_export_is_explicitly_unimplemented(self):
        with self.assertRaises(NotImplementedError):
            export_gguf()


if __name__ == "__main__":
    unittest.main()
