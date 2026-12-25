#!/usr/bin/env python3
"""Unit tests for the Astro composer skeleton.

Run from this directory: ``python3 -m unittest test_composer.py``
"""

import unittest

from composer import (
    PINNED_BASE_MODEL,
    format_blend_plan,
    missing_adapter_paths,
    validate_recipe,
)


def _recipe(**overrides):
    recipe = {
        "name": "math-coder",
        "base_model": PINNED_BASE_MODEL,
        "merge": "linear",
        "adapters": [
            {"name": "math", "weight": 0.85, "path": "adapters/math"},
            {"name": "coding", "weight": 1.0, "path": "adapters/coding"},
        ],
    }
    recipe.update(overrides)
    return recipe


class TestValidateRecipe(unittest.TestCase):
    def test_valid_two_adapter_recipe_normalises(self):
        recipe = validate_recipe(_recipe())
        self.assertEqual(recipe["base_model"], PINNED_BASE_MODEL)
        self.assertEqual(recipe["merge"], "linear")
        self.assertEqual([a["name"] for a in recipe["adapters"]], ["math", "coding"])
        self.assertEqual(recipe["adapters"][0]["weight"], 0.85)

    def test_merge_defaults_to_linear_and_path_is_optional(self):
        data = _recipe()
        del data["merge"]
        del data["adapters"][0]["path"]
        recipe = validate_recipe(data)
        self.assertEqual(recipe["merge"], "linear")
        self.assertIsNone(recipe["adapters"][0]["path"])

    def test_wrong_base_model_rejected(self):
        with self.assertRaises(ValueError):
            validate_recipe(_recipe(base_model="Qwen/Qwen3-32B"))

    def test_unimplemented_merge_strategy_rejected(self):
        with self.assertRaises(ValueError):
            validate_recipe(_recipe(merge="ties"))

    def test_negative_weight_rejected(self):
        data = _recipe()
        data["adapters"][0]["weight"] = -0.5
        with self.assertRaises(ValueError):
            validate_recipe(data)

    def test_weight_above_max_rejected(self):
        data = _recipe()
        data["adapters"][0]["weight"] = 2.01
        with self.assertRaises(ValueError):
            validate_recipe(data)

    def test_boundary_weights_accepted(self):
        data = _recipe()
        data["adapters"][0]["weight"] = 0.0
        data["adapters"][1]["weight"] = 2.0
        recipe = validate_recipe(data)
        self.assertEqual(recipe["adapters"][0]["weight"], 0.0)
        self.assertEqual(recipe["adapters"][1]["weight"], 2.0)

    def test_bool_weight_rejected(self):
        data = _recipe()
        data["adapters"][0]["weight"] = True
        with self.assertRaises(ValueError):
            validate_recipe(data)

    def test_duplicate_adapter_rejected(self):
        data = _recipe()
        data["adapters"][1]["name"] = "math"
        with self.assertRaises(ValueError):
            validate_recipe(data)

    def test_empty_adapters_rejected(self):
        with self.assertRaises(ValueError):
            validate_recipe(_recipe(adapters=[]))

    def test_non_object_recipe_rejected(self):
        with self.assertRaises(ValueError):
            validate_recipe(["not", "a", "recipe"])


class TestBlendPlan(unittest.TestCase):
    def test_plan_names_base_adapters_and_weights(self):
        plan = format_blend_plan(validate_recipe(_recipe()))
        self.assertIn(PINNED_BASE_MODEL, plan)
        self.assertIn("MATH", plan)
        self.assertIn("0.85", plan)
        self.assertIn("no harness scores were produced", plan)

    def test_missing_adapter_paths_reported(self):
        import tempfile
        from pathlib import Path

        recipe = validate_recipe(_recipe())
        with tempfile.TemporaryDirectory() as tmp:
            missing = missing_adapter_paths(recipe, Path(tmp))
        self.assertEqual(missing, ["adapters/math", "adapters/coding"])


if __name__ == "__main__":
    unittest.main()
