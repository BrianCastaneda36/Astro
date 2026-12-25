#!/usr/bin/env python3
"""Unit tests for the Astro composer skeleton.

Run from this directory: ``python3 -m unittest test_composer.py``
"""

import unittest

from bases import BASE_MODELS, get_base_model, supported_base_models
from composer import (
    PINNED_BASE_MODEL,
    format_blend_plan,
    missing_adapter_paths,
    validate_recipe,
)

QWEN4_BASE_MODEL = "Qwen/Qwen4-35B-A3B"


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

    def test_qwen3_plan_output_is_byte_for_byte_stable(self):
        # The Qwen3 character sheet predates the base registry; adding
        # Qwen4 must not change a single byte of it.
        plan = format_blend_plan(validate_recipe(_recipe()))
        self.assertEqual(
            plan,
            "ASTRO BLEND PLAN — math-coder\n"
            "base: Qwen/Qwen3-8B  merge: linear\n"
            "        MATH  █████░░░░░░░  0.85\n"
            "      CODING  ██████░░░░░░  1.00\n"
            "NOTE: plan only — no model was loaded, no weights were "
            "merged, and no harness scores were produced.",
        )

    def test_missing_adapter_paths_reported(self):
        import tempfile
        from pathlib import Path

        recipe = validate_recipe(_recipe())
        with tempfile.TemporaryDirectory() as tmp:
            missing = missing_adapter_paths(recipe, Path(tmp))
        self.assertEqual(missing, ["adapters/math", "adapters/coding"])


class TestBaseRegistry(unittest.TestCase):
    def test_registry_holds_both_bases_with_card_facts(self):
        self.assertEqual(
            supported_base_models(), (PINNED_BASE_MODEL, QWEN4_BASE_MODEL)
        )
        qwen3 = BASE_MODELS[PINNED_BASE_MODEL]
        self.assertEqual(qwen3["architecture"], "dense")
        self.assertEqual(qwen3["license"], "Apache 2.0")
        self.assertFalse(qwen3["experimental"])
        qwen4 = BASE_MODELS[QWEN4_BASE_MODEL]
        self.assertEqual(qwen4["architecture"], "moe")
        self.assertEqual(qwen4["hf_repo"], QWEN4_BASE_MODEL)
        self.assertEqual(qwen4["license"], "Apache 2.0")
        self.assertEqual(qwen4["context_length"], 1048576)
        self.assertTrue(qwen4["experimental"])
        for entry in BASE_MODELS.values():
            self.assertIn("auraprime", entry["hardware_fit"])
            self.assertIn("mac_studio_128gb", entry["hardware_fit"])

    def test_unknown_base_lookup_fails_with_registered_list(self):
        with self.assertRaises(ValueError) as ctx:
            get_base_model("Qwen/Qwen3-32B")
        self.assertIn(PINNED_BASE_MODEL, str(ctx.exception))
        self.assertIn(QWEN4_BASE_MODEL, str(ctx.exception))


class TestQwen4Recipes(unittest.TestCase):
    def test_valid_qwen4_recipe_validates(self):
        recipe = validate_recipe(_recipe(base_model=QWEN4_BASE_MODEL))
        self.assertEqual(recipe["base_model"], QWEN4_BASE_MODEL)
        self.assertEqual(recipe["merge"], "linear")
        self.assertEqual([a["name"] for a in recipe["adapters"]], ["math", "coding"])

    def test_qwen4_plan_marks_moe_and_experimental(self):
        plan = format_blend_plan(validate_recipe(_recipe(base_model=QWEN4_BASE_MODEL)))
        self.assertIn(QWEN4_BASE_MODEL, plan)
        self.assertIn("MoE", plan)
        self.assertIn("shared", plan)
        self.assertIn("routed experts", plan)
        self.assertIn("EXPERIMENTAL", plan)
        self.assertIn("no harness scores were produced", plan)

    def test_qwen3_plan_has_no_experimental_marker(self):
        plan = format_blend_plan(validate_recipe(_recipe()))
        self.assertNotIn("EXPERIMENTAL", plan)

    def test_unregistered_base_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            validate_recipe(_recipe(base_model="meta-llama/Llama-3.1-8B"))
        self.assertIn("registered", str(ctx.exception))

    def test_missing_base_model_rejected(self):
        data = _recipe()
        del data["base_model"]
        with self.assertRaises(ValueError):
            validate_recipe(data)


if __name__ == "__main__":
    unittest.main()
