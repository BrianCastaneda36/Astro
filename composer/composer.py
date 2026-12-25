#!/usr/bin/env python3
"""Astro composer CLI — skeleton (Phase 1).

A *recipe* is a small JSON file naming the pinned base model and a
list of capability adapters with slider weights (LoRA scaling
coefficients — see ``docs/LITERATURE.md`` section 2: a slider is the
coefficient ``lambda`` in ``theta = theta_pre + lambda * tau``).

This skeleton does exactly three things, and nothing more:

1. Load a recipe file.
2. Validate it strictly — malformed recipes fail loudly with a
   specific message instead of being guessed at.
3. Print the blend plan (the adapters and weights that *would* be
   composed, in character-sheet form).

It does **not** load a model, merge weights, or produce scores.
Blending, harness runs, and scorecards arrive only when real
adapters exist and a machine that can run the recipe's base model
runs them — no number printed by this file is a model result.

Safety rules baked into validation (see ``CONTRIBUTING.md``):

- Weights are capability-addition coefficients only: each weight
  must be in ``[0.0, 2.0]``. A negative weight would *subtract* an
  adapter's delta (task-vector negation), which Astro never uses —
  adapters are capability modules, never a way to remove the base
  model's safety behaviour.
- The only merge strategy the skeleton accepts is ``linear`` (the
  design's first strategy). ``ties`` / ``dare`` are documented
  future options in the literature map; naming one fails instead
  of silently falling back to a linear blend.
- The base model must be a registered Astro base (``bases.py``):
  the pinned v1 base ``Qwen/Qwen3-8B`` (``docs/BASE-MODEL.md``) or
  ``Qwen/Qwen4-35B-A3B`` (registered 2026-12-25, config-level
  support — see ``docs/BASE-MODELS.md``). An unregistered base
  fails instead of composing adapters trained for another model.
  Qwen4 is a mixture-of-experts base: its blend plans are marked
  EXPERIMENTAL, because the linear blend was designed against a
  dense base and MoE adapter composition is unvalidated.

Stdlib only, so it runs anywhere Python 3.10+ does.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from bases import DEFAULT_BASE_MODEL, get_base_model

# The pinned v1 base (docs/BASE-MODEL.md) — still the default base.
# Other registered bases live in bases.py; this name is kept because
# existing recipes and tests refer to it.
PINNED_BASE_MODEL = DEFAULT_BASE_MODEL
SUPPORTED_MERGE_STRATEGIES = ("linear",)
MIN_WEIGHT = 0.0
MAX_WEIGHT = 2.0


def validate_recipe(data: object) -> dict:
    """Validate raw parsed JSON and return a normalised recipe.

    Raises ``ValueError`` with a specific message on any problem —
    callers should surface that message, never guess a fix.
    """
    if not isinstance(data, dict):
        raise ValueError("recipe must be a JSON object")
    base_model = data.get("base_model")
    # Raises ValueError with the registered-base list when unknown.
    get_base_model(base_model)
    merge = data.get("merge", "linear")
    if merge not in SUPPORTED_MERGE_STRATEGIES:
        raise ValueError(
            f"merge must be one of {list(SUPPORTED_MERGE_STRATEGIES)}, "
            f"got {merge!r} (ties/dare are not implemented yet)"
        )
    adapters = data.get("adapters")
    if not isinstance(adapters, list) or not adapters:
        raise ValueError("adapters must be a non-empty list")
    seen: set[str] = set()
    normalised: list[dict] = []
    for index, entry in enumerate(adapters):
        where = f"adapters[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be an object")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where}.name must be a non-empty string")
        name = name.strip()
        if name in seen:
            raise ValueError(f"duplicate adapter name {name!r}")
        seen.add(name)
        weight = entry.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"{where}.weight must be a number")
        weight = float(weight)
        if not math.isfinite(weight) or not (MIN_WEIGHT <= weight <= MAX_WEIGHT):
            raise ValueError(
                f"{where}.weight must be between {MIN_WEIGHT} and "
                f"{MAX_WEIGHT} inclusive (negative weights would subtract "
                f"a capability delta and are never allowed), got {weight!r}"
            )
        path = entry.get("path")
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError(f"{where}.path must be a non-empty string if given")
        normalised.append(
            {"name": name, "weight": weight, "path": path.strip() if path else None}
        )
    name_value = data.get("name")
    if name_value is not None and (
        not isinstance(name_value, str) or not name_value.strip()
    ):
        raise ValueError("name must be a non-empty string if given")
    return {
        "name": name_value.strip() if isinstance(name_value, str) else None,
        "base_model": base_model,
        "merge": merge,
        "adapters": normalised,
    }


def load_recipe(path: Path) -> dict:
    """Load and validate a recipe file; JSON errors fail loudly."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    return validate_recipe(data)


def missing_adapter_paths(recipe: dict, base_dir: Path) -> list[str]:
    """Return recipe adapter paths that do not exist under ``base_dir``."""
    missing = []
    for adapter in recipe["adapters"]:
        if adapter["path"] and not (base_dir / adapter["path"]).exists():
            missing.append(adapter["path"])
    return missing


def format_blend_plan(recipe: dict) -> str:
    """Render the blend plan in character-sheet form (a plan, not scores).

    For the dense pinned base the output is exactly the original
    character sheet. For an MoE base the plan additionally states,
    before any adapter line, how adapters would apply to that
    architecture and that the blend is EXPERIMENTAL — dense-model
    blend assumptions are never carried over silently.
    """
    title = recipe["name"] or "unnamed recipe"
    lines = [
        f"ASTRO BLEND PLAN — {title}",
        f"base: {recipe['base_model']}  merge: {recipe['merge']}",
    ]
    base = get_base_model(recipe["base_model"])
    if base["architecture"] == "moe":
        lines.append(
            "architecture: MoE — adapters apply across the shared "
            "expert and the routed experts, not to a single dense "
            "stack"
        )
        lines.append(
            "STATUS: EXPERIMENTAL — this blend targets an MoE base; "
            "the linear blend was designed and documented against a "
            "dense base, and MoE adapter composition is unvalidated"
        )
    for adapter in recipe["adapters"]:
        bar = "█" * round(adapter["weight"] / MAX_WEIGHT * 12)
        bar += "░" * (12 - len(bar))
        lines.append(
            f"  {adapter['name'].upper():>10}  {bar}  {adapter['weight']:.2f}"
        )
    lines.append(
        "NOTE: plan only — no model was loaded, no weights were merged, "
        "and no harness scores were produced."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Astro composer (skeleton): validate a recipe and "
        "print its blend plan. Does not load a model or produce scores."
    )
    parser.add_argument("recipe", type=Path, help="recipe JSON file")
    parser.add_argument(
        "--check-files",
        action="store_true",
        help="also fail if an adapter path in the recipe does not exist "
        "(paths are resolved relative to the recipe file's directory)",
    )
    args = parser.parse_args(argv)
    try:
        recipe = load_recipe(args.recipe)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.check_files:
        missing = missing_adapter_paths(recipe, args.recipe.parent)
        if missing:
            for path in missing:
                print(f"error: adapter path does not exist: {path}", file=sys.stderr)
            return 2
    print(format_blend_plan(recipe))
    return 0


if __name__ == "__main__":
    sys.exit(main())
