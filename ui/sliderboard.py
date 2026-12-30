#!/usr/bin/env python3
"""Astro slider board — core (Phase 2, starter).

The slider board is where a user sets one weight per capability
adapter, sees what that blend is *predicted* to do, and exports the
blend as a shareable composer recipe. This module is the board's
tested core, not a rendered UI: it does exactly three things.

1. Validate slider settings strictly — one weight per known
   adapter, each in ``[0.0, 2.0]`` (the composer's range; a slider
   is the LoRA scaling coefficient from ``docs/LITERATURE.md``).
2. Export a composer-compatible recipe JSON (pinned base, linear
   merge) that ``composer/composer.py`` accepts unchanged.
3. Compute a *predicted* scorecard — but only from measured
   scorecards the caller supplies (a base scorecard and, per
   adapter, a single-adapter scorecard measured through the eval
   harness at weight 1.0). The prediction is the linear estimate
   ``base + sum(weight * (adapter - base))`` per domain, clamped to
   ``[0.0, 1.0]``. With no measured scorecards supplied it refuses
   to predict: an invented scorecard is exactly the toy-that-lies
   the roadmap warns against, and no adapter has been trained or
   scored yet, so today every prediction call without supplied
   measurements fails loudly instead of printing a number.

It does **not** load a model, merge weights, run the harness, or
export a merged model. GGUF export is explicitly unimplemented
(``export_gguf`` raises): a GGUF file is merged weights, and no
trained adapter weights exist to merge.

Safety rules baked in (see ``CONTRIBUTING.md``): slider weights are
capability-addition coefficients only — negative weights, which
would subtract an adapter's delta, are rejected exactly as the
composer rejects them.

Stdlib only, so it runs anywhere Python 3.10+ does.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PINNED_BASE_MODEL = "Qwen/Qwen3-8B"
KNOWN_ADAPTERS = ("math", "coding", "science", "writing")
DOMAINS = ("math", "science", "coding", "writing", "general", "safety")
MIN_WEIGHT = 0.0
MAX_WEIGHT = 2.0


def _validate_weight(name: object, weight: object) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(f"slider {name!r}: weight must be a number")
    weight = float(weight)
    if not math.isfinite(weight) or not (MIN_WEIGHT <= weight <= MAX_WEIGHT):
        raise ValueError(
            f"slider {name!r}: weight must be between {MIN_WEIGHT} and "
            f"{MAX_WEIGHT} inclusive (negative weights would subtract a "
            f"capability delta and are never allowed), got {weight!r}"
        )
    return weight


def validate_sliders(data: object) -> list[dict]:
    """Validate slider settings and return a normalised list.

    Accepts either a mapping ``{adapter: weight}`` or a list of
    ``{"name": ..., "weight": ...}`` objects. Raises ``ValueError``
    with a specific message on any problem.
    """
    if isinstance(data, dict):
        entries = [{"name": k, "weight": v} for k, v in data.items()]
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError("sliders must be an object or a list of {name, weight}")
    if not entries:
        raise ValueError("at least one slider is required")
    seen: set[str] = set()
    normalised: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each slider must be an object with name and weight")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("each slider name must be a non-empty string")
        name = name.strip()
        if name not in KNOWN_ADAPTERS:
            raise ValueError(
                f"unknown adapter {name!r}: known adapters are "
                f"{list(KNOWN_ADAPTERS)} (one per shipped training config)"
            )
        if name in seen:
            raise ValueError(f"duplicate slider for adapter {name!r}")
        seen.add(name)
        normalised.append({"name": name, "weight": _validate_weight(name, entry.get("weight"))})
    return normalised


def export_recipe(sliders: list[dict], name: str | None = None) -> dict:
    """Return a composer-compatible recipe dict for validated sliders.

    Adapter ``path`` is omitted on purpose: the composer treats it
    as optional, and a path that is only correct relative to one
    export location would be wrong everywhere else.
    """
    sliders = validate_sliders(sliders)
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("recipe name must be a non-empty string if given")
    recipe: dict = {
        "base_model": PINNED_BASE_MODEL,
        "merge": "linear",
        "adapters": [{"name": s["name"], "weight": s["weight"]} for s in sliders],
    }
    if name is not None:
        recipe = {"name": name.strip(), **recipe}
    return recipe


def _validate_scorecard(label: str, card: object) -> dict[str, float]:
    if not isinstance(card, dict) or not card:
        raise ValueError(f"{label} scorecard must be a non-empty object of domain scores")
    validated: dict[str, float] = {}
    for domain, score in card.items():
        if domain not in DOMAINS:
            raise ValueError(f"{label}: unknown domain {domain!r}; domains are {list(DOMAINS)}")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"{label}: score for {domain!r} must be a number")
        score = float(score)
        if not math.isfinite(score) or not (0.0 <= score <= 1.0):
            raise ValueError(f"{label}: score for {domain!r} must be in [0.0, 1.0], got {score!r}")
        validated[domain] = score
    return validated


def predict_scorecard(
    base_scores: object, adapter_scores: object, sliders: list[dict]
) -> dict[str, float]:
    """Linear predicted scorecard from *measured* scorecards only.

    ``base_scores`` is the base model's measured harness scorecard
    and ``adapter_scores`` maps each slider's adapter name to that
    adapter's measured single-adapter scorecard at weight 1.0.
    Either one missing raises ``ValueError`` — there is no default
    and no fallback number. The result is an estimate, never a
    harness result; callers must label it as one.
    """
    if base_scores is None or adapter_scores is None:
        raise ValueError(
            "no measured scorecard supplied: a prediction needs the base "
            "model's measured harness scores and each adapter's measured "
            "scores — refusing to invent one"
        )
    sliders = validate_sliders(sliders)
    base = _validate_scorecard("base", base_scores)
    if not isinstance(adapter_scores, dict):
        raise ValueError("adapter scorecards must be an object keyed by adapter name")
    per_adapter: dict[str, dict[str, float]] = {}
    for slider in sliders:
        name = slider["name"]
        if name not in adapter_scores:
            raise ValueError(f"no measured scorecard supplied for adapter {name!r}")
        per_adapter[name] = _validate_scorecard(name, adapter_scores[name])
    predicted: dict[str, float] = {}
    for domain, base_score in base.items():
        estimate = base_score
        for slider in sliders:
            card = per_adapter[slider["name"]]
            if domain in card:
                estimate += slider["weight"] * (card[domain] - base_score)
        predicted[domain] = min(1.0, max(0.0, estimate))
    return predicted


def export_gguf(*_args: object, **_kwargs: object) -> None:
    """Merged-model (GGUF) export — deliberately unimplemented."""
    raise NotImplementedError(
        "GGUF export is not implemented: it requires merged weights from "
        "trained adapters, and no Astro adapter has been trained yet"
    )


def format_board(sliders: list[dict], predicted: dict[str, float] | None = None) -> str:
    """Render the board: slider bars, then the prediction state."""
    sliders = validate_sliders(sliders)
    lines = ["ASTRO SLIDER BOARD", f"base: {PINNED_BASE_MODEL}  merge: linear"]
    for slider in sliders:
        bar = "█" * round(slider["weight"] / MAX_WEIGHT * 12)
        bar += "░" * (12 - len(bar))
        lines.append(f"  {slider['name'].upper():>10}  {bar}  {slider['weight']:.2f}")
    if predicted is None:
        lines.append(
            "predicted scorecard: unavailable — no measured harness "
            "scorecard was supplied, and Astro does not invent scores."
        )
    else:
        lines.append("predicted scorecard (ESTIMATE from measured scorecards, not a harness run):")
        for domain in DOMAINS:
            if domain in predicted:
                lines.append(f"  {domain:>10}  {predicted[domain]:.3f}")
    lines.append("NOTE: no model was loaded, no weights were merged, and no harness scores were produced.")
    return "\n".join(lines)


def _parse_slider_args(raw: list[str]) -> list[dict]:
    sliders = []
    for item in raw:
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"slider {item!r} must be written NAME=WEIGHT")
        try:
            weight = float(value)
        except ValueError:
            raise ValueError(f"slider {item!r}: weight {value!r} is not a number") from None
        sliders.append({"name": name.strip(), "weight": weight})
    return sliders


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Astro slider board (core): validate sliders, print the "
        "board, and optionally export a composer recipe. Does not load a "
        "model or produce harness scores."
    )
    parser.add_argument("--slider", action="append", default=[], metavar="NAME=WEIGHT",
                        help="adapter slider, repeatable (e.g. --slider math=0.85)")
    parser.add_argument("--name", help="recipe name for --export")
    parser.add_argument("--export", type=Path, help="write the composer recipe JSON to this path")
    parser.add_argument("--scores", type=Path,
                        help="JSON file with measured scorecards: {\"base\": {...}, \"adapters\": {name: {...}}}")
    parser.add_argument("--export-gguf", action="store_true",
                        help="request merged-model GGUF export (not implemented)")
    args = parser.parse_args(argv)
    if args.export_gguf:
        try:
            export_gguf()
        except NotImplementedError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    try:
        sliders = validate_sliders(_parse_slider_args(args.slider))
        predicted = None
        if args.scores:
            data = json.loads(args.scores.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("scores file must be a JSON object")
            predicted = predict_scorecard(data.get("base"), data.get("adapters"), sliders)
        if args.export:
            recipe = export_recipe(sliders, name=args.name)
            args.export.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_board(sliders, predicted))
    if args.export:
        print(f"recipe exported: {args.export}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
