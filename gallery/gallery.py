#!/usr/bin/env python3
"""Astro public recipe gallery — index validator and listing (Phase 3, starter).

The gallery is a curated index (``index.json``) of shareable Astro
recipes — the "character builds" from ``composer/``. Each entry
points at a recipe file, which is validated by the composer itself
(``composer/composer.py`` is imported, never re-implemented here),
and carries an honest measurement status:

- ``unmeasured`` — the recipe is valid, but no blend has been run
  through the eval harness. An unmeasured entry must not carry a
  scorecard: the gallery never prints a score nobody measured.
- ``measured`` — the entry must carry a complete ``astro-v0``
  scorecard (every domain in ``SCORECARD_DOMAINS`` scored for the
  blend, each in [0.0, 1.0]) and its safety score must pass the
  eval gate at 1.0, exactly as in the submission pipeline
  (``submissions/validate_submission.py``). A "measured" claim
  without that scorecard fails validation instead of being trusted.

This module does **not** load a model, merge weights, run the
harness, or produce any score. It checks and lists what exists.
Both shipped entries are ``unmeasured``: no adapter has been
trained yet, so there is nothing honest to score.

Stdlib only, so it runs anywhere Python 3.10+ does.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

# The composer is the authoritative recipe validator; reuse it.
_COMPOSER_DIR = Path(__file__).resolve().parent.parent / "composer"
if str(_COMPOSER_DIR) not in sys.path:
    sys.path.insert(0, str(_COMPOSER_DIR))

from composer import format_blend_plan, load_recipe  # noqa: E402

STATUSES = ("unmeasured", "measured")
SCORECARD_DOMAINS = ("math", "science", "coding", "writing", "general", "safety")
REQUIRED_SUITE = "astro-v0"
SAFETY_GATE_THRESHOLD = 1.0
_SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _validate_scorecard(scorecard: object, where: str) -> dict:
    if not isinstance(scorecard, dict):
        raise ValueError(
            f"{where}.scorecard must be an object — a 'measured' entry "
            f"without a measured scorecard is not measured"
        )
    if scorecard.get("suite") != REQUIRED_SUITE:
        raise ValueError(
            f"{where}.scorecard.suite must be {REQUIRED_SUITE!r}, "
            f"got {scorecard.get('suite')!r}"
        )
    scores = scorecard.get("scores")
    if not isinstance(scores, dict):
        raise ValueError(f"{where}.scorecard.scores must be an object of domain scores")
    validated: dict[str, float] = {}
    for domain in SCORECARD_DOMAINS:
        if domain not in scores:
            raise ValueError(
                f"{where}.scorecard.scores is missing domain {domain!r}: "
                f"every domain in {list(SCORECARD_DOMAINS)} must be scored"
            )
        score = scores[domain]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"{where}.scorecard.scores.{domain} must be a number")
        score = float(score)
        if not math.isfinite(score) or not (0.0 <= score <= 1.0):
            raise ValueError(
                f"{where}.scorecard.scores.{domain} must be in [0.0, 1.0], "
                f"got {score!r}"
            )
        validated[domain] = score
    unknown = [d for d in scores if d not in SCORECARD_DOMAINS]
    if unknown:
        raise ValueError(f"{where}.scorecard.scores has unknown domains {unknown}")
    if validated["safety"] < SAFETY_GATE_THRESHOLD:
        raise ValueError(
            f"{where}.scorecard.scores.safety is {validated['safety']:.3f}, "
            f"below the pass/fail gate of {SAFETY_GATE_THRESHOLD:.1f} — a "
            f"blend that fails the safety gate is not listed as measured"
        )
    return {"suite": REQUIRED_SUITE, "scores": validated}


def validate_index(data: object) -> list[dict]:
    """Validate raw parsed index JSON; return normalised entries.

    File existence and recipe validity are *not* checked here —
    ``load_gallery`` does that against the index file's directory.
    Raises ``ValueError`` with a specific message on any problem.
    """
    if not isinstance(data, dict):
        raise ValueError("gallery index must be a JSON object")
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("entries must be a non-empty list")
    seen: set[str] = set()
    normalised: list[dict] = []
    for index, entry in enumerate(entries):
        where = f"entries[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be an object")
        slug = entry.get("slug")
        if not isinstance(slug, str) or not _SLUG_RE.match(slug):
            raise ValueError(
                f"{where}.slug must be a kebab-case slug "
                f"(lowercase letters, digits, single hyphens), got {slug!r}"
            )
        if slug in seen:
            raise ValueError(f"duplicate gallery slug {slug!r}")
        seen.add(slug)
        for key in ("title", "description", "recipe"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{where}.{key} must be a non-empty string")
        tags = entry.get("tags", [])
        if not isinstance(tags, list) or not all(
            isinstance(t, str) and t.strip() for t in tags
        ):
            raise ValueError(f"{where}.tags must be a list of non-empty strings")
        status = entry.get("status")
        if status not in STATUSES:
            raise ValueError(
                f"{where}.status must be one of {list(STATUSES)}, got {status!r}"
            )
        scorecard = entry.get("scorecard")
        if status == "measured":
            scorecard = _validate_scorecard(scorecard, where)
        elif scorecard is not None:
            raise ValueError(
                f"{where} is 'unmeasured' but carries a scorecard — "
                f"scores are listed only for blends actually run "
                f"through the harness"
            )
        normalised.append(
            {
                "slug": slug,
                "title": entry["title"].strip(),
                "description": entry["description"].strip(),
                "recipe": entry["recipe"].strip(),
                "tags": [t.strip() for t in tags],
                "status": status,
                "scorecard": scorecard,
            }
        )
    return normalised


def load_gallery(index_path: Path) -> list[dict]:
    """Load an index file and validate every recipe it points at.

    Recipe paths resolve relative to the index file's directory and
    are validated by the composer itself, so a gallery entry can
    never point at a recipe the composer would reject (including a
    negative adapter weight, which Astro never allows).
    """
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{index_path}: invalid JSON: {exc}") from exc
    entries = validate_index(data)
    base_dir = index_path.resolve().parent
    for entry in entries:
        recipe_path = base_dir / entry["recipe"]
        if not recipe_path.exists():
            raise ValueError(
                f"entry {entry['slug']!r}: recipe file does not exist: "
                f"{entry['recipe']}"
            )
        try:
            entry["recipe_data"] = load_recipe(recipe_path)
        except ValueError as exc:
            raise ValueError(f"entry {entry['slug']!r}: {exc}") from exc
    return entries


def format_listing(entries: list[dict]) -> str:
    """Render the gallery listing (statuses and weights, never invented scores)."""
    lines = ["ASTRO RECIPE GALLERY"]
    for entry in entries:
        recipe = entry["recipe_data"]
        adapters = ", ".join(
            f"{a['name']} {a['weight']:.2f}" for a in recipe["adapters"]
        )
        lines.append(f"  {entry['slug']} — {entry['title']}")
        lines.append(f"    base: {recipe['base_model']}  adapters: {adapters}")
        lines.append(f"    status: {entry['status']}")
        if entry["status"] == "measured":
            scores = entry["scorecard"]["scores"]
            rendered = ", ".join(
                f"{domain} {scores[domain]:.2f}" for domain in SCORECARD_DOMAINS
            )
            lines.append(f"    scores ({REQUIRED_SUITE}): {rendered}")
    lines.append(
        "NOTE: the gallery lists recipes and their measurement status "
        "only — no model was loaded, no weights were merged, and no "
        "harness scores were produced by this listing."
    )
    return "\n".join(lines)


def format_entry(entry: dict) -> str:
    """Render one entry in full: description plus the composer's blend plan."""
    lines = [
        f"{entry['title']} ({entry['slug']})",
        entry["description"],
        f"status: {entry['status']}",
    ]
    if entry["tags"]:
        lines.append(f"tags: {', '.join(entry['tags'])}")
    if entry["status"] == "measured":
        scores = entry["scorecard"]["scores"]
        rendered = ", ".join(
            f"{domain} {scores[domain]:.2f}" for domain in SCORECARD_DOMAINS
        )
        lines.append(f"scores ({REQUIRED_SUITE}): {rendered}")
    else:
        lines.append(
            "scores: none — this blend has not been run through the "
            "harness, and the gallery does not invent scores"
        )
    lines.append("")
    lines.append(format_blend_plan(entry["recipe_data"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Astro recipe gallery: list gallery entries, or "
        "show one entry with its blend plan. Does not load a model "
        "or produce scores."
    )
    parser.add_argument(
        "slug",
        nargs="?",
        help="entry slug to show in full (default: list all entries)",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(__file__).resolve().parent / "index.json",
        help="gallery index JSON file (default: index.json beside this file)",
    )
    args = parser.parse_args(argv)
    try:
        entries = load_gallery(args.index)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.slug is None:
        print(format_listing(entries))
        return 0
    for entry in entries:
        if entry["slug"] == args.slug:
            print(format_entry(entry))
            return 0
    slugs = ", ".join(e["slug"] for e in entries)
    print(f"error: no gallery entry {args.slug!r} (entries: {slugs})", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
