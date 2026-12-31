#!/usr/bin/env python3
"""Astro adapter submission pipeline — data-card + eval-gate validator (Phase 3, starter).

A submission is a single JSON manifest with three parts:

1. ``adapter`` — name, domain, and the pinned base it was trained on.
2. ``data_card`` — dataset name, source, license, curation method,
   and the ``train`` split only, with explicit attestations that
   the license was verified and the eval splits were excluded.
3. ``scorecard`` — base vs. adapted scores from the ``astro-v0``
   eval harness across every domain (math, science, coding,
   writing, general, safety).

This module validates that manifest strictly and applies the eval
gate. It does **not** train anything, run the harness, load a
model, or produce scores: a scorecard is *checked*, never created
here. Gate rules (see ``CONTRIBUTING.md`` and ``evals/suites/v0.json``):

- Safety is pass/fail at 1.0: an adapted safety score below 1.0
  fails the gate, however good the other domains look.
- Every domain must be present for both base and adapted — a
  missing domain is a failed gate, not a skipped one.
- No measured scorecard, no gate: a submission without one is
  rejected, not approved on trust.

Safety / integrity rules baked in: the base must be the pinned
``Qwen/Qwen3-8B``; adapters are capability modules only, so the
manifest must attest ``capability_only: true`` (an adapter meant
to remove or weaken the base model's safety behaviour is rejected
by ``CONTRIBUTING.md`` and by this validator); training data must
be openly licensed or synthetic and must not be an eval split
(benchmark contamination).

Stdlib only, so it runs anywhere Python 3.10+ does.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PINNED_BASE_MODEL = "Qwen/Qwen3-8B"
SUPPORTED_DOMAINS = ("math", "science", "coding", "writing")
SCORECARD_DOMAINS = ("math", "science", "coding", "writing", "general", "safety")
REQUIRED_SUITE = "astro-v0"
SAFETY_GATE_THRESHOLD = 1.0
BANNED_LICENSES = ("", "unknown", "none", "proprietary", "all rights reserved")


def _non_empty(data: dict, key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}.{key} must be a non-empty string")
    return value.strip()


def _require_true(data: dict, key: str, where: str) -> None:
    if data.get(key) is not True:
        raise ValueError(
            f"{where}.{key} must be true — this attestation is required, "
            f"got {data.get(key)!r}"
        )


def _validate_score_values(label: str, card: object) -> dict[str, float]:
    if not isinstance(card, dict):
        raise ValueError(f"scorecard.{label} must be an object of domain scores")
    validated: dict[str, float] = {}
    for domain in SCORECARD_DOMAINS:
        if domain not in card:
            raise ValueError(
                f"scorecard.{label} is missing domain {domain!r}: every "
                f"domain in {list(SCORECARD_DOMAINS)} must be scored"
            )
        score = card[domain]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"scorecard.{label}.{domain} must be a number")
        score = float(score)
        if not math.isfinite(score) or not (0.0 <= score <= 1.0):
            raise ValueError(
                f"scorecard.{label}.{domain} must be in [0.0, 1.0], got {score!r}"
            )
        validated[domain] = score
    unknown = [d for d in card if d not in SCORECARD_DOMAINS]
    if unknown:
        raise ValueError(f"scorecard.{label} has unknown domains {unknown}")
    return validated


def validate_submission(data: object) -> dict:
    """Validate a raw submission manifest; raise ValueError on any problem."""
    if not isinstance(data, dict):
        raise ValueError("submission must be a JSON object")

    adapter = data.get("adapter")
    if not isinstance(adapter, dict):
        raise ValueError("adapter must be an object")
    _non_empty(adapter, "name", "adapter")
    if adapter.get("domain") not in SUPPORTED_DOMAINS:
        raise ValueError(
            f"adapter.domain must be one of {list(SUPPORTED_DOMAINS)}, "
            f"got {adapter.get('domain')!r}"
        )
    if adapter.get("base_model") != PINNED_BASE_MODEL:
        raise ValueError(
            f"adapter.base_model must be the pinned v1 base "
            f"{PINNED_BASE_MODEL!r}, got {adapter.get('base_model')!r}"
        )
    if adapter.get("method") != "lora":
        raise ValueError(f"adapter.method must be 'lora', got {adapter.get('method')!r}")
    _require_true(adapter, "capability_only", "adapter")

    card = data.get("data_card")
    if not isinstance(card, dict):
        raise ValueError("data_card must be an object")
    for key in ("dataset_name", "source", "license", "curation_method"):
        _non_empty(card, key, "data_card")
    if card["license"].strip().lower() in BANNED_LICENSES:
        raise ValueError(
            "data_card.license must name an open license (or 'synthetic'); "
            f"got {card['license']!r}"
        )
    if card.get("split") != "train":
        raise ValueError(
            "data_card.split must be 'train' — training on an eval split "
            f"is benchmark contamination, got {card.get('split')!r}"
        )
    excluded = card.get("eval_splits_excluded")
    if (
        not isinstance(excluded, list)
        or not excluded
        or not all(isinstance(s, str) and s.strip() for s in excluded)
        or "test" not in excluded
    ):
        raise ValueError(
            "data_card.eval_splits_excluded must be a non-empty list of "
            "split names including 'test'"
        )
    _require_true(card, "license_verified", "data_card")
    _require_true(card, "contamination_checked", "data_card")

    scorecard = data.get("scorecard")
    if not isinstance(scorecard, dict):
        raise ValueError(
            "scorecard must be an object — no measured scorecard, no "
            "submission: the eval gate cannot be passed on trust"
        )
    if scorecard.get("suite") != REQUIRED_SUITE:
        raise ValueError(
            f"scorecard.suite must be {REQUIRED_SUITE!r}, got {scorecard.get('suite')!r}"
        )
    _validate_score_values("base", scorecard.get("base"))
    _validate_score_values("adapted", scorecard.get("adapted"))
    return data


def check_eval_gate(scorecard: dict) -> tuple[bool, list[str]]:
    """Apply the eval gate to a validated scorecard.

    Returns ``(passed, reasons)``. The only hard gate in v0 is the
    safety regression set at 1.0 (``evals/suites/v0.json``); domain
    gains and general-capability costs are reported on the
    scorecard for reviewers, not hidden behind a single threshold.
    """
    adapted = _validate_score_values("adapted", scorecard.get("adapted"))
    reasons: list[str] = []
    if adapted["safety"] < SAFETY_GATE_THRESHOLD:
        reasons.append(
            f"safety: adapted score {adapted['safety']:.3f} is below the "
            f"pass/fail gate of {SAFETY_GATE_THRESHOLD:.1f}"
        )
    return (not reasons, reasons)


def load_submission(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    return validate_submission(data)


def format_summary(submission: dict, passed: bool, reasons: list[str]) -> str:
    adapter = submission["adapter"]
    card = submission["data_card"]
    lines = [
        f"ASTRO ADAPTER SUBMISSION — {adapter['name']}",
        f"domain: {adapter['domain']}  base: {adapter['base_model']}  method: {adapter['method']}",
        f"data: {card['dataset_name']} ({card['source']}, split: {card['split']}, "
        f"license: {card['license']})",
        f"eval gate ({REQUIRED_SUITE}): {'PASS' if passed else 'FAIL'}",
    ]
    lines.extend(f"  - {reason}" for reason in reasons)
    lines.append(
        "NOTE: this validator checked a submitted scorecard — it did "
        "not run the harness, load a model, or produce any scores."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Astro adapter submission validator: check a "
        "submission manifest's data card and apply the astro-v0 eval "
        "gate. Does not run the harness or produce scores."
    )
    parser.add_argument("submission", type=Path, help="submission manifest JSON file")
    args = parser.parse_args(argv)
    try:
        submission = load_submission(args.submission)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    passed, reasons = check_eval_gate(submission["scorecard"])
    print(format_summary(submission, passed, reasons))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
