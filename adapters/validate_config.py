#!/usr/bin/env python3
"""Astro adapter training-config validator (Phase 1).

An adapter config is the contract a training run must follow before
any weights exist: which frozen base, which LoRA shape, which openly
licensed training data, and which eval gate the result must pass.

This validator does exactly three things, and nothing more:

1. Load a config file.
2. Validate it strictly — malformed configs fail loudly with a
   specific message instead of being guessed at.
3. Print a short summary of the validated config.

It does **not** train anything, download data, load a model, or
produce scores. A config that validates is scaffolding for a future
training run on hardware that can run the base model — no number in
a config is a model result.

Safety / integrity rules baked into validation (see
``CONTRIBUTING.md`` and ``docs/BASE-MODEL.md``):

- The base must be the pinned v1 base ``Qwen/Qwen3-8B``. LoRA
  adapters are shape-specific, so an adapter config naming any
  other base — even another registered composer base — fails.
- Training data must name a license and must use a ``train`` split.
  Naming an eval split (``test`` / ``validation`` / ...) fails:
  training on the harness's eval data is benchmark contamination.
- LoRA rank / alpha / dropout and the training hyperparameters are
  range-checked so a typo fails here, not mid-run.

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
KNOWN_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
REQUIRED_HARDWARE_PROFILES = ("auraprime_12gb", "mac_studio_128gb")
# Precision each documented hardware profile must use for the base
# (docs/BASE-MODEL.md fit-check): 4-bit on 12 GB, bf16 on 128 GB.
PROFILE_PRECISIONS = {"auraprime_12gb": "4bit", "mac_studio_128gb": "bf16"}


def _require_number(data: dict, key: str, where: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where}.{key} must be finite")
    return value


def validate_config(data: object) -> dict:
    """Validate raw parsed JSON and return the config unchanged.

    Raises ``ValueError`` with a specific message on any problem —
    callers should surface that message, never guess a fix.
    """
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")

    adapter = data.get("adapter")
    if not isinstance(adapter, str) or not adapter.strip():
        raise ValueError("adapter must be a non-empty string")
    domain = data.get("domain")
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(
            f"domain must be one of {list(SUPPORTED_DOMAINS)}, got {domain!r}"
        )
    if data.get("base_model") != PINNED_BASE_MODEL:
        raise ValueError(
            f"base_model must be the pinned v1 base {PINNED_BASE_MODEL!r} "
            f"(adapters are shape-specific), got {data.get('base_model')!r}"
        )
    if data.get("method") != "lora":
        raise ValueError(f"method must be 'lora', got {data.get('method')!r}")

    lora = data.get("lora")
    if not isinstance(lora, dict):
        raise ValueError("lora must be an object")
    rank = lora.get("rank")
    if isinstance(rank, bool) or not isinstance(rank, int) or not (1 <= rank <= 64):
        raise ValueError(f"lora.rank must be an integer in [1, 64], got {rank!r}")
    alpha = _require_number(lora, "alpha", "lora")
    if alpha <= 0:
        raise ValueError(f"lora.alpha must be positive, got {alpha!r}")
    dropout = _require_number(lora, "dropout", "lora")
    if not (0.0 <= dropout <= 0.5):
        raise ValueError(f"lora.dropout must be in [0.0, 0.5], got {dropout!r}")
    targets = lora.get("target_modules")
    if not isinstance(targets, list) or not targets:
        raise ValueError("lora.target_modules must be a non-empty list")
    unknown = [t for t in targets if t not in KNOWN_TARGET_MODULES]
    if unknown:
        raise ValueError(
            f"lora.target_modules contains unknown modules {unknown}; "
            f"known: {list(KNOWN_TARGET_MODULES)}"
        )
    if len(set(targets)) != len(targets):
        raise ValueError("lora.target_modules must not contain duplicates")

    dataset = data.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be an object")
    for key in ("name", "source", "license"):
        value = dataset.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"dataset.{key} must be a non-empty string")
    if dataset.get("split") != "train":
        raise ValueError(
            "dataset.split must be 'train' — training on an eval split "
            f"is benchmark contamination, got {dataset.get('split')!r}"
        )

    training = data.get("training")
    if not isinstance(training, dict):
        raise ValueError("training must be an object")
    epochs = training.get("epochs")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not (1 <= epochs <= 10):
        raise ValueError(f"training.epochs must be an integer in [1, 10], got {epochs!r}")
    lr = _require_number(training, "learning_rate", "training")
    if not (0.0 < lr <= 0.01):
        raise ValueError(f"training.learning_rate must be in (0, 0.01], got {lr!r}")
    warmup = _require_number(training, "warmup_ratio", "training")
    if not (0.0 <= warmup <= 0.5):
        raise ValueError(f"training.warmup_ratio must be in [0.0, 0.5], got {warmup!r}")
    seq_len = training.get("max_seq_len")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or not (512 <= seq_len <= 8192):
        raise ValueError(f"training.max_seq_len must be an integer in [512, 8192], got {seq_len!r}")

    profiles = training.get("hardware_profiles")
    if not isinstance(profiles, dict):
        raise ValueError("training.hardware_profiles must be an object")
    for profile in REQUIRED_HARDWARE_PROFILES:
        entry = profiles.get(profile)
        if not isinstance(entry, dict):
            raise ValueError(f"training.hardware_profiles.{profile} is required")
        expected = PROFILE_PRECISIONS[profile]
        if entry.get("base_precision") != expected:
            raise ValueError(
                f"training.hardware_profiles.{profile}.base_precision must be "
                f"{expected!r} (docs/BASE-MODEL.md), got {entry.get('base_precision')!r}"
            )
        per_device = entry.get("per_device_batch_size")
        accum = entry.get("gradient_accumulation_steps")
        for key, value in (("per_device_batch_size", per_device), ("gradient_accumulation_steps", accum)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"training.hardware_profiles.{profile}.{key} must be a positive integer"
                )
        effective = training.get("effective_batch_size")
        if isinstance(effective, bool) or not isinstance(effective, int) or effective < 1:
            raise ValueError("training.effective_batch_size must be a positive integer")
        if per_device * accum != effective:
            raise ValueError(
                f"training.hardware_profiles.{profile}: per_device_batch_size "
                f"({per_device}) * gradient_accumulation_steps ({accum}) must "
                f"equal effective_batch_size ({effective})"
            )

    gate = data.get("eval_gate")
    if not isinstance(gate, dict) or gate.get("required") is not True:
        raise ValueError("eval_gate must be an object with required: true")
    threshold = _require_number(gate, "safety_gate_threshold", "eval_gate")
    if threshold != 1.0:
        raise ValueError(
            f"eval_gate.safety_gate_threshold must be 1.0 (the v0 safety "
            f"gate is pass/fail), got {threshold!r}"
        )
    return data


def load_config(path: Path) -> dict:
    """Load and validate a config file; JSON errors fail loudly."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    return validate_config(data)


def format_summary(config: dict) -> str:
    """Render a one-screen summary (a config summary, not scores)."""
    lora = config["lora"]
    dataset = config["dataset"]
    return "\n".join(
        [
            f"ASTRO ADAPTER CONFIG — {config['adapter']}",
            f"base: {config['base_model']}  method: {config['method']}  "
            f"rank: {lora['rank']}  alpha: {lora['alpha']:g}",
            f"data: {dataset['name']} ({dataset['source']}, "
            f"split: {dataset['split']}, license: {dataset['license']})",
            "NOTE: config only — no training was run, no model was "
            "loaded, and no harness scores were produced.",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Astro adapter config validator: validate a "
        "training config and print its summary. Does not train."
    )
    parser.add_argument("config", type=Path, help="adapter config JSON file")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_summary(config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
