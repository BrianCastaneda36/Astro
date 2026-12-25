#!/usr/bin/env python3
"""Astro base-model registry.

Every base model Astro recipes may target is described here, once.
A recipe names a base by its Hugging Face repo id; the composer
validates that id against this registry and fails loudly on anything
unregistered — composing adapters against an unregistered base is
not reproducible, and an adapter trained for one base does not
transfer to another (see ``docs/BASE-MODEL.md``).

Each entry records only facts from the model's official card:

- ``id`` — the Hugging Face repo id recipes must name exactly.
- ``architecture`` — ``"dense"`` or ``"moe"``. This matters: the
  composer's linear blend was designed and documented against a
  dense base. On an MoE base, adapters apply across the shared
  expert and the routed experts, and dense-model blend assumptions
  do **not** carry over silently — MoE entries are therefore marked
  ``experimental`` and the blend plan says so.
- ``total_params`` / ``active_params`` — parameter counts as
  published (for MoE, total is what must be stored and loaded;
  active is what runs per token).
- ``license`` — the license the weights were released under.
- ``context_length`` — native context window in tokens.
- ``hardware_fit`` — planning verdicts for the two machines Astro
  targets (arithmetic from published sizes, never a measured run):
  ``auraprime`` (RTX 5070 Ti, 12 GB VRAM, 32 GB RAM) and
  ``mac_studio_128gb`` (128 GB unified memory). Detail lives in
  ``docs/BASE-MODELS.md``.

Registering a base here is **config-level support only**: it means
recipes may name the base and validate against its facts. It does
not mean any Astro code has loaded, merged, or scored that model.

Stdlib only, so it runs anywhere Python 3.10+ does.
"""

from __future__ import annotations

DEFAULT_BASE_MODEL = "Qwen/Qwen3-8B"

BASE_MODELS: dict[str, dict] = {
    "Qwen/Qwen3-8B": {
        "id": "Qwen/Qwen3-8B",
        "hf_repo": "Qwen/Qwen3-8B",
        "architecture": "dense",
        "total_params": "8.2B",
        "active_params": "8.2B (dense — all parameters run per token)",
        "license": "Apache 2.0",
        "context_length": 32768,
        "experimental": False,
        "hardware_fit": {
            "auraprime": (
                "Fits at 4-bit (Q4_K_M-class, ~4.1 GB nominal) with the "
                "v1 context cap of 8,192; 8-bit is tight at short "
                "context; bf16 does not fit in 12 GB VRAM."
            ),
            "mac_studio_128gb": (
                "Comfortable at bf16 (~16.4 GB) — the reference-precision "
                "machine for this base."
            ),
        },
        "notes": (
            "The pinned v1 base (docs/BASE-MODEL.md). Thinking / "
            "non-thinking switch in a single model. 131,072-token "
            "context is available with YaRN; the native figure above "
            "is what v1 plans against."
        ),
    },
    "Qwen/Qwen4-35B-A3B": {
        "id": "Qwen/Qwen4-35B-A3B",
        "hf_repo": "Qwen/Qwen4-35B-A3B",
        "architecture": "moe",
        "total_params": (
            "~57B on disk (35B main + 20B n-gram embedding table + "
            "2B multi-token-prediction module)"
        ),
        "active_params": "~3B per token",
        "license": "Apache 2.0",
        "context_length": 1048576,
        "experimental": True,
        "hardware_fit": {
            "auraprime": (
                "Does NOT fit in 12 GB VRAM. The ~57B of weights would "
                "need system-RAM offload even at 4-bit — impractical "
                "on this machine; not a v1 target there."
            ),
            "mac_studio_128gb": (
                "Fits comfortably at Q4/Q8 in 128 GB unified memory — "
                "the only one of the two target machines that can "
                "host this base."
            ),
        },
        "notes": (
            "First open-weight Qwen4 model (Qwen Team, Dec 2026; an "
            "official FP8 sibling repo exists). Mixture-of-experts: "
            "256 experts, 8 routed + 1 shared per token. Hybrid "
            "Gated DeltaNet linear attention + Qwen Sparse Attention. "
            "Multimodal input (text/image/video), text output; a "
            "reasoning model by default with effort levels. Day-0 "
            "support in llama.cpp, Ollama, MLX, vLLM, SGLang. "
            "Registered 2026-12-25 at config/validation level only — "
            "no Astro adapter targets it yet and nothing has been "
            "run on it."
        ),
    },
}


def supported_base_models() -> tuple[str, ...]:
    """Return the registered base-model ids, in registry order."""
    return tuple(BASE_MODELS)


def get_base_model(base_id: object) -> dict:
    """Return the registry entry for ``base_id``.

    Raises ``ValueError`` naming the registered bases when the id is
    not registered — callers surface that message, never guess.
    """
    if not isinstance(base_id, str) or base_id not in BASE_MODELS:
        raise ValueError(
            f"base_model must be a registered Astro base, one of "
            f"{list(BASE_MODELS)}, got {base_id!r} (an unregistered "
            f"base is not reproducible, and adapters do not transfer "
            f"between bases)"
        )
    return BASE_MODELS[base_id]
