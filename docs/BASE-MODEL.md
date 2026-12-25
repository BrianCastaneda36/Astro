# Astro — Base Model Pin (v1)

Phase 0 fit-check and decision. This pins **one** v1 base so adapter work,
the eval harness, and recipes all target the same frozen model.

> Honesty note: every memory figure below is **arithmetic from the
> published model cards and `config.json`**, not a measured run. No Astro
> model has been loaded or benchmarked yet. The eval harness (next Phase 0
> item) is where measured numbers will come from; until then, treat the
> tables here as planning estimates with the stated margins, not results.

## The pin

**`Qwen/Qwen3-8B`** — the post-trained (instruct) Qwen3 dense model.

| Fact (from the official model card) | Value |
|---|---|
| Parameters | 8.2B (6.95B non-embedding) |
| Layers | 36 |
| Attention | 32 query heads / 8 KV heads (GQA), head_dim 128, hidden 4096 |
| Context | 32,768 tokens native; 131,072 with YaRN |
| Modes | Thinking / non-thinking switch in a single model |
| License | Apache 2.0 |
| Local runtimes named on the card | Ollama, LM Studio, MLX-LM, llama.cpp, KTransformers |

Sources: Hugging Face model cards for `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`,
and `Qwen/Qwen3-32B` (read 2026-12-14); Qwen3 release under Apache 2.0
(Qwen Team, April 2025; technical report arXiv:2505.09388).

## Why this one

- **It is the smallest Qwen3 dense size that fits both target machines
  usefully** (see fit-check below) while keeping real headroom for
  multi-domain adapters. The 4B was considered and kept only as a possible
  smoke-test size: less capability headroom for the math / science /
  coding / writing split Astro exists to measure.
- **One frozen base, two personalities for free:** the thinking /
  non-thinking switch lets the harness score reasoning domains and fast
  general chat against the *same* weights — no second base to maintain.
- **Apache 2.0, matching the repo's own license.** Adapters, recipes, and
  merged exports stay redistributable under clear terms.
- **Adapter reality check:** LoRA adapters are shape-specific — an adapter
  trained on the 8B does **not** transfer to the 14B or 32B. That is
  exactly why v1 pins one size instead of a family.

## Fit-check — AuraPrime, 12 GB VRAM

Weights are parameters × bytes-per-parameter. Real quantized files run
above the nominal figure (scales, embeddings kept at higher precision) —
budget roughly +10–20% on the 4-bit and 8-bit rows.

| Qwen3-8B weights | Nominal size | Fits 12 GB? |
|---|---|---|
| bf16 (2 bytes/param) | 16.4 GB | **No** — weights alone exceed VRAM |
| 8-bit (≈1 byte/param) | 8.2 GB | Tight — short context only (see KV below) |
| 4-bit (≈0.5 byte/param) | 4.1 GB | **Yes** — the v1 default on this machine |

KV cache (bf16, from config: 2 × 36 layers × 8 KV heads × 128 head_dim ×
2 bytes = 144 KiB per token):

| Context | KV cache | 4-bit total (nominal + KV) | 8-bit total (nominal + KV) |
|---|---|---|---|
| 8,192 tokens | ≈1.2 GB | ≈5.3 GB ✅ | ≈9.4 GB ✅ tight |
| 32,768 tokens | ≈4.8 GB | ≈8.9 GB ✅ tight | ≈13.0 GB ❌ |

Plus activations and runtime overhead in every row — not included above.

**AuraPrime ruling:**
- Default: **Q4_K_M-class 4-bit, context capped at 8,192 for v1**
  (comfortable margin; raise the cap only with measured headroom).
- Q8_0 is an option at short context. Full bf16 inference is out.
- Adapter *training* on 12 GB cannot hold a bf16 base either; the 12 GB
  training path is a 4-bit frozen base with LoRA on top (QLoRA-style).
  That is a plan, not a tested claim — the harness phase must verify it.

## Fit-check — Mac Studio, 128 GB unified memory

| Model | bf16 weights | Verdict on 128 GB |
|---|---|---|
| Qwen3-8B (the pin) | 16.4 GB | Comfortable — inference and bf16 LoRA training are memory-plausible (weights + LoRA-only optimizer state; activations still apply) |
| Qwen3-14B | 29.6 GB (14.8B params, 40 layers) | Fits — future tier only |
| Qwen3-32B | 65.6 GB (32.8B params, 64 layers) | Fits on weights + KV (≈8 GB at 32k context, 256 KiB/token) — future tier only |

**Mac Studio ruling:** run the *same pinned 8B* at bf16 for reference
scorecards, so Studio and AuraPrime numbers describe one model at two
precisions — and the harness must report that precision difference, never
blend it away. The 14B / 32B are documented here only so nobody re-litigates
them later: they are **not** v1 bases, and no v1 adapter will target them.

## Considered and rejected for v1

- **Qwen3-30B-A3B (MoE, 30.5B total / 3.3B active):** attractive active
  compute, but ~30.5B of weights to store and load, and MoE LoRA tooling
  adds a second variable before Astro has measured even the simple case.
  Revisit after Phase 1 scorecards exist.
- **Qwen2.5-7B / 14B-Instruct:** mature, but superseded — Qwen's own card
  states Qwen3 surpasses Qwen2.5 instruct models in non-thinking mode and
  QwQ in thinking mode on math, code, and commonsense reasoning. Pinning
  the older generation would date the project on day one.
- **Pinning "the Qwen family" without a size:** rejected outright. A
  recipe that does not name an exact base is not reproducible.

## What this pin locks

1. Harness v0 (next Phase 0 item) scores `Qwen/Qwen3-8B` first, at the
   two sanctioned precisions: 4-bit on 12 GB-class hardware, bf16 on
   128 GB-class hardware.
2. Every adapter in Phase 1 declares `base: Qwen/Qwen3-8B` in its card.
3. Changing the pin is a roadmap decision with a written superseding
   note here — never a silent swap.

## Later note — 2026-12-25 (pin unchanged)

`Qwen/Qwen4-35B-A3B` was registered as a **second** base in the
composer's base-model registry (`composer/bases.py`,
[BASE-MODELS.md](BASE-MODELS.md)) at config/validation level:
recipes may name it, and its blend plans are marked EXPERIMENTAL
(it is an MoE base; the linear blend was designed against this
dense pin). This is **not** a pin change — `Qwen/Qwen3-8B` remains
the v1 base every Phase 1 adapter targets, and no model of either
generation has been loaded, merged, or scored yet.

*Safety note (unchanged): the base stays frozen and its safety behaviour
stays intact. Adapters are capability modules only — see
`CONTRIBUTING.md`.*
