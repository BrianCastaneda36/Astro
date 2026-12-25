# Astro — Base Models (registry)

Every base a recipe may name, in one place. The machine-readable
source of truth is `composer/bases.py`; this document is the human
version, with the fit-checks. The **v1 pin stays
`Qwen/Qwen3-8B`** — see [BASE-MODEL.md](BASE-MODEL.md) for the pin
decision itself. Registering a second base does not move the pin,
and no adapter targets the second base yet.

> Honesty note: every figure below is from the models' official
> cards (arithmetic, not measurement). **No Astro code has loaded,
> merged, or scored either Qwen4 model variant — or, to date, any
> model at all.** "Support" in this document means config-level
> support only, defined at the bottom.

## The registered bases

| | `Qwen/Qwen3-8B` (pinned v1 base) | `Qwen/Qwen4-35B-A3B` (registered 2026-12-25) |
|---|---|---|
| Generation | Qwen3 (Apr 2025) | Qwen4 (Dec 2026) — first open-weight Qwen4 |
| Architecture | Dense | Mixture-of-experts (MoE) |
| Parameters | 8.2B total, all active per token | ~57B total on disk — 35B main + 20B n-gram embedding table + 2B multi-token-prediction module; ~3B active per token |
| Experts | — | 256 (8 routed + 1 shared per token) |
| Attention | GQA (32 Q / 8 KV heads) | Hybrid: Gated DeltaNet linear attention + Qwen Sparse Attention |
| Context | 32,768 native (131,072 with YaRN) | 1,048,576 native |
| Input / output | Text | Text, image, video in; text out |
| Behaviour | Thinking / non-thinking switch | Reasoning model by default, with effort levels |
| License | Apache 2.0 | Apache 2.0 |
| Local runtimes | Ollama, LM Studio, MLX-LM, llama.cpp, KTransformers | Day-0: llama.cpp, Ollama, MLX, vLLM, SGLang (an official FP8 sibling repo also exists) |

Sources: Hugging Face model cards for `Qwen/Qwen3-8B` (read
2026-12-14, see BASE-MODEL.md) and `Qwen/Qwen4-35B-A3B` plus the
Hugging Face Qwen4 launch post (Dec 2026).

## Fit-check — AuraPrime (RTX 5070 Ti, 12 GB VRAM, 32 GB RAM)

- **Qwen3-8B:** fits at 4-bit (Q4_K_M-class, ~4.1 GB nominal) with
  the v1 context cap of 8,192; 8-bit is tight at short context;
  bf16 does not fit. Full arithmetic in
  [BASE-MODEL.md](BASE-MODEL.md).
- **Qwen4-35B-A3B:** **does not fit.** ~57B of weights is ~28 GB
  even at a nominal 4-bit, before the KV cache — more than double
  the VRAM. The only way to run it here would be system-RAM offload
  across 32 GB of RAM, which is impractical as a working target.
  Qwen4 is **not** an AuraPrime target; adapters for it would be
  trained and scored elsewhere.

## Fit-check — Mac Studio, 128 GB unified memory (planned)

- **Qwen3-8B:** comfortable at bf16 (~16.4 GB) — the
  reference-precision machine for the pinned base.
- **Qwen4-35B-A3B:** fits comfortably at Q4/Q8 — roughly 30–57 GB
  of weights depending on precision, leaving real headroom in
  128 GB for KV cache at long (though not full 1M-token) context.
  This is the only one of the two target machines that can host
  the Qwen4 base, so any future Qwen4 scorecard would come from
  the Studio.

## The MoE caveat (read before writing a Qwen4 recipe)

The composer's `linear` blend — and the literature behind it
([LITERATURE.md](LITERATURE.md)) — was designed and reasoned about
against a **dense** base, where an adapter's delta applies to one
weight stack. On Qwen4's MoE, an adapter applies across the shared
expert and the routed experts, and whether dense-model blend
behaviour (interference, usable weight ranges) carries over is an
open question Astro has not measured. The composer therefore marks
every Qwen4 blend plan **EXPERIMENTAL**. That marker is the honest
state of the art for this project, not boilerplate: treat a Qwen4
plan as a hypothesis to test on the Studio, never as a result.

Safety is unchanged by the new base: adapters are capability
modules only, weights stay in [0.0, 2.0], and nothing in the
registry or the composer subtracts or weakens base-model safety
behaviour (see [../CONTRIBUTING.md](../CONTRIBUTING.md)).

## What "support" means today

Config/validation level, exactly:

1. `composer/bases.py` describes both bases (architecture, sizes,
   license, context, hardware fit).
2. The composer accepts a recipe naming either registered base and
   rejects any other base with an error listing the registered
   ones. Qwen3-8B recipe validation and blend-plan output are
   unchanged, byte for byte.
3. Qwen4 blend plans print the MoE note and the EXPERIMENTAL
   marker described above.

It does **not** mean: a Qwen4 model has been downloaded, loaded,
merged with adapters, or scored; that any adapter exists for
Qwen4; or that the eval harness has run against it. Those steps
need the 128 GB Studio and real adapters, and the roadmap will
only credit them when they actually happen.
