# Astro — Slider Board (core, not a rendered UI)

Phase 2, first item — **core landed 2026-12-30**. This is
scaffolding, not the finished board: `sliderboard.py` is the
board's validated core (slider validation, recipe export, and a
prediction rule), with no rendered interface yet. It does **not**
load a model, merge weights, run the eval harness, or produce any
harness score. The Phase 2 roadmap item stays unchecked until a
local UI renders these sliders, a blend of real trained adapters
exists to export, and merged-model (GGUF) export actually works.

## What the core does

- **Sliders:** one weight per known adapter (`math`, `coding`,
  `science`, `writing` — the four shipped training configs), each
  in **[0.0, 2.0]**, the composer's range. A slider is the LoRA
  scaling coefficient (`../docs/LITERATURE.md`). Negative weights
  are rejected on principle: negating a task vector subtracts a
  capability delta, and Astro adapters are capability-addition
  modules only — never a way to weaken the base model's safety
  behaviour (`../CONTRIBUTING.md`).
- **Recipe export (JSON):** exports a recipe the composer accepts
  unchanged — pinned base `Qwen/Qwen3-8B`, `linear` merge, one
  entry per slider. Adapter `path` is omitted on purpose: the
  composer treats it as optional, and a relative path would only
  be correct from one export location.
- **Predicted scorecard:** a linear estimate,
  `base + sum(weight * (adapter − base))` per domain, clamped to
  [0, 1] — computed **only** from measured scorecards the caller
  supplies (the base model's harness scorecard plus each
  adapter's single-adapter scorecard at weight 1.0). With no
  measured scorecards supplied it refuses to predict rather than
  invent numbers. No adapter has been trained or scored yet, so
  today there is nothing real to supply. Any prediction the board
  prints is labelled **ESTIMATE — not a harness run**.
- **Merged-model export (GGUF):** explicitly unimplemented.
  `--export-gguf` fails with the reason instead of writing a fake
  file: a GGUF is merged weights, and no trained adapter weights
  exist to merge.

## Running it

```bash
cd ui
python3 sliderboard.py --slider math=0.85 --slider coding=1.0
python3 sliderboard.py --slider math=0.85 --export my-build.json --name my-build
python3 -m unittest test_sliderboard.py
```

The exported recipe runs through the composer as-is:

```bash
cd ../composer
python3 composer.py ../ui/my-build.json
```

## Files

- `sliderboard.py` — slider validation, recipe export, measured-only
  prediction, board printer, CLI.
- `test_sliderboard.py` — unit tests for validation, export shape,
  prediction arithmetic and refusal, and the GGUF stub.
