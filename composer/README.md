# Astro — Composer CLI (skeleton)

Phase 1, third item — **skeleton landed 2026-12-25**. This is
scaffolding, not a working blender: it loads and strictly validates
a recipe and prints the blend plan. It does **not** load a model,
merge weights, run the eval harness, or produce any score. The
Phase 1 roadmap item stays unchecked until a blend of two real
adapters is actually run through the harness and a character sheet
with real scores is printed.

## Recipes

A recipe is a small JSON file — the shareable "character build":

```json
{
  "name": "math-coder-example",
  "base_model": "Qwen/Qwen3-8B",
  "merge": "linear",
  "adapters": [
    {"name": "math", "weight": 0.85, "path": "../../adapters/math"},
    {"name": "coding", "weight": 1.0, "path": "../../adapters/coding"}
  ]
}
```

An example lives at `recipes/two-adapter-example.json`. Its adapter
paths point at the (not yet trained) Phase 1 adapter folders, so
`--check-files` correctly fails on it today — that is the check
working, not a bug.

## Base models

Recipes name a base from the registry in `bases.py` (human version:
`../docs/BASE-MODELS.md`). Two bases are registered:

- **`Qwen/Qwen3-8B`** — the pinned v1 base (dense, Apache 2.0).
  Validation and blend-plan output for it are exactly as they were
  before the registry existed.
- **`Qwen/Qwen4-35B-A3B`** — registered 2026-12-25, config-level
  support only. It is a mixture-of-experts base (~57B total / ~3B
  active, Apache 2.0, 1M-token context), so its blend plans print
  an MoE note — adapters apply across the shared expert and the
  routed experts — and an **EXPERIMENTAL** marker: the linear blend
  was designed against a dense base and MoE adapter composition is
  unvalidated. It also fits only the 128 GB Mac Studio, not
  AuraPrime's 12 GB VRAM. An example recipe is at
  `recipes/qwen4-two-adapter-example.json`. No Qwen4 adapter exists
  yet, and no Qwen4 model has been loaded, merged, or scored.

Any other `base_model` value fails validation with an error listing
the registered bases.

## Validation rules

- `base_model` must be a registered Astro base (see *Base models*
  above): the pinned v1 base `Qwen/Qwen3-8B`
  (`../docs/BASE-MODEL.md`) or `Qwen/Qwen4-35B-A3B`
  (`../docs/BASE-MODELS.md`). Anything else fails loudly.
- `merge` must be `linear`, the only strategy implemented so far.
  `ties` / `dare` (see `../docs/LITERATURE.md`) fail loudly instead
  of silently falling back.
- Each adapter needs a unique non-empty `name` and a numeric
  `weight` in **[0.0, 2.0]**. The weight is the LoRA scaling
  coefficient (the slider). Negative weights are rejected on
  principle: negating a task vector subtracts a capability delta,
  and Astro adapters are capability-addition modules only — never a
  way to weaken the base model's safety behaviour
  (`../CONTRIBUTING.md`).
- `path` is optional in the skeleton; with `--check-files` every
  given path must exist (resolved relative to the recipe file).

## Running it

```bash
cd composer
python3 composer.py recipes/two-adapter-example.json
python3 -m unittest test_composer.py
```

Output is a blend *plan* in character-sheet form (adapter weights
as bars), ending with an explicit note that no model was loaded and
no scores were produced.

## Files

- `composer.py` — recipe loading, validation, blend-plan printer.
- `bases.py` — the base-model registry (facts + hardware fit for
  every base a recipe may name).
- `test_composer.py` — unit tests for validation, the registry,
  and the plans.
- `recipes/two-adapter-example.json` — the example two-adapter
  recipe (Qwen3-8B).
- `recipes/qwen4-two-adapter-example.json` — the same shape against
  the Qwen4 MoE base (plan prints EXPERIMENTAL).
