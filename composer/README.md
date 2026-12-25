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

## Validation rules

- `base_model` must be the pinned v1 base, `Qwen/Qwen3-8B`
  (`../docs/BASE-MODEL.md`).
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
- `test_composer.py` — unit tests for validation and the plan.
- `recipes/two-adapter-example.json` — the example two-adapter recipe.
