# Astro — Public Recipe Gallery (index, not a leaderboard)

Phase 3, second item — **index landed 2027-01-01**. This is
scaffolding, not a gallery of finished builds: `gallery.py` loads
and strictly validates a curated index (`index.json`) of shareable
recipes and prints the listing. It does **not** load a model, merge
weights, run the eval harness, or produce any score. The Phase 3
roadmap item stays unchecked until the gallery lists a recipe
backed by real trained adapters with a measured scorecard.

## The honesty rule

Every entry carries a measurement status, and the validator
enforces it:

- **`unmeasured`** — the recipe is valid, but no blend has been run
  through the harness. An unmeasured entry must not carry a
  scorecard: the gallery never prints a score nobody measured.
  Both shipped entries are unmeasured, because no adapter has been
  trained yet.
- **`measured`** — the entry must carry a complete `astro-v0`
  scorecard (all six domains — math, science, coding, writing,
  general, safety — scored for the blend, each in [0.0, 1.0]) and
  its safety score must pass the eval gate at **1.0**, the same
  gate as the submission pipeline (`../submissions/`). A
  "measured" claim without that scorecard fails validation instead
  of being trusted.

## What an entry is

```json
{
  "slug": "math-coder",
  "title": "Math + Coding (example)",
  "description": "What the build is, in plain words.",
  "recipe": "../composer/recipes/two-adapter-example.json",
  "tags": ["math", "coding", "example"],
  "status": "unmeasured",
  "scorecard": null
}
```

The `recipe` path resolves relative to `index.json`, the file must
exist, and the recipe is validated by the composer itself
(`../composer/composer.py` is imported, never re-implemented) — so
an entry can never point at a recipe the composer would reject,
including one with a negative adapter weight. Adapters are
capability-addition modules only; negating a task vector to
subtract capability (or weaken the base model's safety behaviour)
is rejected by the composer and therefore by the gallery
(`../CONTRIBUTING.md`).

Slugs are unique kebab-case identifiers — they are how entries are
linked and looked up, so a duplicate slug fails validation.

## Shipped entries

- **`math-coder`** — the composer's example two-adapter build on
  the pinned `Qwen/Qwen3-8B` (math 0.85, coding 1.0). Unmeasured:
  neither adapter has been trained.
- **`qwen4-math-coder`** — the same shape against the registered
  Qwen4 MoE base, config-level support only; its blend plan prints
  the composer's EXPERIMENTAL marker. Unmeasured.

## Running it

```bash
cd gallery
python3 gallery.py            # list all entries
python3 gallery.py math-coder # one entry, with its blend plan
python3 -m unittest test_gallery.py
```

Exit `0` = listing/entry printed; `2` = index invalid, recipe
invalid or missing, or unknown slug (specific error printed).

## Files

- `gallery.py` — index validation, recipe cross-validation via the
  composer, listing + entry printers, CLI.
- `index.json` — the curated gallery index (the two example
  entries above).
- `test_gallery.py` — unit tests for validation, the measured
  gate, and file/recipe cross-checks. Its scorecard numbers are
  fixtures for the validator's logic only — not harness results;
  no model was scored.
