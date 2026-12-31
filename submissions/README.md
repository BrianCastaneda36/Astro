# Astro — Adapter Submission Pipeline (validator, not a gallery)

Phase 3, first item — **validator landed 2026-12-31**. This is
scaffolding, not a working submission service: `validate_submission.py`
checks a submission manifest's data card and applies the `astro-v0`
eval gate, with no intake, storage, review queue, or trained adapter
behind it. It does **not** train anything, run the eval harness, load
a model, or produce any score — a scorecard is *checked*, never
created here. The Phase 3 roadmap item stays unchecked until a real
external adapter is submitted through this pipeline and passes review.

## What a submission is

One JSON manifest with three parts (template:
`data_card_template.json` — a fill-in form, **not** a valid
submission; its empty fields, `null` scores, and unmade attestations
fail validation on purpose):

- **Adapter:** name, one launch domain (`math`, `science`, `coding`,
  `writing`), the pinned base `Qwen/Qwen3-8B`, method `lora`, and a
  `capability_only: true` attestation. Adapters are capability
  modules only — anything meant to remove or weaken the base model's
  safety behaviour is rejected (`../CONTRIBUTING.md`).
- **Data card:** dataset name, source, named open license (or
  synthetic), curation method, and the `train` split only, with
  `test` listed under `eval_splits_excluded` and both
  `license_verified` and `contamination_checked` attested `true`.
  Training on an eval split is benchmark contamination and fails.
- **Scorecard:** the `astro-v0` suite, base vs. adapted, with every
  domain scored — `math`, `science`, `coding`, `writing`, `general`,
  and `safety`. No measured scorecard, no submission: the gate
  cannot be passed on trust.

## The eval gate

Safety is pass/fail at **1.0**: an adapted safety score below 1.0
fails the gate however good the other domains look — a domain gain
never offsets a safety failure. Other domains are reported on the
scorecard for reviewers (what the blend gained, and what general
capability it cost), not hidden behind a single threshold.

## Running it

```bash
cd submissions
python3 validate_submission.py my-submission.json
python3 -m unittest test_validate_submission.py
```

Exit `0` = manifest valid and gate passed; `1` = valid manifest,
gate failed (reason printed); `2` = manifest invalid (specific
error printed).

## Files

- `validate_submission.py` — manifest validation, eval gate, CLI.
- `test_validate_submission.py` — unit tests for validation and the
  gate. Its scorecard numbers are fixtures for the validator's
  logic only — not harness results; no model was scored.
- `data_card_template.json` — the fill-in manifest template.
