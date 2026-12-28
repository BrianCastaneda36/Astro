# Astro — Science Adapter (config only, not trained)

Phase 2, third adapter — **training config landed 2026-12-28**.
This is scaffolding, not a trained adapter: no weights exist, no
training run has happened, and no harness score exists for it. The
Phase 2 roadmap item stays unchecked until the adapter is actually
trained and scored against the base through `evals/`.

## Config

`config.json` is the contract for the future training run. It uses
the same LoRA shape and training hyperparameters as the math and
coding adapters (`../math/config.json`, `../coding/config.json`)
on purpose: adapters that will be blended by the composer should
differ in their data, not in their training recipe, so a blend
compares capabilities rather than recipes. Validate it before any
run:

```bash
cd adapters
python3 validate_config.py science/config.json
python3 -m unittest test_validate_config.py
```

## Data card

| Field | Value |
|---|---|
| Dataset | QASC train split (`huggingface:allenai/qasc`) — Question Answering via Sentence Composition, Khot et al. 2020, Allen Institute for AI |
| License | CC-BY-4.0 (verified on the dataset card 2026-12-28) |
| Split used | `train` only — 8,134 8-way multiple-choice grade-school science questions |
| Splits explicitly excluded | QASC `validation` and `test` — neither is training data |
| Contamination check | The eval harness scores science on **ARC-Challenge** (`evals/suites/v0.json`), a different dataset from a different source; no ARC data appears in this config. QASC's own eval splits are excluded anyway, so this adapter trains on no eval split of any benchmark Astro reports |
| Curation | None in this step — the config names the dataset; no data has been downloaded or modified yet |

## Training card (planned, not run)

- **Base:** `Qwen/Qwen3-8B`, frozen (the pinned v1 base,
  `docs/BASE-MODEL.md`). Adapters are capability modules only; the
  base model's safety behaviour stays intact.
- **Method:** LoRA, rank 16, alpha 32, dropout 0.05, targeting the
  attention and MLP projections (`q/k/v/o/gate/up/down_proj`) —
  identical to the math and coding adapters, per the comparability
  note above.
- **Hardware profiles:** AuraPrime 12 GB — 4-bit frozen base,
  QLoRA-style; Mac Studio 128 GB — bf16 frozen base. Both profiles
  reach the same effective batch size (32) by construction, and the
  validator checks that arithmetic.
- **Eval gate:** after training, the adapter must be scored through
  the `astro-v0` harness across **all** domains plus general and
  safety — not only science — with the safety gate at 1.0. That
  scorecard (base vs. adapted) is what a future PR must include;
  until a machine that can run `Qwen/Qwen3-8B` runs it, there is
  nothing to report.
