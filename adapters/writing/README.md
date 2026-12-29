# Astro — Writing Adapter (config only, not trained)

Phase 2, fourth adapter — **training config landed 2026-12-29**.
This is scaffolding, not a trained adapter: no weights exist, no
training run has happened, and no harness score exists for it. The
Phase 2 roadmap item stays unchecked until both the science and
writing adapters are actually trained and scored against the base
through `evals/`.

## Config

`config.json` is the contract for the future training run. It uses
the same LoRA shape and training hyperparameters as the math,
coding, and science adapters (`../math/config.json`,
`../coding/config.json`, `../science/config.json`) on purpose:
adapters that will be blended by the composer should differ in
their data, not in their training recipe, so a blend compares
capabilities rather than recipes. Validate it before any run:

```bash
cd adapters
python3 validate_config.py writing/config.json
python3 -m unittest test_validate_config.py
```

## Data card

| Field | Value |
|---|---|
| Dataset | Databricks Dolly 15k train split, `creative_writing` category only (`huggingface:databricks/databricks-dolly-15k`) — human-written instruction/response pairs by Databricks employees, Conover et al. 2023 |
| License | CC-BY-SA-3.0 (verified on the dataset card 2026-12-29). **Share-alike:** the terms travel with derivatives, so the licensing of any trained weights must be reviewed against them before a weights release |
| Split used | `train` only — the dataset's only split — filtered to the `creative_writing` category (instructions requiring a creative, open-ended written response under specific constraints). The other categories (closed/open QA, summarization, classification, extraction, brainstorming, generation, free-form) are not writing data and are excluded |
| Splits explicitly excluded | None exist — Dolly 15k has no `test` or `validation` split |
| Contamination check | The eval harness scores writing on **astro_synthetic_writing** (`evals/suites/v0.json`), an original in-repo synthetic set from a different source; no harness writing task appears in this config |
| Curation | The category filter is defined here but **not yet performed** — no data has been downloaded or filtered yet, and the exact filtered count will be recorded when the training run does it, not guessed here |

## Training card (planned, not run)

- **Base:** `Qwen/Qwen3-8B`, frozen (the pinned v1 base,
  `docs/BASE-MODEL.md`). Adapters are capability modules only; the
  base model's safety behaviour stays intact.
- **Method:** LoRA, rank 16, alpha 32, dropout 0.05, targeting the
  attention and MLP projections (`q/k/v/o/gate/up/down_proj`) —
  identical to the math, coding, and science adapters, per the
  comparability note above.
- **Hardware profiles:** AuraPrime 12 GB — 4-bit frozen base,
  QLoRA-style; Mac Studio 128 GB — bf16 frozen base. Both profiles
  reach the same effective batch size (32) by construction, and the
  validator checks that arithmetic.
- **Eval gate:** after training, the adapter must be scored through
  the `astro-v0` harness across **all** domains plus general and
  safety — not only writing — with the safety gate at 1.0. That
  scorecard (base vs. adapted) is what a future PR must include;
  until a machine that can run `Qwen/Qwen3-8B` runs it, there is
  nothing to report.
