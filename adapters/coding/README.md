# Astro — Coding Adapter (config only, not trained)

Phase 1, second adapter — **training config landed 2026-12-27**.
This is scaffolding, not a trained adapter: no weights exist, no
training run has happened, and no harness score exists for it. The
Phase 1 roadmap item stays unchecked until the adapter is actually
trained and scored against the base through `evals/`.

## Config

`config.json` is the contract for the future training run. It uses
the same LoRA shape and training hyperparameters as the math
adapter (`../math/config.json`) on purpose: adapters that will be
blended by the composer should differ in their data, not in their
training recipe, so a blend compares capabilities rather than
recipes. Validate it before any run:

```bash
cd adapters
python3 validate_config.py coding/config.json
python3 -m unittest test_validate_config.py
```

## Data card

| Field | Value |
|---|---|
| Dataset | MBPP train split, full config (`huggingface:google-research-datasets/mbpp (full)`) — Mostly Basic Python Problems, Austin et al. 2021, Google Research |
| License | CC-BY-4.0 |
| Split used | `train` only — 374 tasks (task_ids 601–974) |
| Splits explicitly excluded | MBPP `test`, `validation`, and `prompt` — none of them is training data |
| Contamination check | The eval harness scores coding on **HumanEval** (`evals/suites/v0.json`), a different dataset from a different source; no HumanEval data appears in this config. MBPP's own eval splits are excluded anyway, so this adapter trains on no eval split of any benchmark Astro reports |
| Size note | 374 short tasks is small for v1 by design — the config names the dataset honestly rather than padding it; expanding the training set with more openly licensed data is future curation work and would land as its own reviewed change |
| Curation | None in this step — the config names the dataset; no data has been downloaded or modified yet, and no benchmark code has been executed |

## Training card (planned, not run)

- **Base:** `Qwen/Qwen3-8B`, frozen (the pinned v1 base,
  `docs/BASE-MODEL.md`). Adapters are capability modules only; the
  base model's safety behaviour stays intact.
- **Method:** LoRA, rank 16, alpha 32, dropout 0.05, targeting the
  attention and MLP projections (`q/k/v/o/gate/up/down_proj`) —
  identical to the math adapter, per the comparability note above.
- **Hardware profiles:** AuraPrime 12 GB — 4-bit frozen base,
  QLoRA-style; Mac Studio 128 GB — bf16 frozen base. Both profiles
  reach the same effective batch size (32) by construction, and the
  validator checks that arithmetic.
- **Eval gate:** after training, the adapter must be scored through
  the `astro-v0` harness across **all** domains plus general and
  safety — not only coding — with the safety gate at 1.0. That
  scorecard (base vs. adapted) is what a future PR must include;
  until a machine that can run `Qwen/Qwen3-8B` runs it, there is
  nothing to report.
