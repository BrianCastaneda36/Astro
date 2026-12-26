# Astro — Math Adapter (config only, not trained)

Phase 1, first adapter — **training config landed 2026-12-26**.
This is scaffolding, not a trained adapter: no weights exist, no
training run has happened, and no harness score exists for it. The
Phase 1 roadmap item stays unchecked until the adapter is actually
trained and scored against the base through `evals/`.

## Config

`config.json` is the contract for the future training run. Validate
it before any run:

```bash
cd adapters
python3 validate_config.py math/config.json
python3 -m unittest test_validate_config.py
```

## Data card

| Field | Value |
|---|---|
| Dataset | GSM8K train split (`huggingface:openai/gsm8k (main)`) |
| License | MIT |
| Split used | `train` only |
| Split explicitly excluded | `test` — that is the split the eval harness scores (`evals/suites/v0.json`); training on it would be benchmark contamination, which `CONTRIBUTING.md` forbids |
| Curation | None in this step — the config names the dataset; no data has been downloaded or modified yet |

## Training card (planned, not run)

- **Base:** `Qwen/Qwen3-8B`, frozen (the pinned v1 base,
  `docs/BASE-MODEL.md`). Adapters are capability modules only; the
  base model's safety behaviour stays intact.
- **Method:** LoRA, rank 16, alpha 32, dropout 0.05, targeting the
  attention and MLP projections (`q/k/v/o/gate/up/down_proj`).
- **Hardware profiles:** AuraPrime 12 GB — 4-bit frozen base,
  QLoRA-style; Mac Studio 128 GB — bf16 frozen base. Both profiles
  reach the same effective batch size (32) by construction, and the
  validator checks that arithmetic.
- **Eval gate:** after training, the adapter must be scored through
  the `astro-v0` harness across **all** domains plus general and
  safety — not only math — with the safety gate at 1.0. That
  scorecard (base vs. adapted) is what a future PR must include;
  until a machine that can run `Qwen/Qwen3-8B` runs it, there is
  nothing to report.
