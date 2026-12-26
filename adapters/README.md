# Astro — Adapters

One folder per capability adapter, each targeting the pinned v1
base `Qwen/Qwen3-8B` (`../docs/BASE-MODEL.md`). An adapter folder
holds its training config and data card before it holds any
weights — a config is scaffolding, never a result.

## Contents

- `math/` — math adapter, training config landed 2026-12-26
  (`math/config.json`, data + training card in `math/README.md`).
  **Not trained; no weights, no scores.**
- `validate_config.py` — strict validator for adapter training
  configs: pinned base only, `train` split only (an eval split is
  benchmark contamination), a named data license, range-checked
  LoRA / training hyperparameters, both documented hardware
  profiles with their fit-checked precisions, and a mandatory
  full-strength safety eval gate.
- `test_validate_config.py` — unit tests for the validator and the
  shipped math config.

```bash
cd adapters
python3 validate_config.py math/config.json
python3 -m unittest test_validate_config.py
```

Safety rule (unchanged, `../CONTRIBUTING.md`): adapters are
capability modules only — nothing here removes or weakens the base
model's safety behaviour, and every trained adapter must pass the
harness safety regression before it ships.
