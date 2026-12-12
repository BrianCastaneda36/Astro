# Contributing to Astro

Welcome — Astro is built in the open, and contributions are the engine.

## What we accept
- New eval tasks and held-out test sets (high value, low risk — great first PR).
- Adapter training datasets with a completed data card (source, license, curation method).
- Trained adapters that pass the eval harness, including safety regression.
- Composer / UI / docs improvements.

## What we don't accept
- Adapters or data intended to remove the base model's safety behavior.
- Copyrighted training corpora without a clear license.
- Benchmark-contaminated data (training on the eval sets).

## Process
1. Open an issue describing the contribution.
2. For adapters: include the scorecard from `evals/` (base vs. adapted, all domains).
3. PRs are reviewed for eval integrity first, code second.
