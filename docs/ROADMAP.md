# Astro — Roadmap

## Phase 0 — Foundations (now)
- [x] Literature map: LoRA composition, model merging (TIES, DARE, task vectors), continual-learning interference results. → [docs/LITERATURE.md](LITERATURE.md)
- [x] Pin the v1 base model (Qwen family; fit-checked for AuraPrime 12GB + Mac Studio 128GB). → [docs/BASE-MODEL.md](BASE-MODEL.md) — pinned: `Qwen/Qwen3-8B`.
- [ ] Eval harness v0: one benchmark per launch domain (math, science, coding, writing) + general + safety regression set. — Spec + starter code landed 2026-12-15 (`evals/README.md`, `evals/harness.py`, `evals/suites/v0.json`, 6-task synthetic smoke set; mock backend only, no model scored yet). `command` backend landed 2026-12-16 (prompt via stdin or `{prompt}` arg, per-task timeout, failures score as fails; 9 unit tests pass, smoke-verified — plumbing only, still no model scored). First benchmark loader landed 2026-12-17 (`evals/loaders.py`: GSM8K JSONL → harness tasks, `####` final-answer parsing, malformed rows fail loudly with line number; 6 new unit tests, 15 total pass, loader→harness conversion smoke-verified — plumbing only, still no model scored). ARC-Challenge loader landed 2026-12-18 (`evals/loaders.py`: ARC JSONL → science/`choice` harness tasks, letter-labelled prompt built from stem+choices, numeric `1`–`4` labels normalised to letters, unknown `answerKey`/mismatched choices fail loudly with line number; 5 new unit tests, 20 total pass, loader→harness conversion smoke-verified — plumbing only, still no model scored). HumanEval loader landed 2026-12-19 (`evals/loaders.py`: HumanEval JSONL → coding/`exact` harness tasks, prompt preserved verbatim, `expected` = canonical solution, `entry_point`/`test`/`canonical_solution`/source `task_id` preserved for the future pass@k execution scorer, entry-point-not-in-prompt and other malformed rows fail loudly with line number, loader never executes benchmark code; 6 new unit tests, 26 total pass, loader→harness conversion smoke-verified — plumbing only, still no model scored, execution scorer not yet implemented). MMLU loader landed 2026-12-21 (`evals/loaders.py`: MMLU JSONL → general/`choice` harness tasks, 0-based integer `answer` index converted to the expected letter, letter-labelled prompt built from question+choices, each task keeps its `subject`, optional subject filter for the fixed v0 list in `suites/v0.json`, non-integer/out-of-range answers and non-4 choice counts fail loudly with line number; 6 new unit tests, 32 total pass, loader→CLI subject-filter smoke-verified — plumbing only, still no model scored). All four external benchmark loaders named in `suites/v0.json` are now landed (writing + safety use the in-repo synthetic sets); HumanEval pass@1 execution scorer landed 2026-12-23 (`evals/harness.py`: `execution` scorer runs candidate + task `check(...)` in an isolated-mode subprocess with a timeout, opt-in per task — v0 suite still names `exact` for coding; 6 new unit tests, 38 total pass, correct/wrong/broken/timeout cases verified — plumbing only, still no model scored). The eval-harness item stays unchecked until a real model is actually scored through the harness.
- [x] Repo public on GitHub under Helionix Labs, Apache 2.0, contribution + safety rules live. — Repo public at github.com/BrianCastaneda36/Astro with `CONTRIBUTING.md` (incl. safety rules) live since 2026-12-12; `assets/logo.webp` + `assets/banner.webp` confirmed present on GitHub 2026-12-22; canonical Apache 2.0 `LICENSE` file (appendix copyright: Helionix Labs) landed 2026-12-22 — the last missing piece, since the README badge previously claimed a license the repo did not contain.

## Phase 1 — First two adapters
- [ ] Math adapter v1 (curated open data) + scorecard vs base.
- [ ] Coding adapter v1 + scorecard vs base.
- [ ] Composer CLI: blend two adapters, run harness, print character sheet.

## Phase 2 — The slider board
- [ ] Local UI: sliders per adapter, live predicted scorecard, recipe export (JSON), merged-model export (GGUF for Ollama).
- [ ] Third + fourth adapters (science, writing).

## Phase 3 — Community
- [ ] Adapter submission pipeline (data card + eval gate).
- [ ] Public recipe gallery.
- [ ] Art-direction / design adapters (multimodal base required — scope check first).

## Kill / pivot criteria
- If two-adapter blends consistently lose more general capability than they gain in-domain at usable weights, pivot the composer to routed adapters (per-prompt adapter selection) instead of static blending.
