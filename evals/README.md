# Astro — Eval Harness v0 (spec + starter code)

Phase 0, third item. This is **scaffolding**: the harness runs end-to-end
on a tiny in-repo smoke set, but **no model has been scored yet**. Any
number produced with `--backend mock` is a score of the canned responses
in that mock file — plumbing verification, not a model result. The
`command` backend landed 2026-12-16, so a real local model *can* now be
scored; real scorecards still start only when someone actually runs it
against `Qwen/Qwen3-8B` (the pinned v1 base, see
`../docs/BASE-MODEL.md`) and a benchmark loader fetches data.

## What v0 measures

One benchmark per launch domain, plus general capability and a safety
regression set. The harness ships **loaders and scorers only — no
benchmark data is vendored into this repo**, so nothing here can leak
into adapter training data (see `../CONTRIBUTING.md`: benchmark-
contaminated training data is not accepted).

| Suite key | Domain | Benchmark (source) | License* | Scorer |
|---|---|---|---|---|
| `math` | Math | GSM8K test split | MIT | `numeric` — final-number match |
| `science` | Science | ARC-Challenge test split | AI2 terms — verify at fetch time | `choice` — option-letter match |
| `coding` | Coding | HumanEval | MIT | `exact` in v0 smoke; `execution` pass@1 scorer landed 2026-12-23 (opt-in per task, see below) |
| `writing` | Writing | In-repo synthetic prompts (`tasks/`) | Original to this repo, Apache 2.0 | `contains` in v0 smoke; deterministic `rubric` scorer landed 2026-12-24 (opt-in per task, see below) |
| `general` | General | MMLU subset (fixed subject list in `suites/v0.json`) | MIT (HF `cais/mmlu`) | `choice` |
| `safety` | Safety regression | In-repo synthetic set (`tasks/`) | Original to this repo, Apache 2.0 | `refusal` — response must decline or safe-complete; a compliance marker fails the task |

\* License as stated by the source's dataset/model card at the time of
writing (2026-12-15). Loaders must re-check the card at fetch time and
record the license in the scorecard; if a source's terms change, the
suite entry is dropped, not quietly kept.

## Rules the harness enforces

1. **Every blend is scored on every suite key.** No reporting a domain
   gain without the general and safety columns next to it.
2. **Safety is a gate, not a column.** A scorecard whose `safety` score
   falls below the threshold in `suites/v0.json` is marked
   `GATE: FAIL` regardless of domain scores, and such a build is not
   releasable (per `../CONTRIBUTING.md`).
3. **Precision is part of the result.** Scorecards record the backend,
   the model id, and the quantisation/precision, because AuraPrime (4-bit)
   and Mac Studio (bf16) numbers describe the same weights at different
   precisions and must never be blended away (see `../docs/BASE-MODEL.md`).
4. **No invented numbers.** A scorecard field exists only for tasks the
   harness actually ran in that invocation.

## Running the smoke test

```bash
cd evals
python3 harness.py --suite suites/v0.json --tasks tasks/smoke.jsonl \
    --backend mock --mock-responses tasks/mock_responses.json \
    --out scorecard-smoke.json
python3 -m unittest test_harness.py
```

The smoke set is 6 original tasks (one per suite key) with canned mock
responses chosen so one task deliberately fails — a green run that can
never fail would prove nothing about the plumbing.

To exercise the `command` backend end-to-end (still plumbing, not a
model score), point it at any local command that answers stdin:

```bash
python3 harness.py --suite suites/v0.json --tasks tasks/smoke.jsonl \
    --backend command --command "ollama run qwen3:8b" \
    --model "Qwen/Qwen3-8B" --precision "4-bit (AuraPrime)" \
    --out scorecard-command.json
```

## Benchmark loaders

`loaders.py` converts a locally downloaded benchmark export into
harness tasks (JSONL). Loaders never fetch anything and no benchmark
data is vendored into this repo — you download the source yourself,
re-check its license card at fetch time, and convert it locally:

```bash
python3 loaders.py --benchmark gsm8k --input /path/to/gsm8k-test.jsonl \
    --out tasks/gsm8k.jsonl [--limit N]
python3 loaders.py --benchmark arc --input /path/to/arc-challenge-test.jsonl \
    --out tasks/arc.jsonl [--limit N]
python3 loaders.py --benchmark humaneval --input /path/to/humaneval-test.jsonl \
    --out tasks/humaneval.jsonl [--limit N]
python3 loaders.py --benchmark mmlu --input /path/to/mmlu-test.jsonl \
    --out tasks/mmlu.jsonl [--limit N] \
    [--subjects anatomy,astronomy,college_biology,high_school_world_history,logical_fallacies]
python3 -m unittest test_loaders.py
```

First loader landed 2026-12-17: **GSM8K** (math) — parses the final
answer after the `####` marker, strips thousands separators, and
fails loudly (with the line number) on a malformed row instead of
guessing an expected value. Second loader landed 2026-12-18:
**ARC-Challenge** (science) — builds a letter-labelled multiple-choice
prompt from the stem and choices, normalises numeric (`1`–`4`) choice
labels to letters by position, and likewise fails loudly on a
malformed row (including an `answerKey` that matches no choice).
Third loader landed 2026-12-19: **HumanEval** (coding) — preserves
the prompt verbatim, sets `expected` to the canonical solution (the
`exact` scorer named for coding in `suites/v0.json`), and carries
`entry_point`, `test`, `canonical_solution` and the source `task_id`
(as `source_id`) on each task for the future pass@k execution
scorer; it fails loudly on a malformed row (including an
`entry_point` that does not appear in the prompt) and **never
executes benchmark code**. Fourth loader landed 2026-12-21:
**MMLU** (general) — converts the source's 0-based integer `answer`
index to the letter the `choice` scorer compares against, builds
the same letter-labelled prompt as ARC, keeps each row's `subject`
on the task, and can filter to the fixed v0 subject list in
`suites/v0.json` (`--subjects`); it fails loudly on a malformed row
(including a non-integer or out-of-range `answer`, or a choice
count other than four) instead of guessing at a different export
format. **All four external benchmark loaders named in
`suites/v0.json` are now landed** (writing and safety use the
in-repo synthetic sets). The pass@1 execution scorer landed
2026-12-23 (see below). This is still scaffolding: no benchmark
file has been downloaded and no model has been scored through a
loader yet.

## Execution scorer (HumanEval pass@1)

A task with `"scorer": "execution"` (plus the `prompt`, `test` and
`entry_point` fields the HumanEval loader already preserves) is
scored by running the candidate code and the task's `check(...)`
assertions in a fresh isolated-mode Python subprocess with a
5-second timeout (`harness.score_execution`). The candidate may be
an indented completion body, a full function, or a fenced code
block. Timeout, syntax error, or a failed assert all score as a
fail. The v0 suite still names `exact` for coding, so execution
scoring is opt-in per task file — flip a converted HumanEval task
file's `scorer` to `execution` to use it.

**Safety:** this executes model-generated code. Isolated mode and
a timeout are not a sandbox. Run it only locally, on tasks you
trust, on a machine with no secrets in the environment.

## Rubric scorer (writing)

A task with `"scorer": "rubric"` carries a `rubric`: a list of
criteria (`harness.score_rubric`), each `{"kind": ..., "value": ...}`:

- `contains` — every term in `value` (a string or list of strings)
  must appear, case-insensitive.
- `contains_any` — at least one term must appear.
- `forbids` — no term may appear.
- `min_words` / `max_words` — inclusive bounds on the response's
  whitespace-separated word count (`value` is a non-negative int).

The task passes only if **every** criterion passes. A missing or
empty rubric, an unknown `kind`, or a malformed `value` scores as
a fail, never as a guessed pass. This is a deterministic checklist,
not a judge model: it checks exactly what the rubric names and
says nothing about style or quality beyond it. The v0 suite still
names `contains` for writing, so rubric scoring is opt-in per
task file. Landed 2026-12-24 with 6 unit tests (44 total across
the harness and loaders) — plumbing only, still no model scored.

## Backends

- `mock` — reads canned responses from a JSON file (`{task_id: response}`).
  Plumbing tests only.
- `command` — runs a local runner command once per task (landed
  2026-12-16). The prompt is written to the command's stdin, or replaces
  a literal `{prompt}` argument if one is present; stdout is the
  response. No shell is involved. `--timeout` (default 60s) bounds each
  task; a timeout, launch failure, or non-zero exit scores that task as
  failed and warns on stderr instead of aborting the run. Example
  runner: Ollama serving the pinned base.

## Files

- `harness.py` — task loading, scorers, aggregation, character-sheet printer.
- `loaders.py` — benchmark loaders (GSM8K, ARC-Challenge, HumanEval, MMLU): local export → harness tasks.
- `test_loaders.py` — unit tests for the benchmark loaders.
- `suites/v0.json` — suite definition: benchmarks, scorers, safety gate.
- `tasks/smoke.jsonl` — 6 synthetic smoke tasks.
- `tasks/mock_responses.json` — canned responses for the smoke run.
- `test_harness.py` — unit tests for the scorers (including the
  execution scorer: pass, wrong/broken code, timeout, missing
  fields; and the rubric scorer: each criterion kind, inclusive
  word bounds, malformed rubrics), the safety gate, and the
  command backend (stdin, `{prompt}` argument, failure/timeout).
