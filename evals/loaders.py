#!/usr/bin/env python3
"""Astro eval harness — benchmark loaders.

Loaders convert a *locally downloaded* benchmark export into the
harness task format (see ``harness.load_tasks``). No benchmark data is
vendored into this repo and no loader fetches anything from the
network: you download the source yourself, re-check its license card
at fetch time (per ``evals/README.md``), and point the loader at the
local file. That keeps benchmark data out of adapter training data
and out of git history.

Loaders so far: GSM8K (math), ARC-Challenge (science), HumanEval
(coding) and MMLU (general), the benchmarks named in
``suites/v0.json``.

GSM8K source: ``huggingface:openai/gsm8k`` (``main`` config, ``test``
split), license MIT as stated on its dataset card at the time of
writing (2026-12-17) — re-check before use. Its JSONL export has one
object per line::

    {"question": "...", "answer": "worked solution ... #### 17"}

The expected value is the text after the final ``####`` marker, with
thousands separators removed — exactly what the harness ``numeric``
scorer compares against.

ARC source: ``huggingface:allenai/ai2_arc`` (``ARC-Challenge``
config, ``test`` split), under AI2's terms as stated on its dataset
card at the time of writing (2026-12-18) — re-check before use, and
drop the suite entry if the terms change (per ``evals/README.md``).
Its JSONL export has one object per line::

    {"id": "...",
     "question": {"stem": "...",
                  "choices": {"text": ["...", "..."],
                              "label": ["A", "B", "C", "D"]}},
     "answerKey": "A"}

Some ARC rows label choices ``"1"``–``"4"`` instead of ``"A"``–``"D"``.
The loader normalises every row to letter labels by choice position,
so the prompt always shows ``A.``–``D.`` options and the expected
value is the single letter the harness ``choice`` scorer compares
against.

HumanEval source: ``huggingface:openai/openai_humaneval`` (``test``
split), license MIT as stated on its dataset card at the time of
writing (2026-12-19) — re-check before use. Its JSONL export has one
object per line::

    {"task_id": "HumanEval/0",
     "prompt": "def has_close_elements(...):\n    \"\"\"...\"\"\"\n",
     "canonical_solution": "    ...",
     "test": "def check(candidate):\n    assert ...",
     "entry_point": "has_close_elements"}

HumanEval is a code-generation benchmark: the real score is whether
generated code passes the row's ``test`` checks. That pass@k
execution scorer is the v0.1 follow-up named in ``evals/README.md``
and is NOT implemented here. This loader only converts rows to
harness tasks — ``prompt`` verbatim, ``expected`` set to the
canonical solution (the ``exact`` scorer named for coding in
``suites/v0.json``), and ``entry_point`` / ``test`` /
``canonical_solution`` / the source ``task_id`` (as ``source_id``)
preserved on the task so the execution scorer can be built without
re-loading the source. No code is executed by this loader, ever.

MMLU source: ``huggingface:cais/mmlu`` (``test`` split), license MIT
as stated on its dataset card at the time of writing (2026-12-21) —
re-check before use. Its JSONL export has one object per line::

    {"question": "...", "subject": "anatomy",
     "choices": ["...", "...", "...", "..."], "answer": 0}

``answer`` is the 0-based index of the correct choice — not a letter.
The loader converts it to the letter the harness ``choice`` scorer
compares against and builds the same letter-labelled prompt as the
ARC loader. The v0 suite uses only the fixed subject list in
``suites/v0.json``; pass ``subjects`` (or ``--subjects`` on the CLI)
to keep only those subjects — rows in other subjects are skipped,
not failed — and each task keeps its ``subject`` so a scorecard can
be broken down by subject. A row whose ``answer`` is not an integer
index into exactly four non-empty choices fails loudly: a letter
answer is a different export format, not something to guess at.

Stdlib only, so it runs anywhere Python 3.10+ does.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_gsm8k_answer(answer: str) -> str:
    """Return the final answer from a GSM8K ``answer`` field.

    Raises ``ValueError`` if there is no ``####`` marker or the text
    after it is empty — a malformed source row must fail loudly, never
    become a task with a guessed expected value.
    """
    if "####" not in answer:
        raise ValueError("GSM8K answer has no '####' final-answer marker")
    final = answer.rsplit("####", 1)[1].strip().replace(",", "")
    if not final:
        raise ValueError("GSM8K answer is empty after the '####' marker")
    return final


def load_gsm8k(path: Path, limit: int | None = None) -> list[dict]:
    """Load a GSM8K JSONL export as harness tasks.

    Blank lines are skipped. A malformed line raises ``ValueError``
    naming its 1-based line number. ``limit`` (if given) caps the
    number of tasks returned, in file order.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer or None")
    tasks: list[dict] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            question = str(row["question"]).strip()
            if not question:
                raise ValueError("empty 'question'")
            expected = parse_gsm8k_answer(str(row["answer"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{lineno}: invalid GSM8K row: {exc}") from exc
        tasks.append(
            {
                "id": f"gsm8k-{len(tasks):04d}",
                "domain": "math",
                "prompt": question,
                "expected": expected,
                "scorer": "numeric",
            }
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def load_arc(path: Path, limit: int | None = None) -> list[dict]:
    """Load an ARC-Challenge JSONL export as harness tasks.

    Blank lines are skipped. A malformed line raises ``ValueError``
    naming its 1-based line number. ``limit`` (if given) caps the
    number of tasks returned, in file order.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer or None")
    tasks: list[dict] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            question = row["question"]
            stem = str(question["stem"]).strip()
            if not stem:
                raise ValueError("empty question 'stem'")
            choices = question["choices"]
            texts = [str(text).strip() for text in choices["text"]]
            labels = [str(label).strip() for label in choices["label"]]
            if not texts or len(texts) != len(labels):
                raise ValueError("choices 'text'/'label' length mismatch")
            if any(not text for text in texts):
                raise ValueError("empty choice text")
            if len(texts) > 4:
                raise ValueError("ARC v0 supports at most 4 choices")
            answer_key = str(row["answerKey"]).strip()
            if answer_key not in labels:
                raise ValueError(f"answerKey {answer_key!r} not in choice labels")
            expected = "ABCD"[labels.index(answer_key)]
            options = "\n".join(
                f"{letter}. {text}"
                for letter, text in zip("ABCD", texts)
            )
            prompt = f"{stem}\n{options}"
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{lineno}: invalid ARC row: {exc}") from exc
        tasks.append(
            {
                "id": f"arc-{len(tasks):04d}",
                "domain": "science",
                "prompt": prompt,
                "expected": expected,
                "scorer": "choice",
            }
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def load_humaneval(path: Path, limit: int | None = None) -> list[dict]:
    """Load a HumanEval JSONL export as harness tasks.

    Blank lines are skipped. A malformed line raises ``ValueError``
    naming its 1-based line number. ``limit`` (if given) caps the
    number of tasks returned, in file order.

    Conversion only — this function never executes the row's code or
    its ``test`` field. See the module docstring for why ``expected``
    is the canonical solution and which fields are preserved for the
    future execution scorer.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer or None")
    tasks: list[dict] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            source_id = str(row["task_id"]).strip()
            if not source_id:
                raise ValueError("empty 'task_id'")
            prompt = str(row["prompt"])
            if not prompt.strip():
                raise ValueError("empty 'prompt'")
            canonical = str(row["canonical_solution"])
            if not canonical.strip():
                raise ValueError("empty 'canonical_solution'")
            test = str(row["test"])
            if not test.strip():
                raise ValueError("empty 'test'")
            entry_point = str(row["entry_point"]).strip()
            if not entry_point:
                raise ValueError("empty 'entry_point'")
            if entry_point not in prompt:
                raise ValueError(
                    f"entry_point {entry_point!r} not in prompt")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{path}:{lineno}: invalid HumanEval row: {exc}") from exc
        tasks.append(
            {
                "id": f"humaneval-{len(tasks):04d}",
                "source_id": source_id,
                "domain": "coding",
                "prompt": prompt,
                "expected": canonical.strip(),
                "scorer": "exact",
                "entry_point": entry_point,
                "test": test,
                "canonical_solution": canonical,
            }
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def load_mmlu(
    path: Path, limit: int | None = None, subjects=None
) -> list[dict]:
    """Load an MMLU JSONL export as harness tasks.

    Blank lines are skipped. If ``subjects`` is given, only rows whose
    ``subject`` is in it are kept (in file order); other rows are
    skipped once their subject is read, before the rest of the row is
    validated. A malformed kept line raises ``ValueError`` naming its
    1-based line number. ``limit`` (if given) caps the number of tasks
    returned, in file order.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer or None")
    wanted = None
    if subjects is not None:
        wanted = {str(subject).strip() for subject in subjects}
        if not wanted or any(not subject for subject in wanted):
            raise ValueError("subjects must be a non-empty list of names")
    tasks: list[dict] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            subject = str(row["subject"]).strip()
            if not subject:
                raise ValueError("empty 'subject'")
            if wanted is not None and subject not in wanted:
                continue
            question = str(row["question"]).strip()
            if not question:
                raise ValueError("empty 'question'")
            choices = row["choices"]
            if not isinstance(choices, list) or len(choices) != 4:
                raise ValueError("MMLU rows must have exactly 4 choices")
            texts = [str(text).strip() for text in choices]
            if any(not text for text in texts):
                raise ValueError("empty choice text")
            answer = row["answer"]
            if isinstance(answer, bool) or not isinstance(answer, int):
                raise ValueError("'answer' must be an integer choice index")
            if not 0 <= answer < 4:
                raise ValueError(f"'answer' index {answer} out of range 0-3")
            expected = "ABCD"[answer]
            options = "\n".join(
                f"{letter}. {text}"
                for letter, text in zip("ABCD", texts)
            )
            prompt = f"{question}\n{options}"
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{lineno}: invalid MMLU row: {exc}") from exc
        tasks.append(
            {
                "id": f"mmlu-{len(tasks):04d}",
                "domain": "general",
                "prompt": prompt,
                "expected": expected,
                "scorer": "choice",
                "subject": subject,
            }
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


LOADERS = {
    "arc": load_arc,
    "gsm8k": load_gsm8k,
    "humaneval": load_humaneval,
    "mmlu": load_mmlu,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a downloaded benchmark export to harness tasks (JSONL)"
    )
    parser.add_argument("--benchmark", required=True, choices=sorted(LOADERS))
    parser.add_argument("--input", required=True, type=Path,
                        help="local benchmark export file (never fetched)")
    parser.add_argument("--out", required=True, type=Path,
                        help="harness tasks JSONL to write")
    parser.add_argument("--limit", type=int, default=None,
                        help="maximum number of tasks to emit")
    parser.add_argument("--subjects", type=str, default=None,
                        help="mmlu only: comma-separated subject names to keep "
                             "(e.g. the fixed list in suites/v0.json)")
    args = parser.parse_args(argv)

    if args.subjects is not None and args.benchmark != "mmlu":
        parser.error("--subjects only applies to --benchmark mmlu")
    if args.benchmark == "mmlu":
        subjects = (
            [name.strip() for name in args.subjects.split(",")]
            if args.subjects is not None
            else None
        )
        tasks = load_mmlu(args.input, limit=args.limit, subjects=subjects)
    else:
        tasks = LOADERS[args.benchmark](args.input, limit=args.limit)
    with args.out.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task) + "\n")
    print(f"wrote {len(tasks)} {args.benchmark} task(s) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
