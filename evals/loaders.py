#!/usr/bin/env python3
"""Astro eval harness — benchmark loaders.

Loaders convert a *locally downloaded* benchmark export into the
harness task format (see ``harness.load_tasks``). No benchmark data is
vendored into this repo and no loader fetches anything from the
network: you download the source yourself, re-check its license card
at fetch time (per ``evals/README.md``), and point the loader at the
local file. That keeps benchmark data out of adapter training data
and out of git history.

Loaders so far: GSM8K (math) and ARC-Challenge (science), the
benchmarks named in ``suites/v0.json``.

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


LOADERS = {
    "arc": load_arc,
    "gsm8k": load_gsm8k,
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
    args = parser.parse_args(argv)

    tasks = LOADERS[args.benchmark](args.input, limit=args.limit)
    with args.out.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task) + "\n")
    print(f"wrote {len(tasks)} {args.benchmark} task(s) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
