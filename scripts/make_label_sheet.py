"""Build a CSV of judge verdicts for hand labelling (step 5: validate the judge).

The sample is stratified by the judge's verdict, so rare verdicts (partial,
unsupported, missing) are well represented; each row records the stratum size
and a weight so agreement can be estimated for the whole population. Within a
stratum, rows the judge is least sure of are taken first: facts whose quote
was not found in the text, and missed required facts. The rest are drawn at
random with a fixed seed.

Fill in the your_* columns. The judge_* columns are on the right so they can
be hidden while labelling.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JUDGMENTS = ROOT / "eval" / "judgments.json"
DEFAULT_ANSWERS = ROOT / "eval" / "answers.json"
DEFAULT_EVAL_SET = ROOT / "eval" / "eval_set.json"
DEFAULT_OUTPUT = ROOT / "eval" / "hand_labels.csv"
SEED = 0

# Rows per stratum: (check, judge verdict) -> sample size.
FACT_QUOTAS = {"stated": 20, "missing": 20, "contradicted": 20}
SENTENCE_QUOTAS = {
    "partial": 20,
    "unsupported": 20,
    "uncited": 20,
    "supported": 14,
    "not a claim": 4,
}

COLUMNS = [
    "row",
    "check",
    "question_id",
    "question",
    "item",
    "cites",
    "answer",
    "passages",
    "allowed",
    "your_label",
    "your_in_passages",
    "your_notes",
    "judge_verdict",
    "judge_in_passages",
    "judge_passage",
    "judge_quote",
    "judge_reason",
    "stratum",
    "stratum_size",
    "weight",
]

ALLOWED = {
    "fact": "your_label: stated / missing / contradicted;  your_in_passages: yes / no",
    "sentence": "supported / partial / unsupported / uncited / not a claim",
    "refusal": "refused / answered",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a hand-labelling sheet of judge verdicts.")
    parser.add_argument("--judgments", default=str(DEFAULT_JUDGMENTS), metavar="PATH")
    parser.add_argument("--answers", default=str(DEFAULT_ANSWERS), metavar="PATH")
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET), metavar="PATH")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), metavar="PATH")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing sheet (this discards any labels in it)",
    )
    args = parser.parse_args(argv)

    output = Path(args.output)
    if output.exists() and not args.force:
        print(
            f"{output} already exists and may hold your labels; pass --force to overwrite it.",
            file=sys.stderr,
        )
        return 1

    judgments = json.loads(Path(args.judgments).read_text(encoding="utf-8"))["judgments"]
    answers = {
        row["id"]: row
        for row in json.loads(Path(args.answers).read_text(encoding="utf-8"))["answers"]
    }
    items = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))

    rows = build_rows(judgments, answers, items)
    output.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel shows the dashes and mm signs correctly.
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["check"]] = counts.get(row["check"], 0) + 1
    summary = ", ".join(f"{n} {check}" for check, n in counts.items())
    print(f"Wrote {len(rows)} rows ({summary}) to {output.resolve()}")
    return 0


def build_rows(judgments: list[dict], answers: dict, items: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    judged = [j for j in judgments if not j.get("error")]
    rows: list[dict] = []

    for judgment in judged:
        item = items[judgment["id"] - 1]
        rows.append(
            _row(
                "refusal",
                judgment,
                answers,
                item=item.get("judge_note") or "",
                judge_verdict="refused" if judgment["refused"] else "answered",
                judge_reason="should refuse" if judgment["should_refuse"] else "should answer",
                stratum="refusal",
            )
        )

    facts = [
        (judgment, fact)
        for judgment in judged
        for fact in judgment.get("facts", [])
    ]
    rows += _sample(
        facts,
        key=lambda pair: pair[1]["in_answer"],
        quotas=FACT_QUOTAS,
        priority=_fact_priority,
        rng=rng,
        make=lambda pair, stratum: _fact_row(pair, answers, stratum),
    )

    sentences = [
        (judgment, sentence)
        for judgment in judged
        for sentence in judgment["sentences"]
    ]
    rows += _sample(
        sentences,
        key=lambda pair: pair[1]["verdict"] or "not a claim",
        quotas=SENTENCE_QUOTAS,
        priority=lambda pair: 0,
        rng=rng,
        make=lambda pair, stratum: _sentence_row(pair, answers, stratum),
    )

    order = {"refusal": 0, "fact": 1, "sentence": 2}
    rows.sort(key=lambda row: (row["question_id"], order[row["check"]]))
    for number, row in enumerate(rows, start=1):
        row["row"] = number
    return rows


def _sample(pairs, key, quotas, priority, rng, make) -> list[dict]:
    strata: dict[str, list] = {}
    for pair in pairs:
        strata.setdefault(key(pair), []).append(pair)
    rows = []
    for stratum, members in strata.items():
        quota = quotas.get(stratum, len(members))
        shuffled = members[:]
        rng.shuffle(shuffled)
        # Stable sort: priority rows first, random order within each priority.
        shuffled.sort(key=priority)
        chosen = shuffled[:quota]
        for pair in chosen:
            row = make(pair, stratum)
            row["stratum_size"] = len(members)
            row["weight"] = round(len(members) / len(chosen), 3)
            rows.append(row)
    return rows


def _fact_priority(pair) -> int:
    fact = pair[1]
    if not fact["answer_quote_found"] or not fact["passage_quote_found"]:
        return 0
    if fact["failure"]:
        return 1
    return 2


def _fact_row(pair, answers: dict, stratum: str) -> dict:
    judgment, fact = pair
    passages = answers[judgment["id"]]["passages"]
    quotes = [q for q in (fact["answer_quote"], fact["passage_quote"]) if q]
    unverified = [
        name
        for name, found in (
            ("answer quote", fact["answer_quote_found"]),
            ("passage quote", fact["passage_quote_found"]),
        )
        if not found
    ]
    reason = f"{'required' if fact['required'] else 'optional'} fact"
    if unverified:
        reason += f"; {' and '.join(unverified)} not found in the text"
    return _row(
        "fact",
        judgment,
        answers,
        item=fact["fact"],
        passages=_format_passages(passages),
        judge_verdict=fact["in_answer"],
        judge_in_passages="yes" if fact["in_passages"] else "no",
        judge_passage=fact["passage"] if fact["passage"] is not None else "",
        judge_quote=" | ".join(quotes),
        judge_reason=reason,
        stratum=stratum,
    )


def _sentence_row(pair, answers: dict, stratum: str) -> dict:
    judgment, sentence = pair
    cited = set(sentence["cites"])
    passages = [p for p in answers[judgment["id"]]["passages"] if p["n"] in cited]
    return _row(
        "sentence",
        judgment,
        answers,
        item=sentence["text"],
        cites=" ".join(f"[{n}]" for n in sentence["cites"]),
        passages=_format_passages(passages) if passages else "(no citation)",
        judge_verdict=sentence["verdict"] or "not a claim",
        judge_reason=sentence.get("reason", ""),
        stratum=stratum,
    )


def _row(check: str, judgment: dict, answers: dict, **fields) -> dict:
    row = dict.fromkeys(COLUMNS, "")
    row.update(
        {
            "check": check,
            "question_id": judgment["id"],
            "question": judgment["question"],
            "answer": answers[judgment["id"]]["answer"],
            "allowed": ALLOWED[check],
            "stratum_size": 1,
            "weight": 1,
        }
    )
    row.update(fields)
    return row


def _format_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[{p['n']}] {p['label']}\n{p['text'].strip()}" for p in passages)


if __name__ == "__main__":
    raise SystemExit(main())
