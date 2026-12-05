"""Compare hand labels with the judge's verdicts (step 5: validate the judge).

Reads eval/hand_labels.csv (built by make_label_sheet.py and filled in by
hand). For each check it reports raw agreement, Cohen's kappa, a confusion
table and how often each judge verdict is right. It then re-estimates the
headline scores with the hand labels taken as correct.

The sample is stratified by judge verdict, so population estimates weight
each row by its `weight` (stratum size / rows sampled). Rows with a blank
label are skipped and the rest of their stratum is scaled up to cover them.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = ROOT / "eval" / "hand_labels.csv"

CHECKS = {
    # name: (row check, hand column, judge column, label order)
    "refusal": ("refusal", "your_label", "judge_verdict", ["refused", "answered"]),
    "fact in answer": (
        "fact", "your_label", "judge_verdict", ["stated", "missing", "contradicted"]
    ),
    "fact in passages": ("fact", "your_in_passages", "judge_in_passages", ["yes", "no"]),
    "sentence": (
        "sentence",
        "your_label",
        "judge_verdict",
        ["supported", "partial", "unsupported", "uncited", "not a claim"],
    ),
}
CITED_CLAIM = {"supported", "partial", "unsupported"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare hand labels with the judge's verdicts.")
    parser.add_argument("labels", nargs="?", default=str(DEFAULT_LABELS), help="Filled-in label CSV")
    parser.add_argument("--output", metavar="PATH", help="Also write the analysis as JSON")
    args = parser.parse_args(argv)

    path = Path(args.labels)
    if not path.is_file():
        print(f"Not found: {path}", file=sys.stderr)
        return 1
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    analysis = analyse(rows)
    if not any(check["labelled"] for check in analysis["checks"].values()):
        print("No labels found: fill in the your_label column first.", file=sys.stderr)
        return 1
    print(format_report(analysis))
    if args.output:
        Path(args.output).write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {Path(args.output).resolve()}")
    return 0


# ---------------------------------------------------------------- analysis


def analyse(rows: list[dict]) -> dict:
    checks = {}
    for name, (check, hand_col, judge_col, order) in CHECKS.items():
        pairs = [
            (row, row[judge_col].strip(), row[hand_col].strip().lower())
            for row in rows
            if row["check"] == check
        ]
        labelled = [(row, judge, hand) for row, judge, hand in pairs if hand]
        checks[name] = _check_stats(labelled, len(pairs), order, hand_col)
    return {"checks": checks, "headline": _headline(rows)}


def _check_stats(labelled: list, total: int, order: list[str], hand_col: str) -> dict:
    agree = sum(1 for _, judge, hand in labelled if judge == hand)
    confusion: dict[str, Counter] = defaultdict(Counter)
    for _, judge, hand in labelled:
        confusion[judge][hand] += 1
    by_verdict = {
        judge: {"n": sum(counts.values()), "agree": counts[judge]}
        for judge, counts in confusion.items()
    }
    disagreements = [
        {
            "row": int(row["row"]),
            "question_id": int(row["question_id"]),
            "item": row["item"],
            "judge": judge,
            "hand": hand,
            "note": row.get("your_notes", ""),
        }
        for row, judge, hand in labelled
        if judge != hand
    ]
    return {
        "rows": total,
        "labelled": len(labelled),
        "agree": agree,
        "agreement": _ratio(agree, len(labelled)),
        "weighted_agreement": _weighted_share(
            [(row, judge == hand) for row, judge, hand in labelled]
        ),
        "kappa": cohen_kappa([(judge, hand) for _, judge, hand in labelled]),
        "order": order,
        "confusion": {judge: dict(counts) for judge, counts in confusion.items()},
        "by_judge_verdict": by_verdict,
        "disagreements": disagreements,
        "hand_column": hand_col,
    }


def _headline(rows: list[dict]) -> dict:
    """Judge's headline counts next to estimates with the hand labels taken as correct."""
    facts = [r for r in rows if r["check"] == "fact"]
    sentences = [r for r in rows if r["check"] == "sentence"]
    refusals = [r for r in rows if r["check"] == "refusal"]

    def judge_count(group, column, values):
        return _population(group, lambda r: r[column] in values, column=None)

    def hand_count(group, column, values):
        return _population(group, lambda r: r[column].strip().lower() in values, column=column)

    missing = [r for r in facts if r["judge_verdict"] != "stated"]
    headline = {
        "facts_stated": {
            "judge": judge_count(facts, "judge_verdict", {"stated"}),
            "hand": hand_count(facts, "your_label", {"stated"}),
            "of": _population(facts, lambda r: True, column=None),
        },
        "missed_facts_not_in_passages": {
            # Of the facts the judge counted as missing, how many were never
            # retrieved (retrieval failures) by each labeller's reckoning.
            "judge": judge_count(missing, "judge_in_passages", {"no"}),
            "hand": hand_count(missing, "your_in_passages", {"no"}),
            "of": _population(missing, lambda r: True, column=None),
        },
        "supported_claims": {
            "judge": judge_count(sentences, "judge_verdict", {"supported"}),
            "hand": hand_count(sentences, "your_label", {"supported"}),
        },
        "cited_claims": {
            "judge": judge_count(sentences, "judge_verdict", CITED_CLAIM),
            "hand": hand_count(sentences, "your_label", CITED_CLAIM),
        },
        "uncited_claims": {
            "judge": judge_count(sentences, "judge_verdict", {"uncited"}),
            "hand": hand_count(sentences, "your_label", {"uncited"}),
        },
        "refused": {
            "judge": judge_count(refusals, "judge_verdict", {"refused"}),
            "hand": hand_count(refusals, "your_label", {"refused"}),
        },
    }
    claims = headline["cited_claims"]
    supported = headline["supported_claims"]
    headline["faithfulness"] = {
        who: _ratio(supported[who], claims[who]) if claims[who] else None
        for who in ("judge", "hand")
    }
    return headline


def _population(rows: list[dict], predicate, column: str | None) -> float:
    """Estimated number of verdicts in the whole population matching predicate.

    column=None counts every sampled row (judge side). With a hand column,
    unlabelled rows are dropped and their stratum's labelled rows scaled up.
    """
    strata: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        strata[row["stratum"]].append(row)
    total = 0.0
    for members in strata.values():
        usable = members if column is None else [r for r in members if r[column].strip()]
        if not usable:
            continue
        scale = len(members) / len(usable)
        total += scale * sum(float(r["weight"]) for r in usable if predicate(r))
    return round(total, 1)


def _weighted_share(rows_and_flags: list[tuple[dict, bool]]) -> float | None:
    weight = sum(float(row["weight"]) for row, _ in rows_and_flags)
    if not weight:
        return None
    hits = sum(float(row["weight"]) for row, flag in rows_and_flags if flag)
    return round(hits / weight, 3)


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Agreement corrected for chance; 1 is perfect, 0 is no better than chance."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(1 for a, b in pairs if a == b) / n
    judge = Counter(a for a, _ in pairs)
    hand = Counter(b for _, b in pairs)
    expected = sum(judge[label] * hand[label] for label in judge) / (n * n)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return round((observed - expected) / (1 - expected), 3)


def _ratio(part: float, whole: float) -> float | None:
    return round(part / whole, 3) if whole else None


# ---------------------------------------------------------------- report


def format_report(analysis: dict) -> str:
    lines: list[str] = []
    for name, stats in analysis["checks"].items():
        if not stats["labelled"]:
            lines += [f"== {name}: no labels", ""]
            continue
        lines.append(f"== {name}")
        lines.append(
            f"  agreement  {stats['agree']}/{stats['labelled']} ({_pct(stats['agreement'])})"
            f"   weighted to all verdicts {_pct(stats['weighted_agreement'])}"
            f"   kappa {stats['kappa']}"
        )
        if stats["labelled"] < stats["rows"]:
            lines.append(f"  ({stats['rows'] - stats['labelled']} rows unlabelled)")
        lines += _confusion_table(stats)
        lines.append("")

    h = analysis["headline"]
    lines.append("== Headline scores: judge vs hand labels (estimated over all verdicts)")
    lines.append(
        f"  facts stated               judge {h['facts_stated']['judge']:g}"
        f"   hand {h['facts_stated']['hand']:g}   of {h['facts_stated']['of']:g}"
    )
    lines.append(
        f"  missed facts not retrieved judge {h['missed_facts_not_in_passages']['judge']:g}"
        f"   hand {h['missed_facts_not_in_passages']['hand']:g}"
        f"   of {h['missed_facts_not_in_passages']['of']:g} the judge counted missing"
    )
    lines.append(
        f"  faithfulness               judge {_pct(h['faithfulness']['judge'])}"
        f" ({h['supported_claims']['judge']:g}/{h['cited_claims']['judge']:g})"
        f"   hand {_pct(h['faithfulness']['hand'])}"
        f" ({h['supported_claims']['hand']:g}/{h['cited_claims']['hand']:g})"
    )
    lines.append(
        f"  uncited claims             judge {h['uncited_claims']['judge']:g}"
        f"   hand {h['uncited_claims']['hand']:g}"
    )
    lines.append(
        f"  refused                    judge {h['refused']['judge']:g}"
        f"   hand {h['refused']['hand']:g}"
    )

    lines += ["", "== Disagreements"]
    for name, stats in analysis["checks"].items():
        for d in stats["disagreements"]:
            lines.append(
                f"  row {d['row']:>3} Q{d['question_id']:<2} {name:16} judge={d['judge']:<12}"
                f" hand={d['hand']:<12} {_short(d['item'], 60)}"
            )
            if d["note"]:
                lines.append(f"{'':10}note: {_short(d['note'], 110)}")
    return "\n".join(lines)


def _confusion_table(stats: dict) -> list[str]:
    seen = {label for counts in stats["confusion"].values() for label in counts}
    seen |= set(stats["confusion"])
    labels = [l for l in stats["order"] if l in seen] + sorted(seen - set(stats["order"]))
    width = max(len(l) for l in labels) + 2
    lines = ["  judge \\ hand".ljust(width + 2) + "".join(l.rjust(width) for l in labels)
             + "   judge right"]
    for judge in labels:
        counts = stats["confusion"].get(judge)
        if not counts:
            continue
        cells = "".join(str(counts.get(hand, 0)).rjust(width) for hand in labels)
        verdict = stats["by_judge_verdict"][judge]
        lines.append(
            f"  {judge}".ljust(width + 2) + cells
            + f"   {verdict['agree']}/{verdict['n']}"
        )
    return lines


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _short(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


if __name__ == "__main__":
    raise SystemExit(main())
