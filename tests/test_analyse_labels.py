import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_labels  # noqa: E402
import make_label_sheet  # noqa: E402


def _row(n, check, judge, hand, stratum, weight=1.0, judge_in="", hand_in="", note=""):
    row = dict.fromkeys(make_label_sheet.COLUMNS, "")
    row.update(
        row=n, check=check, question_id=1, item=f"item {n}", judge_verdict=judge,
        your_label=hand, judge_in_passages=judge_in, your_in_passages=hand_in,
        your_notes=note, stratum=stratum, weight=weight,
    )
    return row


def _write(tmp_path, rows) -> str:
    path = tmp_path / "labels.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=make_label_sheet.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


ROWS = [
    _row(1, "refusal", "refused", "refused", "refusal"),
    _row(2, "refusal", "answered", "refused", "refusal", note="partial refusal"),
    # Two sampled "supported" sentences stand for 10 in the population.
    _row(3, "sentence", "supported", "supported", "supported", weight=5),
    _row(4, "sentence", "supported", "partial", "supported", weight=5),
    _row(5, "sentence", "partial", "partial", "partial", weight=1),
    _row(6, "sentence", "uncited", "", "uncited", weight=1),  # not labelled yet
    _row(7, "fact", "stated", "stated", "stated", weight=2, judge_in="yes", hand_in="yes"),
    _row(8, "fact", "missing", "missing", "missing", weight=3, judge_in="no", hand_in="yes"),
]


def test_agreement_kappa_and_confusion_per_check():
    analysis = analyse_labels.analyse(ROWS)
    refusal = analysis["checks"]["refusal"]
    sentence = analysis["checks"]["sentence"]

    assert (refusal["agree"], refusal["labelled"]) == (1, 2)
    assert refusal["confusion"] == {"refused": {"refused": 1}, "answered": {"refused": 1}}
    assert refusal["disagreements"][0]["note"] == "partial refusal"
    # The blank label on row 6 is skipped, not counted as a disagreement.
    assert (sentence["labelled"], sentence["rows"]) == (3, 4)
    assert sentence["by_judge_verdict"]["supported"] == {"n": 2, "agree": 1}
    # Weighted: rows 3 and 4 carry 5 each, so the miss on row 4 counts for more.
    assert sentence["agreement"] == 0.667
    assert sentence["weighted_agreement"] == round(6 / 11, 3)
    assert analysis["checks"]["fact in passages"]["agree"] == 1


def test_headline_scores_are_re_estimated_from_the_hand_labels():
    headline = analyse_labels.analyse(ROWS)["headline"]

    # Judge: 10 supported of 11 cited claims. Hand: half of the "supported"
    # stratum is really partial, so 5 supported of 11.
    assert headline["supported_claims"] == {"judge": 10.0, "hand": 5.0}
    assert headline["cited_claims"] == {"judge": 11.0, "hand": 11.0}
    assert headline["faithfulness"] == {"judge": 0.909, "hand": 0.455}
    # The judge said the missed fact was never retrieved; the hand label disagrees.
    assert headline["missed_facts_not_in_passages"] == {"judge": 3.0, "hand": 0.0, "of": 3.0}
    assert headline["refused"] == {"judge": 1.0, "hand": 2.0}


def test_cohen_kappa():
    assert analyse_labels.cohen_kappa([("a", "a"), ("b", "b")]) == 1.0
    assert analyse_labels.cohen_kappa([("a", "b"), ("b", "a")]) == -1.0
    assert analyse_labels.cohen_kappa([("a", "a"), ("a", "a")]) == 1.0
    assert analyse_labels.cohen_kappa([]) is None


def test_main_prints_a_report_and_writes_json(tmp_path, capsys):
    output = tmp_path / "analysis.json"

    assert analyse_labels.main([_write(tmp_path, ROWS), "--output", str(output)]) == 0

    out = capsys.readouterr().out
    assert "== sentence" in out and "Disagreements" in out
    assert json.loads(output.read_text(encoding="utf-8"))["checks"]["refusal"]["agree"] == 1


def test_an_unlabelled_sheet_is_reported(tmp_path, capsys):
    blank = [_row(1, "refusal", "refused", "", "refusal")]

    assert analyse_labels.main([_write(tmp_path, blank)]) == 1
    assert "fill in" in capsys.readouterr().err
