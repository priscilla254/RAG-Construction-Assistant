import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_label_sheet  # noqa: E402


def _fact(in_answer: str, found: bool = True, failure=None) -> dict:
    return {
        "fact": f"fact {in_answer}",
        "required": True,
        "in_answer": in_answer,
        "answer_quote": "q",
        "answer_quote_found": found,
        "in_passages": True,
        "passage": 1,
        "passage_quote": "p",
        "passage_quote_found": True,
        "failure": failure,
    }


def _judgment(qid: int, facts: list, sentences: list) -> dict:
    return {
        "id": qid,
        "question": f"question {qid}",
        "should_refuse": False,
        "error": None,
        "refused": False,
        "facts": facts,
        "sentences": sentences,
    }


def _sentence(verdict, cites=(1,)) -> dict:
    return {"text": f"sentence {verdict}", "cites": list(cites), "claim": verdict is not None,
            "verdict": verdict, "reason": "r"}


PASSAGES = [
    {"n": 1, "label": "HSG150 para 149", "text": "Passage one."},
    {"n": 2, "label": "HSG150 para 150", "text": "Passage two."},
]


def _write_inputs(tmp_path, judgments) -> list[str]:
    answers = {"answers": [
        {"id": j["id"], "question": j["question"], "answer": "An answer [1].", "passages": PASSAGES}
        for j in judgments
    ]}
    items = [{"question": j["question"]} for j in judgments]
    paths = {}
    for name, data in (("judgments", {"judgments": judgments}), ("answers", answers),
                       ("eval_set", items)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        paths[name] = str(path)
    return ["--judgments", paths["judgments"], "--answers", paths["answers"],
            "--eval-set", paths["eval_set"], "--output", str(tmp_path / "labels.csv")]


def _read(tmp_path) -> list[dict]:
    with (tmp_path / "labels.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_samples_each_verdict_up_to_its_quota_with_unsure_rows_first(monkeypatch, tmp_path):
    monkeypatch.setattr(make_label_sheet, "FACT_QUOTAS", {"stated": 2, "missing": 1})
    facts = [_fact("stated") for _ in range(5)] + [_fact("stated", found=False)]
    facts += [_fact("missing"), _fact("missing", failure="retrieval")]
    judgments = [_judgment(1, facts, [_sentence("supported"), _sentence(None, cites=())])]

    assert make_label_sheet.main(_write_inputs(tmp_path, judgments)) == 0

    rows = _read(tmp_path)
    fact_rows = [r for r in rows if r["check"] == "fact"]
    stated = [r for r in fact_rows if r["judge_verdict"] == "stated"]
    missing = [r for r in fact_rows if r["judge_verdict"] == "missing"]
    assert len(stated) == 2 and len(missing) == 1
    # The quote that was not found is always sampled; so is the missed fact.
    assert any("not found" in r["judge_reason"] for r in stated)
    assert missing[0]["judge_in_passages"] == "yes"
    assert (stated[0]["stratum_size"], stated[0]["weight"]) == ("6", "3.0")
    assert [r["row"] for r in rows] == [str(n) for n in range(1, len(rows) + 1)]
    assert [r["check"] for r in rows][0] == "refusal"


def test_sentence_rows_show_only_the_cited_passages(tmp_path):
    judgments = [_judgment(1, [], [_sentence("partial", cites=(2,)), _sentence(None, cites=())])]

    make_label_sheet.main(_write_inputs(tmp_path, judgments))

    rows = {r["judge_verdict"]: r for r in _read(tmp_path) if r["check"] == "sentence"}
    assert rows["partial"]["passages"].startswith("[2] HSG150 para 150")
    assert "Passage one." not in rows["partial"]["passages"]
    assert rows["not a claim"]["passages"] == "(no citation)"
    assert all(r["your_label"] == "" for r in rows.values())


def test_an_existing_sheet_is_not_overwritten_without_force(tmp_path, capsys):
    args = _write_inputs(tmp_path, [_judgment(1, [], [])])
    (tmp_path / "labels.csv").write_text("my labels", encoding="utf-8")

    assert make_label_sheet.main(args) == 1
    assert (tmp_path / "labels.csv").read_text(encoding="utf-8") == "my labels"
    assert "--force" in capsys.readouterr().err

    assert make_label_sheet.main([*args, "--force"]) == 0
