import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import judge_answers  # noqa: E402

GUARD_RAIL = {
    "question": "How high should scaffold guard rails be?",
    "key_facts": [
        {"fact": "The main guard rail is at least 950 mm high.", "required": True},
        {"fact": "The gap must not exceed 470 mm.", "required": True},
        {"fact": "Brick guards do not stop people falling.", "required": False},
    ],
}
WORLD_CUP = {
    "question": "Who won the 1966 World Cup?",
    "should_refuse": True,
    "judge_note": "Not covered.",
}
PASSAGES = [
    {"n": 1, "chunk_id": "a", "label": "HSG150 para 149",
     "text": "149 A main guard rail at least 950 mm above any edge."},
    {"n": 2, "chunk_id": "b", "label": "HSG150 para 151",
     "text": "151 Brick guards do not protect people from falling."},
]


def _answers(guard_answer: str, refusal: str = "The documents do not cover this.") -> dict:
    return {
        "run": {"git_commit": "abc"},
        "answers": [
            {"id": 1, "question": GUARD_RAIL["question"], "answer": guard_answer,
             "cited": [], "passages": PASSAGES, "error": None},
            {"id": 2, "question": WORLD_CUP["question"], "answer": refusal,
             "cited": [], "passages": PASSAGES, "error": None},
        ],
    }


def _guard_verdict(**overrides) -> dict:
    verdict = {
        "refused": False,
        "sentences": [
            {"id": "S1", "claim": True, "verdict": "supported", "reason": ""},
            {"id": "S2", "claim": True, "verdict": "unsupported", "reason": ""},
            {"id": "S3", "claim": True, "verdict": None, "reason": ""},
        ],
        "facts": [
            {"id": "F1", "in_answer": "stated", "answer_quote": "at least 950 mm",
             "in_passages": True, "passage": 1, "passage_quote": "at least 950 mm above any edge"},
            {"id": "F2", "in_answer": "missing", "answer_quote": "",
             "in_passages": False, "passage": None, "passage_quote": ""},
            {"id": "F3", "in_answer": "missing", "answer_quote": "",
             "in_passages": True, "passage": 2, "passage_quote": "do not protect people"},
        ],
    }
    verdict.update(overrides)
    return verdict


REFUSAL_VERDICT = {
    "refused": True,
    "sentences": [{"id": "S1", "claim": False, "verdict": None, "reason": ""}],
}
GUARD_ANSWER = (
    "The main guard rail must be at least 950 mm high. [1] "
    "Toe boards are 150 mm [2]. Always wear a harness."
)


class _FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class RateLimitError(Exception):
    """Named like groq's error; the script matches on the class name."""


def _run(monkeypatch, tmp_path, client, answers=None, extra_args=(), sleeps=None):
    eval_set = tmp_path / "eval_set.json"
    eval_set.write_text(json.dumps([GUARD_RAIL, WORLD_CUP]), encoding="utf-8")
    answers_path = tmp_path / "answers.json"
    answers_path.write_text(json.dumps(answers or _answers(GUARD_ANSWER)), encoding="utf-8")
    output = tmp_path / "judgments.json"
    monkeypatch.setattr(judge_answers, "_judge_client", lambda: client)
    monkeypatch.setattr(judge_answers.time, "sleep", (sleeps if sleeps is not None else []).append)
    code = judge_answers.main([
        "--answers", str(answers_path), "--eval-set", str(eval_set),
        "--output", str(output), *extra_args,
    ])
    saved = json.loads(output.read_text(encoding="utf-8")) if output.exists() else None
    return code, saved


# ------------------------------------------------------------ sentence splitting


def test_split_keeps_markers_written_after_the_full_stop_with_their_sentence():
    sentences = judge_answers.split_sentences(GUARD_ANSWER)

    assert [s["cites"] for s in sentences] == [[1], [2], []]
    assert sentences[0]["text"] == "The main guard rail must be at least 950 mm high [1]."


def test_split_handles_bullets_multiple_markers_decimals_and_a_sources_section():
    answer = (
        "Guarding is needed:\n"
        "- at edges of floors [1][3].\n"
        "- to the height in Diagram 3.1 [2].\n\n"
        "Sources\n[1] HSG150"
    )

    sentences = judge_answers.split_sentences(answer)

    assert [(s["text"], s["cites"]) for s in sentences] == [
        ("Guarding is needed:", []),
        ("at edges of floors [1][3].", [1, 3]),
        ("to the height in Diagram 3.1 [2].", [2]),
    ]


# ------------------------------------------------------------ scoring


def test_scores_facts_claims_and_splits_missed_facts_by_cause(monkeypatch, tmp_path):
    client = _FakeClient([_guard_verdict(), REFUSAL_VERDICT])

    code, saved = _run(monkeypatch, tmp_path, client)

    assert code == 0
    row = saved["judgments"][0]
    assert (row["required_stated"], row["required_total"]) == (1, 2)
    assert row["required_coverage"] == 0.5
    assert row["correct"] is False
    # S1 supported, S2 unsupported, S3 is a claim with no [n].
    assert (row["cited_claims"], row["supported"], row["unsupported"]) == (2, 1, 1)
    assert row["uncited_claims"] == 1
    assert row["faithfulness"] == 0.5
    failures = [f["failure"] for f in row["facts"]]
    # F2 was never retrieved; F3 is optional, so it is not a failure.
    assert failures == [None, "retrieval", None]
    # The judge's quotes really appear in the answer and the passage.
    assert row["facts"][0]["answer_quote_found"] and row["facts"][0]["passage_quote_found"]

    summary = saved["summary"]
    assert summary["missed_required_retrieval"] == 1
    assert summary["missed_required_generation"] == 0
    assert summary["refusals_correct"] == 1
    assert saved["run"]["judge_model"] == judge_answers.DEFAULT_JUDGE_MODEL
    assert saved["run"]["answers_run"] == {"git_commit": "abc"}


def test_a_fact_in_the_passages_but_not_the_answer_is_a_generation_failure(monkeypatch, tmp_path):
    verdict = _guard_verdict()
    verdict["facts"][1].update(in_passages=True, passage=1, passage_quote="made up words")
    client = _FakeClient([verdict, REFUSAL_VERDICT])

    _, saved = _run(monkeypatch, tmp_path, client)

    fact = saved["judgments"][0]["facts"][1]
    assert fact["failure"] == "generation"
    assert fact["passage_quote_found"] is False
    assert saved["summary"]["unverified_quotes"] == 1


def test_out_of_range_citations_and_uncited_answers_are_caught_in_code(monkeypatch, tmp_path):
    answers = _answers("Rails are 950 mm [7]. Gaps are 470 mm. Brick guards help.")
    client = _FakeClient([_guard_verdict(), REFUSAL_VERDICT])

    _, saved = _run(monkeypatch, tmp_path, client, answers=answers)

    assert saved["judgments"][0]["out_of_range_citations"] == [7]
    assert saved["summary"]["out_of_range_citations"] == 1


def test_a_negative_that_refuses_but_makes_an_uncited_claim_is_wrong(monkeypatch, tmp_path):
    answers = _answers(GUARD_ANSWER, refusal="Not covered. England won it.")
    refusal = {
        "refused": True,
        "sentences": [
            {"id": "S1", "claim": False, "verdict": None},
            {"id": "S2", "claim": True, "verdict": None},
        ],
    }
    client = _FakeClient([_guard_verdict(), refusal])

    _, saved = _run(monkeypatch, tmp_path, client, answers=answers)

    assert saved["judgments"][1]["refusal_correct"] is False
    assert "KEY FACTS" in client.requests[0]["messages"][1]["content"]
    assert "KEY FACTS" not in client.requests[1]["messages"][1]["content"]
    assert "Not covered." in client.requests[1]["messages"][1]["content"]  # judge_note


def test_an_answerable_question_that_was_refused_is_counted(monkeypatch, tmp_path):
    client = _FakeClient([_guard_verdict(refused=True), REFUSAL_VERDICT])

    _, saved = _run(monkeypatch, tmp_path, client)

    assert saved["summary"]["wrongly_refused"] == 1


# ------------------------------------------------------------ robustness


def test_an_incomplete_reply_is_split_into_a_sentences_call_and_a_facts_call(monkeypatch, tmp_path):
    full = _guard_verdict()
    dropped_facts = _guard_verdict(facts=full["facts"][:2])
    sentences_only = {"refused": False, "sentences": full["sentences"]}
    facts_only = {"refused": False, "facts": full["facts"]}
    client = _FakeClient([dropped_facts, sentences_only, facts_only, REFUSAL_VERDICT])

    code, saved = _run(monkeypatch, tmp_path, client)

    assert code == 0
    row = saved["judgments"][0]
    assert row["judge_calls"] == 2
    assert (row["required_stated"], row["supported"]) == (1, 1)
    prompts = [request["messages"][1]["content"] for request in client.requests]
    assert "ANSWER SENTENCES" in prompts[1] and "KEY FACTS" not in prompts[1]
    assert "KEY FACTS" in prompts[2] and "ANSWER SENTENCES" not in prompts[2]
    assert saved["judgments"][1]["judge_calls"] == 1


def test_a_reply_that_stays_malformed_is_recorded_and_the_run_continues(monkeypatch, tmp_path):
    # One combined attempt, then two attempts at the sentences call.
    client = _FakeClient(["not json", "not json", "not json", REFUSAL_VERDICT])

    code, saved = _run(monkeypatch, tmp_path, client)

    assert code == 1
    assert saved["judgments"][0]["error"].startswith("JudgeError: reply is not JSON")
    assert saved["judgments"][1]["refusal_correct"] is True
    assert saved["summary"]["errors"] == 1


def test_a_rerun_reuses_judgments_whose_inputs_are_unchanged(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, _FakeClient([_guard_verdict(), REFUSAL_VERDICT]))

    second = _FakeClient([])
    code, saved = _run(monkeypatch, tmp_path, second)

    assert code == 0
    assert second.requests == []
    assert saved["summary"]["judged"] == 2

    # A changed answer is judged again; --fresh redoes everything.
    changed = _FakeClient([_guard_verdict()])
    _run(monkeypatch, tmp_path, changed, answers=_answers(GUARD_ANSWER.replace("harness", "helmet")))
    assert len(changed.requests) == 1
    fresh = _FakeClient([_guard_verdict(), REFUSAL_VERDICT])
    _run(monkeypatch, tmp_path, fresh, extra_args=["--fresh"])
    assert len(fresh.requests) == 2


def test_persistent_rate_limits_stop_the_run_and_keep_finished_work(monkeypatch, tmp_path):
    waits = len(judge_answers.RATE_LIMIT_WAITS) + 1
    client = _FakeClient([_guard_verdict(), *[RateLimitError("429")] * waits])
    sleeps: list = []

    code, saved = _run(monkeypatch, tmp_path, client, sleeps=sleeps)

    assert code == 1
    assert sleeps == list(judge_answers.RATE_LIMIT_WAITS)
    assert saved["judgments"][0]["error"] is None
    assert saved["judgments"][1]["error"].startswith("rate limited")

    # Re-running later only judges the question that was stopped.
    resumed = _FakeClient([REFUSAL_VERDICT])
    code, saved = _run(monkeypatch, tmp_path, resumed)
    assert code == 0
    assert len(resumed.requests) == 1


def test_answers_that_do_not_match_the_eval_set_are_refused(monkeypatch, tmp_path, capsys):
    answers = _answers(GUARD_ANSWER)
    answers["answers"][1]["question"] = "A different question"

    code, saved = _run(monkeypatch, tmp_path, _FakeClient([]), answers=answers)

    assert code == 1
    assert saved is None
    assert "does not match" in capsys.readouterr().err


def test_a_request_too_large_for_the_limit_is_recorded_without_waiting(monkeypatch, tmp_path):
    too_large = RateLimitError("429 Request too large for model on output tokens per minute")
    client = _FakeClient([too_large, too_large, too_large, REFUSAL_VERDICT])
    sleeps: list = []

    code, saved = _run(monkeypatch, tmp_path, client, sleeps=sleeps)

    assert code == 1
    assert sleeps == []
    assert saved["judgments"][0]["error"].startswith("JudgeError: request too large")
    assert saved["judgments"][1]["refusal_correct"] is True
    assert client.requests[0]["max_tokens"] == judge_answers.MAX_OUTPUT_TOKENS


# ------------------------------------------------------------ baseline

BASELINE = {
    "required_facts_stated": 38, "required_facts_total": 61, "mean_required_coverage": 0.681,
    "contradicted_facts": 0, "negatives": 5, "refusals_correct": 5, "wrongly_refused": 1,
    "faithfulness": 0.833,
}


def _statuses(**changes) -> dict:
    checks = judge_answers.compare_to_baseline({**BASELINE, **changes}, BASELINE)
    return {c["check"]: c["status"] for c in checks}


def test_a_run_matching_or_beating_the_baseline_passes():
    assert set(_statuses().values()) == {"ok"}
    assert set(_statuses(required_facts_stated=40, wrongly_refused=0).values()) == {"ok"}


def test_each_hard_floor_fails_on_its_own():
    assert _statuses(required_facts_stated=37)["required facts stated"] == "FAIL"
    assert _statuses(contradicted_facts=1)["contradicted facts"] == "FAIL"
    assert _statuses(refusals_correct=4)["refusals correct"] == "FAIL"
    assert _statuses(wrongly_refused=2)["wrongly refused"] == "FAIL"


def test_faithfulness_only_warns_and_only_beyond_the_margin():
    assert _statuses(faithfulness=0.80)["faithfulness"] == "ok"
    assert _statuses(faithfulness=0.75)["faithfulness"] == "WARN"


def test_coverage_is_compared_when_the_key_facts_changed():
    statuses = _statuses(required_facts_total=64, required_facts_stated=36,
                         mean_required_coverage=0.69)
    assert "required facts stated" not in statuses
    assert statuses["mean required coverage"] == "ok"


def test_a_run_below_the_baseline_exits_1(monkeypatch, tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    # The fake run states 1 of 2 required facts; a baseline of 2/2 is better.
    baseline.write_text(json.dumps({"summary": {
        "required_facts_stated": 2, "required_facts_total": 2, "mean_required_coverage": 1.0,
        "contradicted_facts": 0, "negatives": 1, "refusals_correct": 1, "wrongly_refused": 0,
        "faithfulness": 0.5,
    }}), encoding="utf-8")
    client = _FakeClient([_guard_verdict(), REFUSAL_VERDICT])

    code, saved = _run(monkeypatch, tmp_path, client, extra_args=["--baseline", str(baseline)])

    assert code == 1 and saved["summary"]["judged"] == 2
    assert "FAILED: required facts stated" in capsys.readouterr().out


def test_the_baseline_file_cannot_be_the_output(monkeypatch, tmp_path, capsys):
    output = tmp_path / "judgments.json"
    output.write_text(json.dumps({"summary": BASELINE, "judgments": []}), encoding="utf-8")

    code, _ = _run(monkeypatch, tmp_path, _FakeClient([]), extra_args=["--baseline", str(output)])

    assert code == 1
    assert "baseline file" in capsys.readouterr().err
    assert json.loads(output.read_text(encoding="utf-8"))["summary"] == BASELINE
