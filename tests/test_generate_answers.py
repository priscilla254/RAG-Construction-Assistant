import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_answers  # noqa: E402

EVAL_SET = """
[
  {
    "question": "How high should scaffold guard rails be?",
    "expected_source": "hsg150.pdf",
    "expected_section": "Guard rails (paragraphs 148-151)"
  },
  {
    "question": "Who won the 1966 World Cup?",
    "expected_source": null,
    "expected_section": null,
    "should_refuse": true
  }
]
"""


def _chunk(chunk_id: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source_doc": "hsg150.pdf",
        "title": "Health and safety in construction (HSG150)",
        "paragraph_numbers": "149",
        "page_number": 30,
    }


class RateLimitError(Exception):
    """Named like groq's error; the script matches on the class name."""


class _FakePipeline:
    def __init__(self, fail_on: str | None = None, rate_limits: int = 0) -> None:
        self.fail_on = fail_on
        self.rate_limits = rate_limits
        self.calls: list[tuple[str, bool]] = []

    def answer(self, question: str, show_all_sources=None) -> dict:
        self.calls.append((question, show_all_sources))
        if self.rate_limits:
            self.rate_limits -= 1
            raise RateLimitError("429 tokens per minute")
        if question == self.fail_on:
            raise RuntimeError("rate limited")
        chunks = [
            _chunk("hsg150_0089", "149 a main guard rail at least 950 mm above any edge"),
            _chunk("hsg150_empty", "   "),
            _chunk("hsg150_0090", "150 Barriers other than guard rails"),
        ]
        return {
            "answer": "The main guard rail must be at least 950 mm high [1]. Other barriers work too [2].",
            "sources": [],
            "retrieved_chunks": chunks,
        }


def _run(monkeypatch, tmp_path, pipeline, sleeps: list | None = None) -> tuple[int, dict]:
    eval_set = tmp_path / "eval_set.json"
    eval_set.write_text(EVAL_SET, encoding="utf-8")
    output = tmp_path / "answers.json"
    monkeypatch.setattr(generate_answers, "_pipeline", lambda config: pipeline)
    recorded = [] if sleeps is None else sleeps
    monkeypatch.setattr(generate_answers.time, "sleep", recorded.append)
    code = generate_answers.main([str(eval_set), "--output", str(output)])
    return code, json.loads(output.read_text(encoding="utf-8"))


def test_saves_answers_with_passages_numbered_as_the_model_saw_them(monkeypatch, tmp_path):
    pipeline = _FakePipeline()

    code, saved = _run(monkeypatch, tmp_path, pipeline)

    assert code == 0
    assert [call[1] for call in pipeline.calls] == [False, False]
    first = saved["answers"][0]
    assert first["id"] == 1
    assert first["question"] == "How high should scaffold guard rails be?"
    assert first["cited"] == [1, 2]
    assert first["error"] is None
    # The empty chunk is skipped, so [2] is the third retrieved chunk.
    assert [(p["n"], p["chunk_id"]) for p in first["passages"]] == [
        (1, "hsg150_0089"),
        (2, "hsg150_0090"),
    ]
    assert "950 mm" in first["passages"][0]["text"]
    assert first["passages"][0]["label"]
    assert saved["answers"][1]["id"] == 2


def test_records_the_run_settings(monkeypatch, tmp_path):
    _, saved = _run(monkeypatch, tmp_path, _FakePipeline())

    run = saved["run"]
    assert run["generation_model"]
    assert run["k"] >= 1
    assert "max_per_source" in run
    assert len(run["prompt_sha"]) == 12
    assert run["generated_at"]


def test_a_rate_limit_is_waited_out_and_retried(monkeypatch, tmp_path):
    sleeps: list = []

    code, saved = _run(monkeypatch, tmp_path, _FakePipeline(rate_limits=2), sleeps)

    assert code == 0
    assert sleeps == list(generate_answers.RATE_LIMIT_WAITS[:2])
    assert all(row["error"] is None for row in saved["answers"])


def test_a_rate_limit_that_persists_is_recorded_after_every_wait(monkeypatch, tmp_path):
    sleeps: list = []
    attempts = len(generate_answers.RATE_LIMIT_WAITS) + 1

    code, saved = _run(monkeypatch, tmp_path, _FakePipeline(rate_limits=attempts), sleeps)

    assert code == 1
    assert sleeps == list(generate_answers.RATE_LIMIT_WAITS)
    assert saved["answers"][0]["error"] == "RateLimitError: 429 tokens per minute"
    assert saved["answers"][1]["error"] is None


def test_a_failed_question_is_recorded_and_the_run_continues(monkeypatch, tmp_path, capsys):
    pipeline = _FakePipeline(fail_on="How high should scaffold guard rails be?")
    sleeps: list = []

    code, saved = _run(monkeypatch, tmp_path, pipeline, sleeps)

    assert code == 1
    assert sleeps == []  # only rate limits are retried
    failed, answered = saved["answers"]
    assert failed["answer"] is None
    assert failed["error"] == "RuntimeError: rate limited"
    assert answered["answer"] and answered["error"] is None
    assert "1/2 answered" in capsys.readouterr().out


def test_missing_eval_set_does_not_load_the_pipeline(monkeypatch, capsys):
    monkeypatch.setattr(
        generate_answers,
        "_pipeline",
        lambda config: (_ for _ in ()).throw(AssertionError("should not load")),
    )

    assert generate_answers.main(["does-not-exist.json"]) == 1
    assert "not found" in capsys.readouterr().err


def test_an_empty_answer_is_recorded_as_an_error(monkeypatch, tmp_path, capsys):
    class _EmptyFirst(_FakePipeline):
        def answer(self, question, show_all_sources=None):
            result = super().answer(question, show_all_sources)
            if question.startswith("How high"):
                result["answer"] = ""
            return result

    code, saved = _run(monkeypatch, tmp_path, _EmptyFirst())

    assert code == 1
    assert "empty answer" in saved["answers"][0]["error"]
    assert "1/2 answered" in capsys.readouterr().out


def test_passages_list_every_merged_chunk(monkeypatch, tmp_path):
    class _Merged(_FakePipeline):
        def answer(self, question, show_all_sources=None):
            result = super().answer(question, show_all_sources)
            result["retrieved_chunks"][0]["chunk_ids"] = ["hsg150_0088", "hsg150_0089"]
            return result

    _, saved = _run(monkeypatch, tmp_path, _Merged())

    passages = saved["answers"][0]["passages"]
    assert passages[0]["chunk_ids"] == ["hsg150_0088", "hsg150_0089"]
    assert passages[1]["chunk_ids"] == ["hsg150_0090"]


def _rerun(monkeypatch, tmp_path, pipeline, *extra) -> tuple[int, dict]:
    monkeypatch.setattr(generate_answers, "_pipeline", lambda config: pipeline)
    output = tmp_path / "answers.json"
    code = generate_answers.main(
        [str(tmp_path / "eval_set.json"), "--output", str(output), *extra]
    )
    return code, json.loads(output.read_text(encoding="utf-8"))


def test_resume_only_redoes_the_questions_that_errored(monkeypatch, tmp_path, capsys):
    first = _FakePipeline(fail_on="Who won the 1966 World Cup?")
    code, saved = _run(monkeypatch, tmp_path, first)
    assert code == 1 and saved["answers"][1]["error"]

    second = _FakePipeline()
    code, saved = _rerun(monkeypatch, tmp_path, second, "--resume")

    assert code == 0
    assert [call[0] for call in second.calls] == ["Who won the 1966 World Cup?"]
    assert all(row["error"] is None for row in saved["answers"])
    assert saved["run"]["resumed_at"]
    assert "keeping 1 answered, redoing 1" in capsys.readouterr().out


def test_resume_reapplies_the_marker_clean_up_to_kept_answers(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, _FakePipeline(fail_on="Who won the 1966 World Cup?"))
    output = tmp_path / "answers.json"
    saved = json.loads(output.read_text(encoding="utf-8"))
    saved["answers"][0]["answer"] = "At least 950 mm [1]149, [1]"
    output.write_text(json.dumps(saved), encoding="utf-8")

    _, saved = _rerun(monkeypatch, tmp_path, _FakePipeline(), "--resume")

    assert saved["answers"][0]["answer"] == "At least 950 mm [1]"
    assert saved["answers"][0]["cited"] == [1]


def test_resume_refuses_when_the_prompt_or_settings_changed(monkeypatch, tmp_path, capsys):
    _run(monkeypatch, tmp_path, _FakePipeline(fail_on="Who won the 1966 World Cup?"))
    output = tmp_path / "answers.json"
    saved = json.loads(output.read_text(encoding="utf-8"))
    saved["run"]["prompt_sha"] = "older"
    output.write_text(json.dumps(saved), encoding="utf-8")
    pipeline = _FakePipeline()

    code, _ = _rerun(monkeypatch, tmp_path, pipeline, "--resume")

    assert code == 1 and pipeline.calls == []
    assert "prompt_sha" in capsys.readouterr().err


def test_resume_needs_an_earlier_run(monkeypatch, tmp_path, capsys):
    (tmp_path / "eval_set.json").write_text(EVAL_SET, encoding="utf-8")

    monkeypatch.setattr(generate_answers, "_pipeline", lambda config: _FakePipeline())
    code = generate_answers.main(
        [str(tmp_path / "eval_set.json"), "--output", str(tmp_path / "none.json"), "--resume"]
    )

    assert code == 1
    assert "does not exist" in capsys.readouterr().err
