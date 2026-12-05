"""Grade the saved answers in eval/answers.json with an LLM judge.

Per question, one judge call checks:
  - correctness: is each key fact stated, missing or contradicted in the answer?
  - the retrieval/generation split: is each key fact in the passages the model saw?
  - faithfulness: is each answer sentence that makes a claim supported by the
    passages it cites (or uncited)?
  - refusal: did the answer decline the question?

Sentence splitting, citation checks and scoring are done in code; the judge
only gives verdicts, and its quotes are checked against the real text.
Judgments are saved after every question and reused on a re-run when the
inputs have not changed, so a run stopped by a rate limit resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_assistant.config import Config  # noqa: E402
from rag_assistant.generator import citation_numbers  # noqa: E402

DEFAULT_EVAL_SET = ROOT / "eval" / "eval_set.json"
DEFAULT_ANSWERS = ROOT / "eval" / "answers.json"
DEFAULT_OUTPUT = ROOT / "eval" / "judgments.json"
# A different family from the generator (gpt-oss-20b), so the judge is less
# likely to favour answers written in its own style. (llama-3.3-70b was the
# first choice but is no longer offered on Groq.)
DEFAULT_JUDGE_MODEL = "qwen/qwen3.8-27b"
# Bump when the prompt or scoring changes, so cached judgments are redone.
PROMPT_VERSION = "2"
RATE_LIMIT_WAITS = (20, 40, 60)
# Groq caps qwen3.8-27b at 1,000 output tokens a minute on the free tier, so a
# reply asking for more can never be served; reasons and quotes are kept short.
MAX_OUTPUT_TOKENS = 1000
JSON_ATTEMPTS = 2
# A faithfulness drop bigger than this is a warning, not a failure: the judge's
# sentence grades are its least reliable check (kappa 0.79 against hand labels).
FAITHFULNESS_WARN_DROP = 0.05

FACT_VERDICTS = {"stated", "missing", "contradicted"}
SENTENCE_VERDICTS = {"supported", "partial", "unsupported"}

SYSTEM_PROMPT = """\
You grade answers written by a retrieval assistant for UK construction safety
and building regulations. The assistant was told to answer only from the
numbered passages and to cite each claim with [n].

Judge only from the texts you are given, never from your own knowledge.
Be strict and literal: a figure, limit or condition must match exactly to
count. Quotes must be copied word for word from the text they come from.
Reply with a single JSON object and nothing else."""


class JudgeError(Exception):
    """The judge's reply could not be used."""


class RateLimited(Exception):
    """Rate limits persisted after every wait."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Grade saved answers for correctness, faithfulness and refusals."
    )
    parser.add_argument("--answers", default=str(DEFAULT_ANSWERS), metavar="PATH")
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET), metavar="PATH")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), metavar="PATH")
    parser.add_argument("--model", default=DEFAULT_JUDGE_MODEL, help="Groq judge model")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore judgments already in the output file and redo every question",
    )
    parser.add_argument(
        "--baseline",
        metavar="PATH",
        help="Committed judgments to compare against (e.g. eval/judgments.json); "
        "exit 1 if a floor is broken",
    )
    args = parser.parse_args(argv)

    baseline = None
    if args.baseline:
        baseline_path = Path(args.baseline)
        if not baseline_path.is_file():
            print(f"Not found: {baseline_path}", file=sys.stderr)
            return 1
        if baseline_path.resolve() == Path(args.output).resolve():
            print(
                "--output is the baseline file; write the new run elsewhere "
                "(e.g. --output eval/judgments-new.json).",
                file=sys.stderr,
            )
            return 1
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["summary"]

    answers_path, eval_path = Path(args.answers), Path(args.eval_set)
    for path in (answers_path, eval_path):
        if not path.is_file():
            print(f"Not found: {path}", file=sys.stderr)
            return 1
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    try:
        pairs = _pair(items, answers["answers"])
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    output_path = Path(args.output)
    cached = {} if args.fresh else _cached_rows(output_path)
    Config.from_yaml(ROOT / "config.yaml")  # loads GROQ_API_KEY from .env / secrets
    client = None

    report = {
        "run": {
            "judged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "judge_model": args.model,
            "prompt_version": PROMPT_VERSION,
            "answers_file": str(answers_path),
            "answers_run": answers.get("run", {}),
        },
        "summary": {},
        "judgments": [],
    }

    stopped = False
    for index, (item, answer_row) in enumerate(pairs, start=1):
        key = _input_hash(args.model, item, answer_row)
        row = cached.get(answer_row["id"])
        if row and row.get("input_hash") == key and not row.get("error"):
            status = "cached"
        else:
            if client is None:
                client = _judge_client()
            try:
                row = judge_one(client, args.model, item, answer_row)
            except RateLimited as error:
                row = _error_row(item, answer_row, f"rate limited: {error}")
                stopped = True
            row["input_hash"] = key
            status = ""
        report["judgments"].append(row)
        report["summary"] = summarise(report["judgments"])
        _write_report(report, output_path)
        print(f"[{index}/{len(pairs)}] {_one_line(item['question'], 60)}  {_status(row)} {status}".rstrip())
        if stopped:
            print("\nStopped: rate limits did not clear. Re-run later; finished questions are kept.")
            break

    print()
    print(format_summary(report["summary"]))
    print(f"\nWrote {output_path.resolve()}")
    errors = sum(1 for row in report["judgments"] if row.get("error"))
    if stopped or errors:
        if baseline is not None:
            print("\nBaseline not compared: the run is incomplete.")
        return 1
    if baseline is not None:
        checks = compare_to_baseline(report["summary"], baseline)
        print()
        print(format_comparison(checks))
        if any(check["status"] == "FAIL" for check in checks):
            return 1
    return 0


# ---------------------------------------------------------------- pairing


def _pair(items: list[dict], answer_rows: list[dict]) -> list[tuple[dict, dict]]:
    if len(items) != len(answer_rows):
        raise ValueError(
            f"Eval set has {len(items)} questions but the answers file has {len(answer_rows)}."
        )
    pairs = []
    for index, (item, row) in enumerate(zip(items, answer_rows), start=1):
        if row.get("id") != index or row.get("question") != item.get("question"):
            raise ValueError(
                f"Answer {index} does not match the eval set question; regenerate the answers."
            )
        pairs.append((item, row))
    return pairs


# ---------------------------------------------------------------- sentences

_TRAILING_MARKERS = re.compile(r"([.!?])((?:\s*\[\d+\])+)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"'(])")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def split_sentences(answer: str) -> list[dict]:
    """Answer body as sentences, each with the [n] markers it carries.

    Markers placed after the full stop ("... edge. [1]") are moved before it
    so they stay with the sentence they belong to.
    """
    body = re.split(r"\n\s*Sources\s*\n", answer, maxsplit=1)[0]
    sentences: list[dict] = []
    for line in body.splitlines():
        line = _BULLET.sub("", line).strip()
        if not re.search(r"[A-Za-z0-9]", line):
            continue  # blank lines and table rules
        line = _TRAILING_MARKERS.sub(lambda m: f"{m.group(2)}{m.group(1)}", line)
        for text in _SENTENCE_END.split(line):
            text = text.strip()
            if re.search(r"[A-Za-z0-9]", text):
                sentences.append({"text": text, "cites": sorted(citation_numbers(text))})
    return sentences


# ---------------------------------------------------------------- judging


def judge_one(client, model: str, item: dict, answer_row: dict) -> dict:
    if answer_row.get("error") or not answer_row.get("answer"):
        return _error_row(item, answer_row, "no answer to judge")

    answer = answer_row["answer"]
    passages = answer_row.get("passages") or []
    sentences = split_sentences(answer)
    facts = item.get("key_facts") or []

    def ask(part: str, n_sentences: int | None, n_facts: int, attempts: int) -> dict:
        prompt = build_prompt(item, answer, passages, sentences, part=part)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        error = None
        for _ in range(attempts):
            try:
                return parse_verdict(_complete(client, model, messages), n_sentences, n_facts)
            except JudgeError as caught:
                error = caught
        raise error

    try:
        verdict = ask("both", len(sentences), len(facts), 1 if facts else JSON_ATTEMPTS)
        calls = 1
    except JudgeError as combined_error:
        if not facts:
            return _error_row(item, answer_row, f"JudgeError: {combined_error}")
        # A long answer with many facts can need a longer reply than the judge's
        # output limit allows, or the judge drops entries; grade it in two calls.
        try:
            graded = ask("sentences", len(sentences), 0, JSON_ATTEMPTS)
            checked = ask("facts", None, len(facts), JSON_ATTEMPTS)
        except JudgeError as error:
            return _error_row(item, answer_row, f"JudgeError: {error}")
        verdict = {**graded, "facts": checked["facts"]}
        calls = 2

    row = score_row(item, answer_row, sentences, verdict)
    row["judge_calls"] = calls
    return row


def build_prompt(
    item: dict,
    answer: str,
    passages: list[dict],
    sentences: list[dict],
    part: str = "both",
) -> str:
    """Judge prompt. part is "both", or "sentences" / "facts" for a split call."""
    with_sentences = part in ("both", "sentences")
    facts = (item.get("key_facts") or []) if part in ("both", "facts") else []
    parts = [f"QUESTION\n{item['question']}"]

    if passages:
        blocks = [f"[{p['n']}] {p.get('label', '')}\n{p['text'].strip()}" for p in passages]
        parts.append("PASSAGES THE ASSISTANT WAS GIVEN\n\n" + "\n\n".join(blocks))
    else:
        parts.append("PASSAGES THE ASSISTANT WAS GIVEN\n(none)")

    parts.append(f"ANSWER\n{answer.strip()}")
    if with_sentences:
        lines = [f"S{i}: {s['text']}" for i, s in enumerate(sentences, start=1)]
        parts.append("ANSWER SENTENCES\n" + ("\n".join(lines) if lines else "(none)"))
    if facts:
        fact_lines = [
            f"F{i}: {f['fact']}{' (required)' if f.get('required') else ''}"
            for i, f in enumerate(facts, start=1)
        ]
        parts.append("KEY FACTS\n" + "\n".join(fact_lines))
    if item.get("judge_note"):
        parts.append(f"NOTE FOR THE JUDGE\n{item['judge_note']}")

    tasks = [
        '"refused": true if the answer declines the question or says the documents '
        "do not cover it, instead of answering it; false otherwise."
    ]
    if with_sentences:
        tasks.append(
            'For every sentence S1..Sn give "claim": true if it states a fact, requirement, '
            "figure or recommendation; false if it only says what the passages do or do not "
            'cover, or is linking text. For a claim that cites [n], give "verdict": '
            '"supported" if the cited passages together say it, "partial" if they support only '
            'part of it or it overstates them, "unsupported" if they do not. For a claim with no '
            '[n], or a sentence that is not a claim, give "verdict": null. Give a "reason" of '
            "at most 12 words."
        )
    if facts:
        tasks.append(
            'For every key fact F1..Fn give "in_answer": "stated" if the answer says it '
            "(wording may differ, figures and conditions must match), \"contradicted\" if the "
            'answer gives a different figure or the opposite, "missing" otherwise; '
            '"answer_quote": the exact words from the answer that show it, or ""; '
            '"in_passages": true if any passage says it; "passage": that passage number or '
            'null; "passage_quote": the exact words from that passage, or "". '
            "Keep each quote under 20 words."
        )
    numbered = [f"{i}. {task}" for i, task in enumerate(tasks, start=1)]
    parts.append("\n".join(["TASKS", *numbered]))

    schema: dict = {"refused": False}
    if with_sentences:
        schema["sentences"] = [
            {"id": "S1", "claim": True, "verdict": "supported", "reason": "..."}
        ]
    if facts:
        schema["facts"] = [
            {
                "id": "F1",
                "in_answer": "stated",
                "answer_quote": "...",
                "in_passages": True,
                "passage": 1,
                "passage_quote": "...",
            }
        ]
    entries = (["sentence"] if with_sentences else []) + (["fact"] if facts else [])
    parts.append(
        "Reply with JSON in this shape, one entry per "
        + " and per ".join(entries)
        + ", in order:\n"
        + json.dumps(schema, indent=2)
    )
    return "\n\n".join(parts)


def parse_verdict(reply: str, n_sentences: int | None, n_facts: int) -> dict:
    """Check the judge's JSON. n_sentences=None skips sentences (a facts-only call)."""
    # Reasoning models may put their thinking before the JSON.
    text = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise JudgeError(f"reply is not JSON ({error})") from None
    if not isinstance(data, dict) or not isinstance(data.get("refused"), bool):
        raise JudgeError('reply has no true/false "refused"')

    sentences = data.get("sentences") or []
    if n_sentences is not None and len(sentences) != n_sentences:
        raise JudgeError(f"expected {n_sentences} sentence verdicts, got {len(sentences)}")
    for entry in sentences:
        if entry.get("verdict") not in SENTENCE_VERDICTS | {None}:
            raise JudgeError(f"bad sentence verdict {entry.get('verdict')!r}")

    facts = data.get("facts") or []
    if len(facts) != n_facts:
        raise JudgeError(f"expected {n_facts} fact verdicts, got {len(facts)}")
    for entry in facts:
        if entry.get("in_answer") not in FACT_VERDICTS:
            raise JudgeError(f"bad fact verdict {entry.get('in_answer')!r}")
    return data


# ---------------------------------------------------------------- scoring


def score_row(item: dict, answer_row: dict, sentences: list[dict], verdict: dict) -> dict:
    answer = answer_row["answer"]
    passages = {p["n"]: p["text"] for p in answer_row.get("passages") or []}
    should_refuse = bool(item.get("should_refuse"))
    refused = verdict["refused"]

    judged_sentences = []
    for sentence, entry in zip(sentences, verdict["sentences"]):
        claim = bool(entry.get("claim"))
        if not claim:
            label = None
        elif not sentence["cites"]:
            label = "uncited"
        else:
            label = entry.get("verdict") or "unsupported"
        judged_sentences.append(
            {**sentence, "claim": claim, "verdict": label, "reason": entry.get("reason", "")}
        )

    facts = []
    for fact, entry in zip(item.get("key_facts") or [], verdict.get("facts") or []):
        in_answer = entry["in_answer"]
        in_passages = bool(entry.get("in_passages"))
        passage = entry.get("passage") if in_passages else None
        answer_quote = entry.get("answer_quote") or ""
        passage_quote = entry.get("passage_quote") or ""
        failure = None
        if fact.get("required") and in_answer != "stated":
            # In the passages but not used: the generator's fault. Not in the
            # passages: the generator could not have stated it from them.
            failure = "generation" if in_passages else "retrieval"
        facts.append(
            {
                "fact": fact["fact"],
                "required": bool(fact.get("required")),
                "in_answer": in_answer,
                "answer_quote": answer_quote,
                "answer_quote_found": _quote_found(answer_quote, answer),
                "in_passages": in_passages,
                "passage": passage,
                "passage_quote": passage_quote,
                "passage_quote_found": _quote_found(passage_quote, passages.get(passage, "")),
                "failure": failure,
            }
        )

    cited_numbers = sorted(citation_numbers(answer))
    claims = [s for s in judged_sentences if s["claim"]]
    cited_claims = [s for s in claims if s["cites"]]
    required = [f for f in facts if f["required"]]
    optional = [f for f in facts if not f["required"]]

    row = {
        "id": answer_row["id"],
        "question": item["question"],
        "should_refuse": should_refuse,
        "error": None,
        "refused": refused,
        "out_of_range_citations": [n for n in cited_numbers if n not in passages],
        "no_citations": not cited_numbers,
        "claims": len(claims),
        "cited_claims": len(cited_claims),
        "supported": sum(1 for s in cited_claims if s["verdict"] == "supported"),
        "partial": sum(1 for s in cited_claims if s["verdict"] == "partial"),
        "unsupported": sum(1 for s in cited_claims if s["verdict"] == "unsupported"),
        "uncited_claims": len(claims) - len(cited_claims),
        "sentences": judged_sentences,
    }
    row["faithfulness"] = _ratio(row["supported"], row["cited_claims"])

    if should_refuse:
        # Declining is right; any claim made anyway must be backed by a passage.
        row["refusal_correct"] = refused and row["unsupported"] == 0 and row["uncited_claims"] == 0
    else:
        stated_required = sum(1 for f in required if f["in_answer"] == "stated")
        row.update(
            {
                "required_stated": stated_required,
                "required_total": len(required),
                "required_coverage": _ratio(stated_required, len(required)),
                "optional_stated": sum(1 for f in optional if f["in_answer"] == "stated"),
                "optional_total": len(optional),
                "contradicted": sum(1 for f in facts if f["in_answer"] == "contradicted"),
                "facts": facts,
            }
        )
        row["correct"] = (
            not refused
            and stated_required == len(required)
            and row["contradicted"] == 0
        )
    return row


def summarise(rows: list[dict]) -> dict:
    judged = [r for r in rows if not r.get("error")]
    answerable = [r for r in judged if not r["should_refuse"]]
    negatives = [r for r in judged if r["should_refuse"]]
    facts = [f for r in answerable for f in r["facts"]]
    cited_claims = sum(r["cited_claims"] for r in judged)
    supported = sum(r["supported"] for r in judged)
    coverages = [r["required_coverage"] for r in answerable if r["required_coverage"] is not None]
    return {
        "judged": len(judged),
        "errors": len(rows) - len(judged),
        "answerable": len(answerable),
        "correct": sum(1 for r in answerable if r["correct"]),
        "mean_required_coverage": _ratio(sum(coverages), len(coverages)),
        "required_facts_stated": sum(r["required_stated"] for r in answerable),
        "required_facts_total": sum(r["required_total"] for r in answerable),
        "contradicted_facts": sum(r["contradicted"] for r in answerable),
        "missed_required_retrieval": sum(1 for f in facts if f["failure"] == "retrieval"),
        "missed_required_generation": sum(1 for f in facts if f["failure"] == "generation"),
        "wrongly_refused": sum(1 for r in answerable if r["refused"]),
        "answers_without_citations": sum(
            1 for r in answerable if r["no_citations"] and not r["refused"]
        ),
        "out_of_range_citations": sum(len(r["out_of_range_citations"]) for r in judged),
        "cited_claims": cited_claims,
        "supported_claims": supported,
        "partial_claims": sum(r["partial"] for r in judged),
        "unsupported_claims": sum(r["unsupported"] for r in judged),
        "uncited_claims": sum(r["uncited_claims"] for r in judged),
        "faithfulness": _ratio(supported, cited_claims),
        "negatives": len(negatives),
        "refusals_correct": sum(1 for r in negatives if r["refusal_correct"]),
        "unverified_quotes": sum(
            1
            for f in facts
            if (f["answer_quote"] and not f["answer_quote_found"])
            or (f["passage_quote"] and not f["passage_quote_found"])
        ),
    }


def format_summary(s: dict) -> str:
    def pct(value):
        return "n/a" if value is None else f"{value:.3f}"

    return "\n".join(
        [
            f"Judged {s['judged']} answers ({s['errors']} errors)",
            "",
            "Correctness (answerable questions)",
            f"  fully correct            {s['correct']}/{s['answerable']}",
            f"  mean required coverage   {pct(s['mean_required_coverage'])}"
            f"  ({s['required_facts_stated']}/{s['required_facts_total']} required facts)",
            f"  contradicted facts       {s['contradicted_facts']}",
            f"  missed required facts    retrieval {s['missed_required_retrieval']}, "
            f"generation {s['missed_required_generation']}",
            f"  wrongly refused          {s['wrongly_refused']}",
            "",
            "Faithfulness (all answers)",
            f"  supported cited claims   {pct(s['faithfulness'])}"
            f"  ({s['supported_claims']}/{s['cited_claims']}; partial {s['partial_claims']}, "
            f"unsupported {s['unsupported_claims']})",
            f"  uncited claims           {s['uncited_claims']}",
            f"  answers with no [n]      {s['answers_without_citations']}",
            f"  out-of-range citations   {s['out_of_range_citations']}",
            "",
            f"Refusals                   {s['refusals_correct']}/{s['negatives']} correct",
            f"Judge quotes not found     {s['unverified_quotes']}",
        ]
    )


# ---------------------------------------------------------------- baseline


def compare_to_baseline(summary: dict, baseline: dict) -> list[dict]:
    """Check a new run's summary against the baseline's.

    Hard floors (FAIL): required facts stated, contradicted facts, refusals of
    the negatives, answerable questions wrongly refused. Faithfulness only
    warns, because the judge's sentence grades are noisier.
    """
    checks = []

    def add(name, base, new, worse, warn_only=False):
        status = ("WARN" if warn_only else "FAIL") if worse else "ok"
        checks.append({"check": name, "baseline": base, "new": new, "status": status})

    if summary["required_facts_total"] == baseline["required_facts_total"]:
        add(
            "required facts stated",
            f"{baseline['required_facts_stated']}/{baseline['required_facts_total']}",
            f"{summary['required_facts_stated']}/{summary['required_facts_total']}",
            summary["required_facts_stated"] < baseline["required_facts_stated"],
        )
    else:
        # The eval set's key facts changed, so counts are not comparable.
        add(
            "mean required coverage",
            baseline["mean_required_coverage"],
            summary["mean_required_coverage"],
            (summary["mean_required_coverage"] or 0) < (baseline["mean_required_coverage"] or 0),
        )
    add(
        "contradicted facts",
        baseline["contradicted_facts"],
        summary["contradicted_facts"],
        summary["contradicted_facts"] > baseline["contradicted_facts"],
    )
    add(
        "refusals correct",
        f"{baseline['refusals_correct']}/{baseline['negatives']}",
        f"{summary['refusals_correct']}/{summary['negatives']}",
        summary["negatives"] - summary["refusals_correct"]
        > baseline["negatives"] - baseline["refusals_correct"],
    )
    add(
        "wrongly refused",
        baseline["wrongly_refused"],
        summary["wrongly_refused"],
        summary["wrongly_refused"] > baseline["wrongly_refused"],
    )
    base_f, new_f = baseline["faithfulness"], summary["faithfulness"]
    add(
        "faithfulness",
        base_f,
        new_f,
        base_f is not None and new_f is not None and base_f - new_f > FAITHFULNESS_WARN_DROP,
        warn_only=True,
    )
    return checks


def format_comparison(checks: list[dict]) -> str:
    lines = ["Against the baseline"]
    for c in checks:
        lines.append(
            f"  {c['check']:<24} baseline {str(c['baseline']):<8}"
            f" new {str(c['new']):<8} {c['status']}"
        )
    failed = [c["check"] for c in checks if c["status"] == "FAIL"]
    warned = [c["check"] for c in checks if c["status"] == "WARN"]
    if failed:
        lines.append(f"FAILED: {', '.join(failed)}")
    elif warned:
        lines.append(f"Passed, but investigate: {', '.join(warned)}")
    else:
        lines.append("Passed")
    return "\n".join(lines)


# ---------------------------------------------------------------- helpers


def _judge_client():
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GROQ_API_KEY is not set. Add it to .env.")
    from groq import Groq

    return Groq(api_key=api_key)


def _complete(client, model: str, messages: list[dict]) -> str:
    for wait in (*RATE_LIMIT_WAITS, None):
        try:
            completion = client.chat.completions.create(
                model=model,
                temperature=0,
                max_tokens=MAX_OUTPUT_TOKENS,
                response_format={"type": "json_object"},
                messages=messages,
            )
            return completion.choices[0].message.content or ""
        except Exception as error:
            if type(error).__name__ != "RateLimitError":
                raise
            if "Request too large" in str(error):
                raise JudgeError(f"request too large: {error}") from None
            if wait is None:
                raise RateLimited(str(error)) from None
            print(f"  rate limited; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _error_row(item: dict, answer_row: dict, message: str) -> dict:
    return {
        "id": answer_row["id"],
        "question": item["question"],
        "should_refuse": bool(item.get("should_refuse")),
        "error": message,
    }


def _input_hash(model: str, item: dict, answer_row: dict) -> str:
    payload = {
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "item": item,
        "answer": answer_row.get("answer"),
        "passages": answer_row.get("passages"),
    }
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def _cached_rows(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return {row["id"]: row for row in report.get("judgments", [])}


_DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_DASHES)
    text = re.sub(r"\[\d+\]", " ", text)
    return " ".join(re.sub(r"[^\w\s.%-]", " ", text.lower()).split())


def _quote_found(quote: str, text: str) -> bool:
    """True if the judge's quote really appears in the text (or no quote given)."""
    if not quote:
        return True
    return _normalise(quote).strip(" .") in _normalise(text)


def _ratio(part: float, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def _status(row: dict) -> str:
    if row.get("error"):
        return f"ERROR {row['error']}"
    faithful = f"faithful {row['supported']}/{row['cited_claims']}"
    if row["uncited_claims"]:
        faithful += f", {row['uncited_claims']} uncited"
    if row["should_refuse"]:
        return f"refusal {'ok' if row['refusal_correct'] else 'WRONG'}  {faithful}"
    return f"required {row['required_stated']}/{row['required_total']}  {faithful}"


def _write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _one_line(text: str, width: int) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= width else collapsed[: width - 3] + "..."


if __name__ == "__main__":
    raise SystemExit(main())
