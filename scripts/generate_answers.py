"""Answer every eval question once and save answers with the passages the model saw.

The judge scores this file instead of calling the pipeline itself, so a judge
re-run costs no generation calls and always grades the same answers.

--resume keeps the answered questions from an earlier run to the same output
file and only asks again for the ones that errored (e.g. after Groq's daily
token limit). It refuses if the run settings or the prompt have changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_assistant.config import Config  # noqa: E402
from rag_assistant.generator import (  # noqa: E402
    SYSTEM_PROMPT,
    cited_passages,
    citation_numbers,
    passage_label,
    strip_copied_numbers,
)
from rag_assistant.pipeline import RetrievalPipeline  # noqa: E402

DEFAULT_EVAL_SET = ROOT / "eval" / "eval_set.json"
DEFAULT_OUTPUT = ROOT / "eval" / "answers.json"
# Groq's free tier allows ~8k tokens a minute and one question uses ~3k, so a
# batch run hits the limit; the client's own retries give up too early.
RATE_LIMIT_WAITS = (20, 40, 60)
# Run-info keys that may differ between a run and its resumption.
_RUN_KEYS_ALLOWED_TO_DIFFER = {"generated_at", "git_commit", "resumed_at"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate an answer for every eval question and save it with its passages."
    )
    parser.add_argument(
        "eval_set",
        nargs="?",
        default=str(DEFAULT_EVAL_SET),
        help="JSON eval set (default: eval/eval_set.json)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        metavar="PATH",
        help="JSON answers path (default: eval/answers.json)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep answered questions already in --output; only redo the ones that errored",
    )
    args = parser.parse_args(argv)

    eval_path = Path(args.eval_set)
    if not eval_path.is_file():
        print(f"Eval set not found: {eval_path}", file=sys.stderr)
        return 1
    items = json.loads(eval_path.read_text(encoding="utf-8"))

    config = Config.from_yaml(ROOT / "config.yaml")
    print(
        f"Loading retriever and {config.generation.model_name} "
        f"(k={config.retrieval.k})...",
        flush=True,
    )
    output_path = Path(args.output)
    run = _run_info(config, eval_path)
    kept: dict[int, dict] = {}
    if args.resume:
        try:
            run, kept = _resumable(output_path, run, items)
        except ValueError as error:
            print(f"Cannot resume: {error}", file=sys.stderr)
            return 1
        print(f"Resuming: keeping {len(kept)} answered, redoing {len(items) - len(kept)}.")
    pipeline = _pipeline(config) if len(kept) < len(items) else None
    report = {"run": run, "answers": []}

    failures = 0
    for index, item in enumerate(items, start=1):
        if index in kept:
            report["answers"].append(kept[index])
            continue
        row = _answer_row(pipeline, index, item)
        report["answers"].append(row)
        _write_report(report, output_path)
        if row["error"]:
            failures += 1
            status = f"ERROR {row['error']}"
        else:
            status = f"cited {row['cited'] or 'nothing'}"
        print(f"[{index}/{len(items)}] {_one_line(item.get('question') or '', 70)}  {status}")

    print(f"\n{len(items) - failures}/{len(items)} answered. Wrote {output_path.resolve()}")
    return 1 if failures else 0


def _pipeline(config: Config) -> RetrievalPipeline:
    return RetrievalPipeline.from_config(config)


def _answer_row(pipeline, index: int, item: dict) -> dict:
    question = item.get("question") or ""
    row = {
        "id": index,
        "question": question,
        "answer": None,
        "cited": [],
        "passages": [],
        "error": None,
    }
    for wait in (*RATE_LIMIT_WAITS, None):
        try:
            result = pipeline.answer(question, show_all_sources=False)
            break
        except Exception as error:  # one failed call should not lose the rest of the run
            if wait is None or type(error).__name__ != "RateLimitError":
                row["error"] = f"{type(error).__name__}: {error}"
                return row
            print(f"  rate limited; retrying in {wait}s", flush=True)
            time.sleep(wait)

    answer = result["answer"]
    if not answer.strip():
        # gpt-oss can spend its whole max_tokens on reasoning and return nothing.
        row["error"] = "empty answer (the model may have hit generation.max_tokens)"
    row["answer"] = answer
    row["cited"] = sorted(citation_numbers(answer))
    # Same numbering the generator used, so [n] in the answer maps to passage n.
    row["passages"] = [
        {
            "n": n,
            "chunk_id": chunk.get("chunk_id", ""),
            # Every chunk merged into this passage (neighbour expansion).
            "chunk_ids": chunk.get("chunk_ids") or [chunk.get("chunk_id", "")],
            "source_doc": chunk.get("source_doc", ""),
            "label": passage_label(chunk),
            "text": chunk.get("text", ""),
        }
        for n, chunk in cited_passages(result["retrieved_chunks"])
    ]
    return row


def _resumable(path: Path, run: dict, items: list[dict]) -> tuple[dict, dict[int, dict]]:
    """Earlier run info and its answered rows, if they can be reused."""
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    earlier = json.loads(path.read_text(encoding="utf-8"))
    old_run = earlier.get("run", {})
    changed = sorted(
        key
        for key in (set(run) | set(old_run)) - _RUN_KEYS_ALLOWED_TO_DIFFER
        if run.get(key) != old_run.get(key)
    )
    if changed:
        raise ValueError(f"run settings changed ({', '.join(changed)}); start a fresh run")
    kept = {}
    for row in earlier.get("answers", []):
        index = row.get("id")
        if (
            isinstance(index, int)
            and 1 <= index <= len(items)
            and row.get("question") == items[index - 1].get("question")
            and not row.get("error")
        ):
            # Re-apply the marker clean-up in case it changed since the row was saved.
            row["answer"] = strip_copied_numbers(row["answer"])
            row["cited"] = sorted(citation_numbers(row["answer"]))
            kept[index] = row
    resumed = dict(old_run)
    resumed["resumed_at"] = run["generated_at"]
    return resumed, kept


def _run_info(config: Config, eval_path: Path) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "eval_set": str(eval_path),
        "generation_model": config.generation.model_name,
        "temperature": config.generation.temperature,
        "embedding_model": config.embedding.model_name,
        "k": config.retrieval.k,
        "max_per_source": config.retrieval.max_per_source,
        "neighbour_window": config.retrieval.neighbour_window,
        "max_tokens": config.generation.max_tokens,
        "request_token_limit": config.generation.request_token_limit,
        # The prompt is not in the git commit until it is committed.
        "prompt_sha": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12],
    }


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _one_line(text: str, width: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= width:
        return collapsed
    return collapsed[: width - 3] + "..."


if __name__ == "__main__":
    raise SystemExit(main())
