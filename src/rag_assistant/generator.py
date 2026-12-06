"""
Grounded answer generation via Groq.

The model only sees the question and the retrieved passages. Display
text is used (Chunk.text), not embedding_text, so the context prefix
does not leak into the answer. Claims are marked [n] in the sentence;
the source list is appended from passage headings so document names
cannot be invented.
"""

from __future__ import annotations

import math
import os
import re

from rag_assistant.config import GenerationConfig
from rag_assistant.documents import is_merged_approved_document

CITATION_RE = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = """\
You are a UK construction safety and building-regulations assistant.

Answer ONLY from the numbered passages in the user message. Do not use
prior knowledge or invent requirements, measurements or clause numbers.

Completeness
- Give every requirement in the passages that answers the question:
  each figure, limit, condition and exception. Do not stop at the
  headline figure.
- If the question has more than one part, answer each part. If the
  passages do not cover a part, say so for that part.
- If the passages do not cover the question at all, say only that the
  retrieved documents do not cover it, with no [n] markers.

Accuracy
- Keep each requirement's scope: who it applies to, which kind of
  building, and when. Do not widen it (a rule for 230 V tools is not a
  rule for all tools).
- If a passage says not to do something, say so plainly. Never describe
  how to do something a passage says not to do.
- Quote figures, limits and clause numbers only as they appear in a
  passage. Prefer the most specific passage when two conflict.

Citations
- Put one requirement in each sentence or bullet, and end it with the
  IEEE-style [n] of the passage it comes from. Do not collect markers
  into a list at the end.
- Write only the marker: no paragraph or clause numbers after it, no
  document names, no Sources section (that is added separately).

This is guidance from the source documents, not legal advice.
"""

# Paragraph or clause numbers the model copies after a marker.
_NUMBER = r"\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?"
# Glued to the marker, before punctuation, another marker or the line end:
# "[1]68", "[2]485-486", "[2]149, [2]".
_GLUED_NUMBER_RE = re.compile(r"(\[\d+\])" + _NUMBER + r"(?=[ \t]*(?:[,;.]|\[|\n|$))")
# After a space, only at the line end ("[4] 95", "[1] 1.5"); mid-line it may be
# the start of a real figure ("[1] 5, 6 or 7 m").
_SPACED_NUMBER_RE = re.compile(r"(\[\d+\])[ \t]+" + _NUMBER + r"(?=[ \t]*(?:\n|$))")
# The same marker repeated: "[2], [2]" or "[2][2]".
_REPEATED_MARKER_RE = re.compile(r"(\[(\d+)\])(?:[ \t]*,?[ \t]*\[\2\])+")


def strip_copied_numbers(text: str) -> str:
    """Drop paragraph numbers copied after [n] markers, then repeated markers."""
    text = _GLUED_NUMBER_RE.sub(r"\1", text)
    text = _SPACED_NUMBER_RE.sub(r"\1", text)
    return _REPEATED_MARKER_RE.sub(r"\1", text)


# Measured on Groq for this corpus: ~3.6 characters per token. 3.5 errs on
# the side of overestimating the prompt, so the request stays under the cap.
CHARS_PER_TOKEN = 3.5
# Per-message overhead in the chat format.
TOKENS_PER_MESSAGE = 4
# Never ask for fewer answer tokens than this: gpt-oss reasons first.
MIN_ANSWER_TOKENS = 1024


def estimate_prompt_tokens(messages: list[dict]) -> int:
    """Rough token count of a chat prompt, rounded up."""
    chars = sum(len(message.get("content") or "") for message in messages)
    return math.ceil(chars / CHARS_PER_TOKEN) + TOKENS_PER_MESSAGE * len(messages)


def answer_token_budget(messages: list[dict], max_tokens: int, request_limit: int) -> int:
    """max_tokens, lowered so prompt + max_tokens fits the provider's per-request cap."""
    if request_limit <= 0:
        return max_tokens
    room = request_limit - estimate_prompt_tokens(messages)
    return max(MIN_ANSWER_TOKENS, min(max_tokens, room))

MISSING_CONTEXT = (
    "I do not have retrieved passages for this question, so I cannot "
    "answer from the construction documents."
)


class Generator:
    def __init__(self, config: GenerationConfig, client=None) -> None:
        self.config = config
        self._client = client

    @property
    def client(self):
        if self._client is None:
            if self.config.provider != "groq":
                raise NotImplementedError(
                    f"generation.provider {self.config.provider!r} is not supported"
                )
            api_key = os.environ.get("GROQ_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
                )
            from groq import Groq

            self._client = Groq(api_key=api_key)
        return self._client

    def generate(
        self,
        question: str,
        retrieved_chunks: list[dict],
        show_all_sources: bool | None = None,
    ) -> str:
        """Return an answer grounded in the retrieved chunks.

        `show_all_sources` overrides `config.show_all_sources` when set
        (Streamlit demo passes False; spot-checks leave the default True).
        """
        passages = _format_passages(retrieved_chunks)
        if not passages:
            return MISSING_CONTEXT

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Passages:\n\n{passages}\n\n"
                    f"Question: {question.strip()}\n\n"
                    "Answer the question using only the passages above, "
                    "following the rules."
                ),
            },
        ]
        text = self._complete(messages)
        if not text:
            text = self._complete(messages)
        text = strip_copied_numbers(text)
        include_all = (
            self.config.show_all_sources
            if show_all_sources is None
            else show_all_sources
        )
        sources = _format_source_list(
            retrieved_chunks,
            answer=text,
            show_all_sources=include_all,
        )
        if not text or not sources:
            return text
        return f"{text}\n\nSources\n{sources}"

    def _complete(self, messages: list[dict]) -> str:
        completion = self.client.chat.completions.create(
            model=self.config.model_name,
            temperature=self.config.temperature,
            max_tokens=answer_token_budget(
                messages, self.config.max_tokens, self.config.request_token_limit
            ),
            messages=messages,
        )
        return (completion.choices[0].message.content or "").strip()


def _format_passages(chunks: list[dict]) -> str:
    blocks: list[str] = []
    for index, chunk in cited_passages(chunks):
        body = (chunk.get("text") or "").strip()
        blocks.append(
            f"[{index}] {passage_label(chunk)}\nPassage text:\n{body}"
        )
    return "\n\n".join(blocks)


def citation_numbers(answer: str) -> set[int]:
    """IEEE [n] markers found in the answer body."""
    return {int(number) for number in CITATION_RE.findall(answer)}


def cited_passages(
    chunks: list[dict],
    answer: str = "",
    show_all_sources: bool = True,
) -> list[tuple[int, dict]]:
    """Number non-empty retrieved chunks 1..n, optionally keeping only [n] cites."""
    numbered: list[tuple[int, dict]] = []
    index = 0
    for chunk in chunks:
        if not (chunk.get("text") or "").strip():
            continue
        index += 1
        numbered.append((index, chunk))
    if show_all_sources:
        return numbered
    cited = citation_numbers(answer)
    return [(i, chunk) for i, chunk in numbered if i in cited]


def _format_source_list(
    chunks: list[dict],
    answer: str = "",
    show_all_sources: bool = True,
) -> str:
    return "\n".join(
        f"[{index}] {passage_label(chunk)}"
        for index, chunk in cited_passages(
            chunks, answer=answer, show_all_sources=show_all_sources
        )
    )


def passage_label(chunk: dict) -> str:
    """Human-readable citation line for a retrieved chunk."""
    # The context prefix is the citation trail built at chunk time
    # ("Approved Document B: Fire safety — … clause 2.1"). Prefer it
    # over the merged-file title, which does not name the Part.
    prefix = (chunk.get("context_prefix") or "").strip()
    if prefix:
        extra = []
        if _cite_page_number(chunk):
            extra.append(f"p.{chunk['page_number']}")
        return " — ".join([prefix, *extra])

    parts: list[str] = []
    title = chunk.get("title") or chunk.get("source_doc") or ""
    if title:
        parts.append(title)
    if chunk.get("part_code"):
        parts.append(f"Part {chunk['part_code']}")
    if chunk.get("section"):
        parts.append(chunk["section"])
    if chunk.get("clause_number"):
        parts.append(f"clause {chunk['clause_number']}")
    if chunk.get("paragraph_numbers"):
        numbers = chunk["paragraph_numbers"]
        label = "paragraphs" if "-" in str(numbers) else "paragraph"
        parts.append(f"{label} {numbers}")
    if _cite_page_number(chunk):
        parts.append(f"p.{chunk['page_number']}")
    return " — ".join(parts) if parts else "source"


def _cite_page_number(chunk: dict) -> bool:
    if not chunk.get("page_number"):
        return False
    return not is_merged_approved_document(chunk)
