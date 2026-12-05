"""
Widen retrieved chunks to their neighbours and merge overlapping windows.

Chunks are cut at paragraph or clause boundaries and are small, so the
chunk that best matches a question often sits next to the one holding the
figures: HSG150 paragraphs 150-151 are retrieved for scaffold guard rails,
but the 950 mm and 470 mm figures are in paragraph 149.

Each selected hit is widened by `window` chunks either side, staying inside
the same PDF, Approved Document part and section, and within a character
budget so a large chunk does not drag in large neighbours. Windows in the
same section that overlap or touch are merged into one passage, so text is
not repeated and the slot it would have used goes to the next hit. The
per-PDF cap still counts hits, so the freed slot goes to another PDF
unless none can fill it.

Only the passage handed to the generator changes; the index, the chunks
and their embedding text are untouched.
"""

from __future__ import annotations

import re

from rag_assistant.chunker import Chunk

# HSG141 sections end with the paragraph: "Part 2: ... (para 68, case study)".
_PARA_SUFFIX_RE = re.compile(r"\s*\(paras?\b[^)]*\)\s*$", re.I)
_PARA_IN_SECTION_RE = re.compile(r"\(paras?\s+(\d+)(?:\s*-\s*(\d+))?", re.I)
_PARA_FIELD_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
# Trailing citation segment of a context prefix: "paragraphs 148-149", "clause 3.2".
_NUMBER_SEGMENT_RE = re.compile(r"^(?:paragraphs?|clauses?)\s+\S+$", re.I)
_PREFIX_SEP = " — "


class ChunkIndex:
    """Chunks in document order, grouped so a window never leaves its section."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._position = {chunk.chunk_id: i for i, chunk in enumerate(self._chunks)}
        self._keys = [_group_key(chunk) for chunk in self._chunks]

    def position(self, chunk_id: str) -> int | None:
        return self._position.get(chunk_id)

    def span(self, chunk_id: str, window: int, max_chars: int) -> tuple[int, int] | None:
        """Positions [lo, hi] of the chunk widened by up to `window` either side.

        Neighbours are added nearest first (before, then after) while they
        are in the same group and the window's text stays within max_chars;
        a side stops at the first neighbour that does not fit.
        """
        i = self._position.get(chunk_id)
        if i is None:
            return None
        key = self._keys[i]
        if key is None:
            return i, i
        lo = hi = i
        size = len(self._chunks[i].text)
        open_before = open_after = True
        for _ in range(window):
            for side in ("before", "after"):
                if side == "before" and open_before:
                    j = lo - 1
                elif side == "after" and open_after:
                    j = hi + 1
                else:
                    continue
                fits = (
                    0 <= j < len(self._chunks)
                    and self._keys[j] == key
                    and size + len(self._chunks[j].text) <= max_chars
                )
                if not fits:
                    if side == "before":
                        open_before = False
                    else:
                        open_after = False
                    continue
                size += len(self._chunks[j].text)
                if side == "before":
                    lo = j
                else:
                    hi = j
        return lo, hi

    def key(self, position: int):
        return self._keys[position]

    def chunks(self, lo: int, hi: int) -> list[Chunk]:
        return self._chunks[lo : hi + 1]


def _group_key(chunk: Chunk) -> tuple[str, str, str] | None:
    """(PDF, Approved Document part, section); None if the section is unknown."""
    section = _PARA_SUFFIX_RE.sub("", chunk.section or "").strip()
    if not section:
        return None
    return chunk.source_doc, chunk.part_code or "", section


def select_passages(
    ranked: list[dict],
    top_k: int,
    max_per_source: int,
    index: ChunkIndex,
    window: int,
    max_window_chars: int = 4000,
) -> list[dict]:
    """Take top_k merged passages from a fused ranking.

    Walks the ranking like `_cap_per_source`, which caps hits per PDF:
    - a hit already inside a chosen passage adds nothing and is skipped;
    - a hit under its PDF's cap is widened; if its window overlaps or touches
      a passage in the same section the two merge (no new slot), otherwise
      it starts a new passage;
    - hits over the cap backfill any slots left at the end, as new passages
      only, so a passage never grows past its PDF's cap of hits.
    """
    if top_k < 1:
        return []
    passages: list[dict] = []
    hits_per_source: dict[str, int] = {}
    overflow: list[dict] = []

    def covered(hit: dict) -> bool:
        position = index.position(str(hit.get("chunk_id") or ""))
        return position is not None and any(
            p["lo"] is not None and p["lo"] <= position <= p["hi"] for p in passages
        )

    def touching(key, lo: int, hi: int) -> list[dict]:
        if key is None:
            return []
        return [
            p for p in passages
            if p["key"] == key and lo <= p["hi"] + 1 and p["lo"] <= hi + 1
        ]

    def span_of(hit: dict):
        span = index.span(str(hit.get("chunk_id") or ""), window, max_window_chars)
        if span is None:
            return None, None, None
        return index.key(span[0]), span[0], span[1]

    for hit in ranked:
        if len(passages) >= top_k:
            break
        if covered(hit):
            continue
        source = hit.get("source_doc") or ""
        if max_per_source > 0 and source and hits_per_source.get(source, 0) >= max_per_source:
            overflow.append(hit)
            continue
        hits_per_source[source] = hits_per_source.get(source, 0) + 1
        key, lo, hi = span_of(hit)
        joined = touching(key, lo, hi)
        if joined:
            first = joined[0]
            for other in joined[1:]:
                first["lo"] = min(first["lo"], other["lo"])
                first["hi"] = max(first["hi"], other["hi"])
                passages.remove(other)
            first["lo"] = min(first["lo"], lo)
            first["hi"] = max(first["hi"], hi)
        else:
            passages.append({"key": key, "lo": lo, "hi": hi, "anchor": hit})

    for hit in overflow:
        if len(passages) >= top_k:
            break
        if covered(hit):
            continue
        key, lo, hi = span_of(hit)
        if touching(key, lo, hi):
            continue
        passages.append({"key": key, "lo": lo, "hi": hi, "anchor": hit})

    return [_passage(p, index) for p in passages]


def _passage(passage: dict, index: ChunkIndex) -> dict:
    anchor = passage["anchor"]
    row = dict(anchor)
    if passage["lo"] is None:
        row["chunk_ids"] = [anchor.get("chunk_id", "")]
        return row
    members = index.chunks(passage["lo"], passage["hi"])
    row["chunk_ids"] = [chunk.chunk_id for chunk in members]
    if len(members) == 1:
        return row

    first = members[0]
    paragraphs = _paragraph_range(members)
    clauses = _clause_range(members)
    row.update(
        {
            "text": "\n\n".join(chunk.text.strip() for chunk in members),
            "page_number": first.page_number,
            "section": passage["key"][2],
            "paragraph_numbers": paragraphs,
            "clause_number": clauses,
            "topic": _common(chunk.topic for chunk in members),
            "subtopic": _common(chunk.subtopic for chunk in members),
            "context_prefix": _merged_prefix(members, paragraphs, clauses),
        }
    )
    return row


def _paragraph_range(members: list[Chunk]) -> str:
    numbers: list[int] = []
    for chunk in members:
        match = _PARA_FIELD_RE.match((chunk.paragraph_numbers or "").strip())
        if not match:
            match = _PARA_IN_SECTION_RE.search(chunk.section or "")
        if match:
            numbers.append(int(match.group(1)))
            numbers.append(int(match.group(2) or match.group(1)))
    if not numbers:
        return ""
    low, high = min(numbers), max(numbers)
    return str(low) if low == high else f"{low}-{high}"


def _clause_range(members: list[Chunk]) -> str:
    clauses = [c.clause_number.strip() for c in members if (c.clause_number or "").strip()]
    if not clauses:
        return ""
    start = clauses[0].split("-")[0]
    end = clauses[-1].split("-")[-1]
    return start if start == end else f"{start}-{end}"


def _merged_prefix(members: list[Chunk], paragraphs: str, clauses: str) -> str:
    """Segments every member's prefix shares, then the merged number range."""
    prefixes = [chunk.context_prefix for chunk in members if chunk.context_prefix]
    if not prefixes:
        return ""
    split = []
    for prefix in prefixes:
        segments = prefix.split(_PREFIX_SEP)
        if _NUMBER_SEGMENT_RE.match(segments[-1].strip()):
            segments = segments[:-1]
        split.append(segments)
    common: list[str] = []
    for segments in zip(*split):
        if any(segment != segments[0] for segment in segments):
            break
        common.append(segments[0])
    if clauses:
        common.append(f"{'clauses' if '-' in clauses else 'clause'} {clauses}")
    elif paragraphs:
        common.append(f"{'paragraphs' if '-' in paragraphs else 'paragraph'} {paragraphs}")
    return _PREFIX_SEP.join(common)


def _common(values) -> str:
    values = set(values)
    return values.pop() if len(values) == 1 else ""
