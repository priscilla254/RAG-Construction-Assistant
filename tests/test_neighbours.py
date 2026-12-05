from rag_assistant.chunker import Chunk
from rag_assistant.neighbours import ChunkIndex, select_passages
from rag_assistant.retriever import HybridRetriever

SEP = " — "


def _chunk(cid, para, section="Section 3: Work at height", source="hsg150.pdf",
           topic="Guard rails", text=None, prefix=True):
    context = SEP.join(["HSG150", section, topic, f"paragraph {para}"]) if prefix else ""
    return Chunk(
        chunk_id=cid, source_doc=source, title="HSG150", source_url="", doc_type="",
        chunk_type="procedural_guidance", section=section, page_number=para,
        text=text or f"{para} text of paragraph {para}.", paragraph_numbers=str(para),
        context_prefix=context, topic=topic,
    )


CHUNKS = [
    _chunk("h1", 148),
    _chunk("h2", 149),
    _chunk("h3", 150),
    _chunk("h4", 151, topic="Brick guards"),
    _chunk("h5", 152),
    _chunk("h6", 200, section="Section 4: Excavation"),
    _chunk("ad1", 1, source="ad.pdf", section="Section 1"),
    _chunk("ad2", 2, source="ad.pdf", section="Section 1"),
]
INDEX = ChunkIndex(CHUNKS)


def _hit(cid):
    chunk = next(c for c in CHUNKS if c.chunk_id == cid)
    return {"chunk_id": cid, "source_doc": chunk.source_doc, "text": chunk.text,
            "context_prefix": chunk.context_prefix, "paragraph_numbers": chunk.paragraph_numbers,
            "section": chunk.section, "rrf_score": 1.0}


def _ids(passages):
    return [p["chunk_ids"] for p in passages]


def test_a_window_widens_within_its_section_only():
    assert INDEX.span("h2", 1, 10_000) == (0, 2)
    # h5 is the last chunk of its section; h6 starts another.
    assert INDEX.span("h5", 1, 10_000) == (3, 4)
    assert INDEX.span("h6", 1, 10_000) == (5, 5)
    assert INDEX.span("missing", 1, 10_000) is None


def test_the_character_budget_keeps_large_neighbours_out():
    big = ChunkIndex([_chunk("a", 1), _chunk("b", 2), _chunk("c", 3, text="x" * 5000)])
    # "a" fits before "b"; the 5000-character "c" does not fit after it.
    assert big.span("b", 1, 4000) == (0, 1)


def test_overlapping_windows_merge_into_one_passage_with_the_merged_range():
    passages = select_passages([_hit("h2"), _hit("h4"), _hit("ad1")], top_k=5,
                               max_per_source=3, index=INDEX, window=1)

    assert _ids(passages) == [["h1", "h2", "h3", "h4", "h5"], ["ad1", "ad2"]]
    merged = passages[0]
    assert merged["chunk_id"] == "h2"  # the best-ranked hit
    assert merged["paragraph_numbers"] == "148-152"
    # Topics differ (Guard rails / Brick guards), so only the shared trail is kept.
    assert merged["context_prefix"] == SEP.join(["HSG150", "Section 3: Work at height",
                                                 "paragraphs 148-152"])
    assert merged["text"].startswith("148 text") and "\n\n152 text" in merged["text"]


def test_a_hit_already_inside_a_passage_is_skipped_and_frees_its_slot():
    ranked = [_hit("h2"), _hit("h3"), _hit("h6"), _hit("ad1")]

    passages = select_passages(ranked, top_k=3, max_per_source=3, index=INDEX, window=1)

    # h3 adds nothing new, so it does not widen the passage or use a slot.
    assert _ids(passages) == [["h1", "h2", "h3"], ["h6"], ["ad1", "ad2"]]


def test_the_per_pdf_cap_counts_hits_so_merging_cannot_snowball():
    ranked = [_hit("h1"), _hit("h4"), _hit("h6"), _hit("h5"), _hit("ad1")]

    passages = select_passages(ranked, top_k=5, max_per_source=2, index=INDEX, window=1)

    # h1 and h4 merge and use up the cap of 2 hsg150 hits, so h6 waits for
    # backfill; h5 is already covered; ad1 takes a slot; then h6 backfills.
    assert _ids(passages) == [["h1", "h2", "h3", "h4", "h5"], ["ad1", "ad2"], ["h6"]]


def test_backfill_never_extends_an_existing_passage():
    ranked = [_hit("h1"), _hit("h4")]

    passages = select_passages(ranked, top_k=5, max_per_source=1, index=INDEX, window=1)

    # h4 is over the cap; in backfill its window touches h1's passage, so it is dropped.
    assert _ids(passages) == [["h1", "h2"]]


def test_hsg141_style_sections_merge_on_the_part_and_label_the_paragraphs():
    chunks = [
        _chunk("e1", 0, section="Part 2: Managing risks (para 67)", prefix=False),
        _chunk("e2", 0, section="Part 2: Managing risks (para 68, case study)", prefix=False),
    ]
    for chunk in chunks:
        chunk.paragraph_numbers = ""
    hit = {"chunk_id": "e1", "source_doc": "hsg150.pdf", "section": chunks[0].section}

    [passage] = select_passages([hit], 5, 3, ChunkIndex(chunks), window=1)

    assert passage["chunk_ids"] == ["e1", "e2"]
    assert passage["section"] == "Part 2: Managing risks"
    assert passage["paragraph_numbers"] == "67-68"


class _Store:
    def query(self, embedding, k, **kwargs):
        return [_hit("h3")]


class _Keywords:
    chunks = CHUNKS

    def search(self, query, k):
        return []


class _Embedder:
    model_name = "m"
    dimension = 4

    def embed_query(self, query):
        return [0.0] * 4


def test_the_retriever_expands_only_when_the_window_is_set():
    def retriever(window):
        return HybridRetriever(_Store(), _Keywords(), _Embedder(), k=5, vector_weight=0.7,
                               keyword_weight=0.3, neighbour_window=window)

    assert retriever(1).retrieve("guard rails")[0]["chunk_ids"] == ["h2", "h3", "h4"]
    assert "chunk_ids" not in retriever(0).retrieve("guard rails")[0]
