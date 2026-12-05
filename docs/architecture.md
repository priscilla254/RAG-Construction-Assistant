# Architecture

Design notes for the RAG construction assistant. Commands and working rules are in [CLAUDE.md](../CLAUDE.md).

## Corpus

Three PDFs, listed in `manifest.csv`. Chunking dispatches on each one's `doc_type`:

| PDF | `doc_type` |
|---|---|
| The Merged Approved Documents | `regulatory` |
| HSG141 | `procedural_guidance` |
| HSG150 | `broad_reference` |

## Pipeline

`ingest.py` → `chunker.py` → `vector_store.py` (Chroma) + `keyword_search.py` (BM25) → `retriever.py` → `generator.py` → `pipeline.py`. `RetrievalPipeline.answer()` is the single entry point used by both `app.py` and `scripts/cli.py`.

There is no package install: `scripts/*.py`, `app.py` and `tests/conftest.py` each insert `src/` onto `sys.path`. Scripts load `config.yaml` from the repo root.

## Modules

- **Config**: `config.yaml` → dataclasses in `config.py` (`Config.from_yaml`). Retrieval knobs (`k`, RRF weights, `max_per_source`) and model names live here. `config.py` also reads `GROQ_API_KEY` from `.streamlit/secrets.toml` itself (accepting TOML or `KEY=value`) instead of relying on `st.secrets`; `.env` wins if set.
- **Ingestion** (`ingest.py`): pdfplumber with column-gutter detection, header/footer stripping, watermark removal (`watermark.py`), and publisher front-matter detection (`publisher_matter.py`). Writes `data/cleaned/*.json`.
- **Chunking** is per-document, dispatched on `doc_type` in `DocumentChunker.chunk`. Approved Documents split on clause numbers (`3.24`, Part A's `2D1`) one Part at a time since numbering restarts per Part; HSG141 on numbered paragraphs with case-study boxes split into separate `chunk_type="case_study"` chunks; HSG150 on numbered paragraphs with section/topic forward-filled. Document-specific structure (regexes, ToC titles, part ranges) lives in `approved_documents.py`, `hsg141.py`, `hsg150.py`; `chunker.py` holds only strategies. `documents.py` is the filename → known-headings registry (kept separate to avoid an import cycle with `headings.py`). All strategies run `headings.trim_trailing_headings` so headings aren't stranded on the previous chunk. Page numbers are tracked via offsets into the flattened document since paragraphs span pages.
- **Embedded vs displayed text**: `Chunk.embedding_text` = context prefix (Part/section/clause) + body, used for embedding; `Chunk.text` (body only) is what the LLM sees, so the prefix can't leak into answers as a fake quote. Preserve this split.
- **Vector store**: collection is tagged with embedding model name and dimension; querying with a different model raises `ModelMismatchError`. `index_corpus` always rebuilds from scratch.
- **Retrieval** (`HybridRetriever`): reciprocal rank fusion `w_vec/(60+rank_vec) + w_bm25/(60+rank_bm25)`, then `_cap_per_source` walks the global ranking allowing at most `max_per_source` chunks per PDF. If the other PDFs can't fill `k`, it backfills from the skipped chunks in ranking order.
- **Generation**: system prompt restricts answers to retrieved passages; the source list is built from passage headings (not model output) so document names can't be invented. Merged Approved Documents cite by clause/section rather than page (bound-volume page numbers are meaningless). `show_all_sources` in config is true for debugging; the Streamlit app passes False (cited-only).
- **App** (`app.py`): pipeline cached with `@st.cache_resource`; includes a test gallery from `eval/eval_set.json`.

## Rejected: per-source hybrid retrieval

Running the hybrid search separately inside each PDF and merging the three lists was tried and dropped. It round-robinned weakly related PDFs into the top ranks and lowered recall@5 from 0.80 to 0.75. The global ranking with a per-PDF cap replaced it.

## Evaluation

`eval/eval_set.json`: 20 labeled questions + 5 unlabeled negatives (excluded from the mean). Gold is source PDF + paragraph/clause range, not chunk id — matching logic is in `eval/evaluator.py`. Shipped config (k=5, max 3 per PDF) scores recall@5 = 0.925 (18/20).

Committed results (baselines; do not overwrite). Only the two max-3-per-PDF files are scored with the current evaluator and eval set; the others predate the multi-range paragraph parsing and the revised expected sections, so compare them with care:

| File | Retriever | recall@k | Full hits |
|---|---|---|---|
| `results-k5-max-per-source.json` | **shipped**: global hybrid, max 3 per PDF | 0.925 | 18/20 |
| `results-k5.json` | global hybrid, no cap | 0.800 | 16/20 |
| `results-k5-per-source.json` | per-source hybrid (dropped) | 0.750 | 14/20 |
| `results-k10-max-per-source.json` | max 3 per PDF, k=10 | 0.925 | 18/20 |
| `results-k10.json` | no cap, k=10 | 0.875 | 17/20 |
| `results-k10-per-source.json` | per-source hybrid, k=10 | 0.900 | 17/20 |
