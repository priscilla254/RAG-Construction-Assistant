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
- **Neighbour expansion** (`neighbours.py`, `retrieval.neighbour_window: 1`): chunks are small and cut at paragraph or clause boundaries, so the best-matching chunk often sits next to the one holding the figures (Q1 retrieves HSG150 paras 150–151; the 950 mm / 470 mm rail heights are in para 149). Each selected hit is widened by one chunk either side within the same PDF, Approved Document part and section, nearest first, while the window stays within 4,000 characters (so the ~2,300-character HSG150 appendix chunks do not pull in neighbours). Windows that overlap or touch merge into one `[n]` passage labelled with the merged paragraph or clause range; it keeps the best hit's `chunk_id` and lists every chunk in `chunk_ids`. The per-PDF cap still counts hits, so a slot freed by merging goes to another PDF; a hit already inside a passage is skipped; backfill hits never extend a passage. Only the passage text changes: chunks, embeddings and `embedding_text` are untouched. `neighbour_window: 0` restores plain `_cap_per_source`. Recall@5 is 0.925 either way (`run_eval.py --neighbour-window 0` to compare); the gain is in the facts the generator sees.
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

## Answer quality

`scripts/generate_answers.py` saves an answer and its passages for every eval question (`eval/answers.json`); `scripts/judge_answers.py` grades them with a judge model from a different family (`eval/judgments.json`). The judge checks each `key_facts` entry against the answer and the passages, grades every cited sentence against the passages it cites, and checks refusals. A missed required fact counts as a retrieval failure if it is not in the passages and a generation failure if it is. `--baseline eval/judgments.json` compares a new run with the baseline below: required facts stated, contradicted facts, refusals and wrongly refused questions are hard floors (exit 1); faithfulness warns on a drop of more than 0.05 (`FAITHFULNESS_WARN_DROP`).

Baseline (`eval/judgments.json`; answers from commit `02aeccd` with neighbour expansion (`neighbour_window: 1`), generator `openai/gpt-oss-20b` at temperature 0.1, k=5, max 3 per PDF; judge `qwen/qwen3.8-27b`, prompt version 2). Q10 was regenerated with `max_tokens: 4096` after its first answer came back empty (see the run note in `eval/answers.json`).

| Measure | Score | Before neighbour expansion |
|---|---|---|
| Required facts stated | 45/61 (mean coverage 0.783); 11/20 answers fully correct | 38/61 (0.681); 10/20 |
| Contradicted facts | 0 | 0 |
| Missed required facts | 7 retrieval, 9 generation | 20 retrieval, 3 generation |
| Refusals | 5/5 negatives refused; no answerable question refused | 5/5; Q1 wrongly refused |
| Faithfulness (supported / cited claims) | 0.883 (83/94; 9 partial, 2 unsupported) | 0.833 (55/66) |
| Uncited claims | 9; every answer cites | 11; 1 answer with no citations |

The 7 retrieval misses are Q20 (all 4: a two-topic question whose scaffold guard-rail paragraphs never rank), Q19's two Approved Document B facts, and Q7's cable locators. Most remaining misses are now the generator leaving out facts that are in its passages (Q1 gives only the 950 mm rail height although the 470 mm gap and toe boards are in passage 2).

Judge validation (`eval/hand_labels.csv`, `scripts/analyse_labels.py`): 103 verdicts from this run, sampled by stratum (every partial, unsupported and uncited sentence) and labelled blind. The labels were written by Claude acting as a domain expert using only the three source documents, not by a person. Agreement with the judge, as Cohen's kappa:

| Check | Agreement | Kappa | Previous run (105 rows) |
|---|---|---|---|
| Refusal | 25/25 | 1.0 | 1.0 |
| Fact in answer | 38/40 | 0.90 | 0.90 |
| Fact in passages | 38/40 | 0.86 | 0.95 |
| Sentence grade | 29/38 (87.7% weighted) | 0.67 | 0.79 |

Facts, refusals and the retrieval/generation split can be trusted. Re-estimated from the labels, facts stated is about 51 of 91 (judge 57) and faithfulness about 0.86 (judge 0.883), so the judge is slightly generous on both. Sentence grades are the weakest check: the judge's "partial" was right only 4 of 9 times, and 5 of the 9 sentence disagreements are on Q10, whose generator passage is the garbled HSG141 paragraph 82-87 chunk. The judge also missed the most serious error in the run: Q10's answer says generators in confined spaces need ventilation and air testing, where HSG141 para 82 says not to use them in enclosed spaces at all (judge: stated; hand: contradicted). The labels for the previous run are in git history (`261db19`).

Caveats: the scores come from one generation run, and the judge's verdicts vary a little between runs even at temperature 0. The garbled HSG141 paragraph 82-87 chunk (two columns merged) confuses both the generator and the judge on Q10.
