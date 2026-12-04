# CLAUDE.md

RAG assistant for UK construction safety and building regulations over three PDFs: hybrid BM25 + dense retrieval, grounded Groq answers with `[n]` citations. Streamlit front end, deployed on Streamlit Cloud.

## Commands

Windows / PowerShell, venv at `.venv`. Groq key goes in `.env` (`GROQ_API_KEY`).

```powershell
python -m pip install -r requirements.txt
python -m pytest tests                                           # all tests
python -m pytest tests/test_retriever.py -k max_per_source       # single file / test
streamlit run app.py                                             # demo app
python scripts/cli.py "question"                                 # --debug shows retrieved chunks; --file scripts/batch_questions.txt for batch
python scripts/run_eval.py --k 5 --output eval/results.json      # never write to a committed eval/results-*.json
```

Index rebuild (needs the original PDFs in `data/raw/`, which is gitignored):

```powershell
python scripts/run_ingestion.py   # PDF -> data/cleaned/*.json
python scripts/run_chunking.py    # -> data/chunks.jsonl
python scripts/run_embedding.py   # -> data/chroma_db (full rebuild)
```

## Rules

- Re-run embedding after any chunking change.
- Re-run the eval after chunking or retrieval changes; recall@5 must not drop below 0.900 (baseline: `eval/results-k5-max-per-source.json`).
- Keep `data/chunks.jsonl` and `data/chroma_db/` committed; Streamlit Cloud serves from them and has no PDFs.
- Keep `Chunk.embedding_text` and `Chunk.text` separate.
- `RetrievalPipeline.answer()` is the single entry point for `app.py` and `scripts/cli.py`.

## Gotchas

- No package install; `src/` is added to `sys.path` by the scripts, `app.py` and `tests/conftest.py`.
- Approved Document clause numbering restarts per Part; cite by clause or section, not page.
- Per-source hybrid retrieval was tried and dropped (worse recall@5).
- `.env` overrides `.streamlit/secrets.toml`.
- `show_all_sources` is true in `config.yaml`, but the app passes False.
- `spot_check_*.py` and `validate_chunks.py` are manual inspection scripts, not tests.

Design detail (modules, chunking, retrieval formula, eval baselines): [docs/architecture.md](docs/architecture.md).
