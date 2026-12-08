# Changelog

## v0.3 (2026-12-08): search core (CLI)

Modules: M3.1 config loader, M3.2 text extract, M3.3 OCR fallback, M3.4 courses and alias match, M3.5 doc classifier, M3.6 chunker, M3.7 embed and Chroma store, M3.8 BM25 from Chroma, M3.9 hybrid retrieval with rerank, M3.10 CLI ingest and search, M3.11 eval.
Also in this snapshot: M5.1 Ollama client (v0.5, done early).

Eval (`eval/questions_regulations_v5.json`, embedding BAAI/bge-small-en-v1.5, reranker BAAI/bge-reranker-base):
- Recall@5: 1.000
- MRR: 0.950
- Pass: 20 of 20 found in the top 5 (18 at rank 1, 2 at rank 2)

Index: 2 docs, 115 chunks. Re-ingest keeps 115 chunks (no duplicates).

Known limits:
- Eval questions cover one document (Academic_Regulations_5.0_1). No syllabus, calendar, circular or PYQ questions yet.
- `eval/questions.json` targets fake docs that are not in documents/ yet. It is not used.
- 1.pdf is classified as pyq with no course code.
- English only, one user, one laptop, one course per doc, no attendance.
