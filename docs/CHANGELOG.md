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

## v0.5 (2026-12-08): doc answers with a local LLM (CLI)

Modules: M5.2 answer generator with chunk_id check and scan warning, M5.3 router with one retry, M5.4 fixed replies and concept location, M5.5 follow-up rewrite, M5.6 classifier LLM fallback, M5.7 CLI `ask` and `eval-llm`. M5.1 Ollama client shipped in v0.3.
Also: router returns a `topic`, used to search syllabus and pyq routes. Search scope takes a list of doc types (rules and calendar include circulars).

Retrieval eval (`eval/questions_regulations_v5.json`):
- Recall@5: 1.000
- MRR: 0.950
- Pass: 20 of 20 found in the top 5 (18 at rank 1, 2 at rank 2)

LLM eval (qwen2.5:7b-instruct, `python -m eval.run_llm_eval`):
- Router accuracy: 0.900 (9 of 10)
- Guard accuracy: 0.850 (17 of 20): out of scope 10 of 10, "what is X" 7 of 10
- Rule questions answered: 3 of 5

Index: 6 docs, 143 chunks. Added 4 fake syllabi (syllabus_<code>_fake.pdf) for OS, DBMS, DSA and CN.

Known limits:
- "What is X" for semaphore, paging and transaction gives no info. The right module ranks first, but single-word topics rerank at 0.08 to 0.23, under rerank_threshold 0.3. Tune in M10.2.
- Router misses the course in "...in operating systems" and "...in database systems", and routes "When is the CAT exam for operating system?" without the course code.
- Rule questions on attendance exceptions and the grading system give no info.
- Marks and grades intents get NO_INFO until the data tools in v0.7.
- English only, one user, one laptop, one course per doc, no attendance.
