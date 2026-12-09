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

## v0.7 tuning (2026-12-08, before the v0.7 tag): rule search and router

Measured with `eval-data` (M7.18, 18 questions on seed data) and `eval-llm`. qwen2.5:7b-instruct.

| Change | Before | After |
|---|---|---|
| Rule docs also searched with `retrieve.rule_queries` (3 fixed queries), syllabus with `retrieve.rule_syllabus_query`, `retrieve.rule_keep_per_query: 3`. `rerank_threshold` stays 0.3: for "Will I pass X?" every rule chunk scored 0.00 to 0.01, so a lower threshold would only let in wrong chunks | Rule-chunk Recall@5 0.167 | 1.000 |
| Router prompt: course from anywhere in the question, exam names (CAT2, DA, FAT, QUIZ, LAB, never a course), "failed" counts need rules, class average needs no rules, "what grade did I get" is grades only. Code: "null"/"none" strings become null; a named student_id drops class_marks | Access refusal accuracy 0.750, fixed-reply accuracy 0.667 | 1.000, 1.000 |
| Same router change, labelled router set | Router accuracy 0.900 | 1.000 (prompt was tuned on these questions; expect less on new ones) |
| `ollama.options.num_ctx: 8192` (Ollama ran at 4096), `temperature: 0.0` | c01 (200 class rows) gave no steps | c01 times out at `ollama.timeout_s` 120 s |
| Guard accuracy | 0.850 | 0.850 (unchanged) |

Math accuracy (Claude's check): 0 / 2 before, 0 / 3 after. The local LLM miscounts rows, mis-adds 34 numbers, drops a scored zero, and uses pass marks the cited chunks do not give. Verdicts: eval/results/data_eval_20261208T195049_verdict.md and data_eval_20261208T205855_verdict.md.

Open:
- Math is the weak step, not retrieval or routing.
- x01 ("minimum FAT mark needed to pass a theory course") is still routed with marks in isolated router runs.
- c01: 200 class rows time out at 120 s.
- No circular ingested, so the contradiction case has no real conflicting chunks.

## v0.7 (2026-12-08): student data, pass and grade answers, API

Modules: M7.1 SQLite schema, M7.4 and M7.11 seed data (data/student_seed.sql, `seed --sql`, `user add`), M7.5 data tools, M7.7 router multi-tool, M7.8 auth (bcrypt, JWT), M7.9 FastAPI /login, /ask, /search, M7.10 delete cascade, M7.12 rules engine dropped (rules come from chunks at question time), M7.13 document registry and `ingested_at`, M7.14 marks to prompt text, M7.15 pass and grade answers by the LLM, M7.16 access by role, M7.17 admin class data, M7.18 data eval with Claude's math check, M7.19 CLI `ask --user`, M7.20 pass answer math guard (safe step parser, fixed pass fields, Python-written pass sentence).
Dropped: M7.2 rule extractor, M7.3 rule approve, M7.6 calc (replaced by M7.12 and M7.15).

Retrieval eval (`eval/questions_regulations_v5.json`, saved as eval/results/v0.7.json):
- Recall@5: 1.000
- MRR: 0.950
- Pass: 20 of 20 found in the top 5 (18 at rank 1, 2 at rank 2)

Data eval (from the v0.7 tuning run above, before M7.20): rule-chunk Recall@5 1.000, access refusal accuracy 1.000, fixed-reply accuracy 1.000, math accuracy 0 / 3. Math accuracy with the M7.20 guard is not measured yet.

Tests: 478 passed.

Known limits:
- Math with the guard is unmeasured. The guard turns a wrong step into a retry, then CANT_ANSWER; it cannot catch a wrong rule value read from a chunk.
- A pass answer works out the needed score for one exam not held yet.
- c01 (class average over 200 rows) times out at `ollama.timeout_s` 120 s.
- No circular ingested, so the contradiction case has no real conflicting chunks.
- "Newer" means ingested later, not issued later.
- Student data is fake seed data. No attendance.
- English only, one user, one laptop, one course per doc.

## v0.9 (2026-12-09): user interface, admin and rules table

Modules: M9.1 React setup and login, M9.2 streaming chat, M9.3 citation PDF viewer and scan badge, M9.4 admin upload and confirm doc_type, M9.5 admin replace and delete doc, M9.6 UI warnings (multi-course doc, embedding model mismatch), M9.7 rules table filled at ingest (hard rule 2 reversed), M9.8 answers use the rules table (`get_rules`, authoritative rows in the pass and grade prompt).

Retrieval eval (saved as eval/results/v0.9.json):
- Recall@5: 1.000
- MRR: 0.950
- Pass: 20 of 20 found in the top 5

Tests: 585 passed.

Not re-run for v0.9: the LLM router and guard eval and the data eval (they need the local model). Math accuracy with rule rows is unmeasured.

Known limits:
- A row's source chunk that was cited but not retrieved gives no entry in `sources`, so the citation viewer cannot open it.
- The model naming the row's source in its answer text depends on the prompt; only mocked tests cover it.
- The full browser demo flow (student and admin) was not checked in this milestone run.
- "Newer" means ingested later, not issued later.
- Student data is fake seed data. No attendance.
- English only, one user, one laptop, one course per doc.
