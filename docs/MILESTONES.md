# Milestones

Each milestone is a working slice of the product. Each milestone is split into modules.

How to build:
- Build one module per request with Sonnet: `/build-module M3.4`. Status becomes `built`.
- Review it with Opus: `/review-module M3.4`. Sonnet fixes the must-fix findings.
- Build modules in ID order unless "Needs" allows otherwise.
- A module is `done` only when review passes and its check passes.
- When every module of a milestone is `done`, close it with the `milestone` skill. That tags it in git (v0.3, v0.5, v0.7, v0.9, v1.0).
- Show only the tagged snapshot at each review.

## v1 scope

- Docs: regulations, syllabus (one course per PDF), academic calendar, circulars, PYQs.
- Student data: marks and grades only. Attendance comes later.
- Roles: student and admin. Staff, HOD and CTS come later.
- All student data is fake (Faker).

## Shared chunk fields

chunk_id, doc_id, doc_type, course_code, module_no, heading_path, page_start, page_end, extract_conf, min_digit_conf, source (text or ocr), is_latest, applies_to_batch ("all").

---

## v0.3: search core (CLI)

| ID | Module | Files | Needs | Check | Status |
|---|---|---|---|---|---|
| M3.1 | Project setup, config loader with Pydantic validation | requirements.txt, src/config.py | none | config.yaml loads. A wrong type gives a clear error. | done |
| M3.2 | Text extract: pymupdf4llm markdown per page, page check (min_text_chars, max_image_ratio, junk_char_ratio), extract_conf 1.0 | src/ingest/extract.py | M3.1 | Text PDF gives page records with conf 1.0. Scanned or junk page is flagged for OCR. | done |
| M3.3 | OCR fallback: PaddleOCR at ocr_dpi, char-weighted conf, min_digit_conf | src/ingest/ocr.py | M3.2 | Scanned page gives text, conf below 1.0, min_digit_conf stored. | done |
| M3.4 | Courses table and alias match: exact code, exact alias, rapidfuzz | src/ingest/courses.py | M3.1 | "OS", "operating system" and "BCSE303L" give the same code. Unknown name gives None. | done |
| M3.5 | Doc classifier v1: keywords, manual override, multi-course warning | src/ingest/classify.py | M3.2, M3.4 | 5 test docs get the right doc_type and course_code. A 2-course doc warns. | done |
| M3.6 | Chunker: heading, table (header repeated), recursive split, merge small, heading path, stable ids | src/ingest/chunk.py, sections.py, split.py | M3.2 | No chunk over max_tokens. Table header in every table chunk. Page range correct. Same input gives same ids. | done |
| M3.7 | Embed and Chroma store: upsert, store model name, warn on mismatch | src/index/embed.py, src/index/store.py | M3.6 | Re-ingest keeps the same count. Changed model name warns. | done |
| M3.8 | BM25 index rebuilt from Chroma at startup | src/index/bm25.py | M3.7 | BM25 doc count equals Chroma count. | done |
| M3.9 | Retrieval: filter, BM25 + vector, RRF, rerank, threshold | src/retrieve/search.py, fuse.py, rerank.py | M3.8 | A course code query finds its chunk. A paraphrase finds its chunk. An unrelated query gives "no info". | done |
| M3.10 | CLI: ingest and search | src/cli.py | M3.9 | `ingest documents/` then `search "..."` prints chunks with doc, page, scores, extract_conf. | done |
| M3.11 | Eval: 20 questions with expected doc and page, Recall@5, MRR | eval/questions_regulations_v5.json, eval/run_eval.py, src/cli.py | M3.10 | Prints Recall@5 and MRR. Saves results to eval/results/. | done |

Done when: all modules done, re-ingest creates no duplicates, eval numbers recorded.
Demo: query, top chunks with doc and page, eval numbers.

---

## v0.5: doc answers with a local LLM (CLI)

| ID | Module | Files | Needs | Check | Status |
|---|---|---|---|---|---|
| M5.1 | Ollama client: model from config, startup check, fallback model | src/llm/client.py | M3.1 | Missing model prints `ollama pull <name>`. Fallback model used when set. | done |
| M5.2 | Answer generator: chunks only, cite chunk_id, code checks ids, today's date, scan warning | src/llm/answer.py, src/llm/prompts.py | M5.1, M3.9 | A cited id that was not supplied is rejected. Low extract_conf adds the warning. | done |
| M5.3 | Router: intents rules, syllabus, calendar, pyq, out_of_scope. Pydantic output, one retry | src/llm/router.py | M5.1 | 10 labelled questions route correctly. Broken JSON retries once, then "can't answer". | done |
| M5.4 | Fixed replies: out of scope, no info, concept question gives syllabus location only | src/llm/answer.py | M5.2, M5.3 | "What is deadlock" returns module location, no explanation. "Who won IPL" returns out-of-scope text. | done |
| M5.5 | Follow-up rewrite from last history_turns turns | src/llm/rewrite.py | M5.1 | "and for DBMS?" after an OS question becomes a full DBMS question. | done |
| M5.6 | Classifier LLM fallback below classifier_min | src/ingest/classify.py | M5.1, M3.5 | A doc with no keywords gets an LLM label. Low confidence is flagged for admin. | done |
| M5.7 | CLI ask, eval extended with 10 out-of-scope and 10 "what is X" questions | src/cli.py, eval/ | M5.2 to M5.5 | `ask` answers with valid citations. Eval reports router and guard accuracy. Guard accuracy counts "what is X" answers that give location only, with no explanation, on the real model. | done |

Done when: all modules done.
Demo: rule question, syllabus question, follow-up, out-of-scope question.

---

## v0.7: student data, rules engine and API

| ID | Module | Files | Needs | Check | Status |
|---|---|---|---|---|---|
| M7.1 | SQLite schema: departments, classes, students, users, courses, enrollments, exams (status), marks (attempt, NULL = not held), grades, documents, rules | src/data/schema.sql, src/data/db.py | M3.1 | Schema creates cleanly. NULL and 0 marks stay different. | todo |
| M7.2 | Rule extractor: fixed keys, doc and page, course_type, batch, no auto-approve below digit_conf_min | src/rules/extract_rules.py | M7.1, M5.1, M3.9 | Test regulations give the expected keys with pages. Unknown keys are dropped. | todo |
| M7.3 | Rule approve CLI, superseded_by | src/rules/approve.py | M7.2 | Only approved, not superseded rules are returned to callers. | todo |
| M7.4 | Fake data seeder that fits approved weightage | src/data/seed_fake.py | M7.3 | 200 students with marks and grades. Marks never exceed exam max. | todo |
| M7.5 | Data tools: get_marks, get_grades, scoped by token, enrollment check | src/data/tools.py | M7.1 | A student gets only own rows. Not enrolled gives the fixed reply. | todo |
| M7.6 | Calc: pass check, FAT mark needed, relative grading check, attendance caveat | src/data/calc.py | M7.3, M7.5 | Hand-checked cases match. Relative course returns "can't predict". | todo |
| M7.7 | Router multi-tool, merged answer citing the rule row's page | src/llm/router.py, src/llm/answer.py | M5.3, M7.6 | "Will I pass X?" calls both paths and cites the rule page. | todo |
| M7.8 | Auth: users, passlib, JWT, roles student and admin | src/api/auth.py | M7.1 | Wrong password fails. Expired token fails. | todo |
| M7.9 | FastAPI routes: /login, /ask, /search, with scope tests | src/api/main.py, src/api/routes.py | M7.7, M7.8 | Student A cannot read student B's marks through any route. | todo |
| M7.10 | Delete cascade: chunks, BM25 entries, rules of a doc | src/index/store.py, src/rules/ | M7.3, M3.8 | After delete, no chunk or rule with that doc_id remains. | todo |

Done when: all modules done.
Demo: "Will I pass?" in Swagger UI, then a blocked attempt to read a friend's marks.

---

## v0.9: user interface and admin

| ID | Module | Files | Needs | Check | Status |
|---|---|---|---|---|---|
| M9.1 | React setup and login page | frontend/ | M7.9 | Login stores the token. Logout clears it. | todo |
| M9.2 | Chat page with streaming answers (streaming endpoint in API) | frontend/, src/api/routes.py | M9.1 | Answer text appears while it is generated. | todo |
| M9.3 | Citation PDF viewer at page (react-pdf), scan warning badge | frontend/ | M9.2 | Clicking a citation opens the PDF at the right page. | todo |
| M9.4 | Admin: upload doc, confirm doc_type | frontend/, src/api/routes.py | M9.1, M3.5 | Uploaded doc becomes searchable after confirm. | todo |
| M9.5 | Admin: approve rules, mark superseded, delete doc | frontend/, src/api/routes.py | M9.4, M7.10 | New circular changes the matching answer. | todo |
| M9.6 | UI warnings: multi-course doc, embedding model mismatch | frontend/ | M9.4 | Both warnings show on their test cases. | todo |

Done when: all modules done, full demo flow works in the browser for student and admin.
Demo: student asks, clicks a citation, asks "will I pass". Admin uploads a new circular and the answer changes.

---

## v1.0: hardening and report

| ID | Module | Files | Needs | Check | Status |
|---|---|---|---|---|---|
| M10.1 | Ask the user for fake docs. Full eval: retrieval, answers, router, guard, OCR pages | eval/ | v0.9 | Eval report covers every category. | todo |
| M10.2 | Tune config.yaml from eval results | config.yaml | M10.1 | Each changed value has a before and after number in CHANGELOG. | todo |
| M10.3 | Latency per stage, clear error states, logs | src/ | M10.1 | Latency table recorded. Ollama down shows a clear message. | todo |
| M10.4 | README, report, demo script, then /unslop on all three | README.md, docs/ | M10.2, M10.3 | 8-minute demo runs start to end. Known limits written. | todo |
| M10.5 | Optional: trained doc classifier (TF-IDF + logistic regression) | src/ingest/classify.py | M10.1 | Accuracy and F1 reported. | todo |

Done when: M10.1 to M10.4 done.
Known limits for the report: English only, one user at a time, one laptop, one course per doc, no attendance.
