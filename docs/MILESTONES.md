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
- Docs: real college docs are allowed.
- Student data: seed data in data/student_seed.sql for now. Real data replaces it later. Ask the user before building new fake data.

## Shared chunk fields

chunk_id, doc_id, doc_type, course_code, module_no, heading_path, page_start, page_end, extract_conf, min_digit_conf, source (text or ocr), is_latest, applies_to_batch ("all"), ingested_at (v0.7).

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
| M7.1 | SQLite schema: departments, classes, students, users, courses, enrollments, exams (status), marks (attempt, NULL = not held), grades, documents, rules | src/data/schema.sql, src/data/db.py | M3.1 | Schema creates cleanly. NULL and 0 marks stay different. | done |
| M7.2 | Rule extractor: fixed keys, doc and page, course_type, batch, no auto-approve below digit_conf_min | src/rules/extract_rules.py | M7.1, M5.1, M3.9 | Test regulations give the expected keys with pages. Unknown keys are dropped. | dropped (M7.12) |
| M7.3 | Rule approve CLI, superseded_by | src/rules/approve.py | M7.2 | Only approved, not superseded rules are returned to callers. | dropped (M7.12) |
| M7.4 | Fake data seeder that fits approved weightage | src/data/seed_fake.py | M7.3 | 200 students with marks and grades. Marks never exceed exam max. | done |
| M7.5 | Data tools: get_marks, get_grades, scoped by token, enrollment check | src/data/tools.py | M7.1 | A student gets only own rows. Not enrolled gives the fixed reply. | done |
| M7.6 | Calc: pass check, FAT mark needed, relative grading check, attendance caveat | src/data/calc.py | M7.3, M7.5 | Hand-checked cases match. Relative course returns "can't predict". | dropped (M7.12) |
| M7.7 | Router multi-tool, merged answer citing the rule row's page | src/llm/router.py, src/llm/answer.py | M5.3, M7.6 | "Will I pass X?" calls both paths and cites the rule page. | done |
| M7.8 | Auth: users, passlib, JWT, roles student and admin | src/api/auth.py | M7.1 | Wrong password fails. Expired token fails. | done |
| M7.9 | FastAPI routes: /login, /ask, /search, with scope tests | src/api/main.py, src/api/routes.py | M7.7, M7.8 | Student A cannot read student B's marks through any route. | done |
| M7.10 | Delete cascade: chunks, BM25 entries, rules of a doc | src/index/store.py, src/rules/ | M7.3, M3.8 | After delete, no chunk or rule with that doc_id remains. | done |
| M7.11 | Seeder without rules, `user add` CLI. Seed exams and max marks come from the `seed:` config block; completed-semester grades are fake and assigned by rank of score. Answers never read `seed:`. Seed data is kept as data/student_seed.sql (INSERT lines, edge cases added by hand) and loaded with `seed --sql`. The Faker generator, `seed --write-sql`, the `seed:` config block and Faker were removed once the file was made | src/data/seed_sql.py, data/student_seed.sql, src/cli.py, src/config.py, config.yaml | M7.4, M7.8 | `seed --sql` loads data/student_seed.sql: every line becomes one row, marks never above exam max, NULL and 0 kept apart, edge cases present, non-INSERT lines refused. `user add` makes a student and an admin who can log in. | done |
| M7.12 | Drop the rules engine: rules table, extract_rules, approve, rules CLI, calc.py, rules part of the delete cascade. Move delete_doc to src/index/. Until M7.15, pass and grade-prediction questions return RULE_MISSING | src/rules/, src/data/calc.py, src/data/schema.sql, src/cli.py, src/index/delete_doc.py, src/llm/answer.py, tests/ | M7.11 | No import of src.rules or src.data.calc remains. Delete still removes chunks, BM25 entries and the documents row. Marks and grades questions still work. | done |
| M7.13 | Document registry and timestamp: ingest writes a documents row and an `ingested_at` (UTC ISO) on every chunk. Re-ingest of a changed file updates it | src/cli.py, src/ingest/, src/index/store.py, src/data/db.py | M7.12 | Every chunk and documents row has ingested_at. Re-ingest of the same file keeps it; a changed file gets a newer one. | done |
| M7.14 | Marks to prompt text: Python turns mark rows into labelled lines. NULL gives "not held yet", 0 gives "0 / max (scored zero)", cancelled gives "cancelled" | src/llm/data_text.py | M7.5 | NULL and 0 give different lines. The word "None" never reaches a prompt. | done |
| M7.15 | Pass and grade answers by the LLM: search rules, circular and the course's syllabus chunks; prompt holds marks text and chunks newest first with ingested_at; LLM shows each math step; no rule chunk gives RULE_MISSING; relative gives RELATIVE_GRADE; unknown grading type gives both cases | src/llm/answer.py, src/llm/prompts.py, src/llm/router.py | M7.13, M7.14 | Mocked Ollama: "Will I pass X?" cites a rule chunk and returns steps. No rule chunk gives RULE_MISSING. Relative course gives RELATIVE_GRADE. Two contradicting chunks reach the prompt newest first with dates. | done |
| M7.16 | Access by role: a student reads only own rows (student_id from JWT, typed ids ignored, asking for another student gives NOT_YOUR_DATA). An admin names a student_id; code checks it exists. /search open to both roles | src/data/tools.py, src/llm/router.py, src/api/routes.py | M7.15 | Student A cannot read student B's marks through any route. Admin reads any student. Unknown id gives STUDENT_NOT_FOUND. A student gets results from /search. | done |
| M7.17 | Admin class data tool: marks of every enrolled student for one course and exam, optional class. The LLM computes the average | src/data/tools.py, src/llm/router.py | M7.16 | Admin "class average of CAT1 in BCSE302L" gets every enrolled row, NULL rows labelled. A student gets NOT_YOUR_DATA. | done |
| M7.18 | Eval v0.7: pass, grade and class-average questions on seed data. The script saves each question, the local LLM's answer and steps, the marks lines and the cited chunks to eval/results/. Then, in the same Claude Code session, Claude reads that file, reads the seed data from SQLite, redoes each calculation and writes a verdict per question. Rule-chunk Recall@5 for pass questions. Contradiction case. Access refusals | eval/ | M7.17 | Script prints rule-chunk Recall@5 and refusal accuracy, and saves the math file. Claude's check records math accuracy (right / total) with each wrong step named. No API key, no new dependency. | done |
| M7.19 | CLI `ask --user <user_id>`: password from a prompt, login as in /login, answers use that caller and the database | src/cli.py, src/cli_args.py, src/cli_eval.py | M7.16 | Right password passes the caller and database to the answer. Wrong password asks nothing. No `--user` keeps doc-only ask. | done |
| M7.20 | Pass answer math guard. (1) Fixed fields: the pass output adds `total_so_far`, `pass_mark` and `outcome` (can_pass, cannot_pass, passed or failed). For an exam not held yet it also adds `needed_exam`, `needed_score` and `needed_max`. (2) Answer sentence: Python builds it from those fields with fixed templates in prompts.py, for example "Yes, you can still pass if you score at least 80.75 / 100 in the FAT." Python only formats the values and does no math. RELATIVE_GRADE, RULE_MISSING and the both-cases reply stay as they are now. (3) Step check: a safe parser (numbers, + - * /, parentheses and comparison operators only, no `eval`) works out each step's expression. If a result differs by more than `chat.step_tolerance`, or a comparison marked true is false, the reply is rejected with the step named. It gets one retry, as the citation check does. Each fixed field must equal one step's result. Outcome can_pass with `needed_score` above `needed_max` is rejected. (4) Prompt: CALC_SYSTEM gives the formula: needed = (pass mark − total so far) / exam weightage × exam max marks. Then take the higher of that and the exam's minimum from the chunks (for example FAT 40%). | src/llm/pass_answer.py, src/llm/prompts.py, src/llm/step_check.py, src/config.py, config.yaml | M7.15 | Mocked Ollama, using Noah's BCSE202L case (CAT1 27.5/50, CAT2 31.5/50, DA 0/30, FAT not held; chunk weights 15, 15, 30 and 40; pass mark 50): the reply gives "at least 80.75 / 100 in the FAT". A step "27.5 / 50 * 15 = 9" is rejected and retried once. A step "17.7 >= 50" given as true is rejected. A fixed field with no matching step is rejected. Outcome can_pass with `needed_score` above `needed_max` is rejected. | done |

Done when: all modules done or dropped.
Demo: in Swagger UI, a student asks "Will I pass BCSE302L?" and the answer cites the regulations page. The same student asks for a friend's marks and is refused. An admin asks for a class average.
Known limits: "newer" means ingested later, not issued later. Rule retrieval accuracy is measured in M7.18 and tuned after.

---

## v0.9: user interface and admin

| ID | Module | Files | Needs | Check | Status |
|---|---|---|---|---|---|
| M9.1 | React setup and login page | frontend/ | M7.9 | Login stores the token. Logout clears it. | done |
| M9.2 | Chat page with streaming answers (streaming endpoint in API) | frontend/, src/api/routes.py | M9.1 | Answer text appears while it is generated. | done |
| M9.3 | Citation PDF viewer at page (react-pdf), scan warning badge | frontend/, src/api/routes.py | M9.2 | Clicking a citation opens the PDF at the right page. | done |
| M9.4 | Admin: upload doc, confirm doc_type | frontend/, src/api/routes.py | M9.1, M3.5 | Uploaded doc becomes searchable after confirm. | done |
| M9.5 | Admin: replace and delete doc | frontend/, src/api/routes.py | M9.4, M7.13 | A newer circular changes the matching answer. A student gets 403 on every admin route. | done |
| M9.6 | UI warnings: multi-course doc, embedding model mismatch | frontend/ | M9.4 | Both warnings show on their test cases. | done |
| M9.7 | Rules table filled at ingest. Reverses hard rule 2 (rewrite it in CLAUDE.md and update docs/design/data-and-rules.md, ingest.md, llm.md first). New `rules` table: course_code, rule_type (pass_mark, weightage, grade_cutoff, exam_minimum, attendance), exam_name, value, unit, source_doc_id, source_chunk_id, page, ingested_at. Rows change only when ingest adds, changes or deletes a doc. After chunking, the local model reads that doc's chunks and extracts rule rows (rule types and prompt in config.yaml). Code drops a row when its source_chunk_id is not in Chroma or its value text is not in that chunk. Rows go live at once. Changed doc: delete its rows, extract again. Unchanged doc: skip. Deleting a doc deletes its rows. A newer doc for the same course and rule wins by ingested_at. CLI `rules-list [--course]` prints rows. No rule values in code or config | src/rules/extract.py, src/rules/store.py, src/data/schema.sql, src/data/db.py, src/ingest/, src/cli.py, src/config.py, config.yaml, CLAUDE.md, docs/ | M7.13, M7.15 | Mocked Ollama on a fixture doc: expected rows with chunk_id and page. A value not in its chunk is dropped. Re-ingest of an unchanged file keeps the rows and does not call the model. A changed file replaces its rows. Delete removes them. Two docs for one course keep the newer row as active. | done |
| M9.8 | Answers use the rules table. The pass and grade prompt gets the course's rule rows (labelled authoritative, with page) next to the chunks. A row outranks a chunk that differs, and the answer names the source used. Cited chunk_ids of rows pass the existing citation check. No row for a rule falls back to chunks. Neither gives RULE_MISSING. Fixed tool `get_rules(course_code)` in tools.py, no SQL from the LLM | src/data/tools.py, src/llm/pass_answer.py, src/llm/prompts.py, src/llm/router.py | M9.7 | Mocked Ollama: a row and a chunk that differ give the row's value and name the source. A rule only in chunks still answers. A rule in neither gives RULE_MISSING. Row citations pass the citation check. | done |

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
