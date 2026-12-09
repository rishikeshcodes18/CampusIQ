# College Domain Document Intelligent Platform (IDP)

Local-first RAG assistant for college docs plus student marks and grades. Runs on one Windows laptop. Free, open-source tools only. Math check in eval: Claude Code reads the saved LLM answers and the seed data in the session and redoes the math. No API key. The app never calls Claude.

## Current milestone
v1.0. Module list and checks: docs/MILESTONES.md.

## Workflow
- One module per request. Sonnet (effort medium) builds with `/build-module <ID>`.
- Opus (effort medium) reviews with `/review-module <ID>`. Sonnet fixes the findings.
- Run `/clear` after each module. Close a milestone with `/milestone`.

## Read before working
Read only the doc for the area you are changing.
- Ingest, OCR, courses, classifier, chunking: docs/design/ingest.md
- Search, fusion, rerank, filters: docs/design/retrieval.md
- Ollama, router, answers, fixed replies: docs/design/llm.md
- SQL schema, data tools, access, seed, auth: docs/design/data-and-rules.md
- API and React UI: docs/design/api-ui.md

## Hard rules
1. No model names, thresholds or paths in code. Read them from config.yaml.
2. Pass marks, weightage and grade cutoffs are extracted from doc chunks at ingest by the local model into the `rules` table (v0.9). Every row carries its source chunk_id and page, and code drops a row whose value is not in that chunk. Never hard-code them. Never put them in config.
3. The LLM does the math on the marks and the retrieved rules, and shows each step. It never guesses a missing rule. Python formats the data for it (NULL vs 0) and computes only trivial rule-free arithmetic on database rows (highest, lowest, sums, differences, above-N checks).
4. The LLM never writes SQL. It calls fixed tools in src/data/tools.py. A student's student_id comes from the JWT. A student may name themselves (own name or own student_id). Code resolves any named person to one student_id from the students table and compares it with the JWT; it refuses when the two differ or the name does not resolve to exactly one student. The router flags other_student and class_marks are hints; code decides. Only an admin may name another student; code checks it exists.
5. Filter by scope before search.
6. Answers use only retrieved chunks. Code checks every cited chunk_id. No concept explanations: a question that asks what a subject topic means gets its location only. Course catalog facts (course name, code, credits, LTPC, prerequisites, module list and titles) are not concepts; answer them from the syllabus chunks.
7. Relative grading: never predict a grade. Grading type not found: give both cases.
8. Marks NULL = exam not held. 0 = scored zero.
9. Chroma is the source of truth. Rebuild BM25 from it at startup.
10. Store the embedding model name in the index. Mismatch: warn and ask to reindex.
11. v1: one course per doc. Warn on more than one course-code heading.
12. Two chunks contradict: the newer `ingested_at` wins.
13. Real docs are allowed. Student data is seed data for now. Ask the user before building new fake data.

## Code style
- Python 3.11. Type hints on every function.
- No comments. No docstrings. Names must explain the code.
- Pydantic v2 models at every boundary: config, chunk records, LLM output, API input and output.
- Plain functions by default. Classes only for stateful clients: Chroma store, Ollama client, DB.
- Functions under about 50 lines. Files under about 300 lines.
- `logging.getLogger(__name__)`. No `print` outside src/cli.py.
- `pathlib.Path` for every path.
- Pass `Settings` in as an argument. Load config only in src/cli.py and src/api/main.py.
- Custom exceptions in src/errors.py. Catch them only in src/cli.py and the API layer.
- SQL uses `?` parameters. Never build SQL with f-strings.
- Load models once and reuse them. Embed in batches.
- No new dependency without asking. Pin versions in requirements.txt.
- Tests: `tests/test_<module>.py`, small fixtures in tests/fixtures/, no network, mock Ollama.

## Commands (PowerShell, pip)
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/test_<module>.py -x -q      after each change
ruff check <file>; ruff format <file>    changed files only
pytest -q                                full suite, only in /milestone
python -m eval.run_eval
python -m src.cli ingest documents/
python -m src.cli search "query"
uvicorn src.api.main:app --reload        v0.7+
ollama pull <models.llm in config.yaml>
cd frontend; npm install; npm test        v0.9 UI tests
cd frontend; npm run dev                 v0.9 UI, proxies /api to the API
```
Use PowerShell syntax only. Use the built-in file search tools, not shell grep.

## Directory map
```
config.yaml   ruff.toml   requirements.txt
src/          config.py, errors.py, cli.py
  ingest/     extract, ocr, courses, classify, chunk
  index/      embed, store, bm25
  retrieve/   search, fuse, rerank
  llm/        client, router, answer, rewrite, prompts     v0.5
  data/       schema.sql, db, tools, seed_sql              v0.7
  rules/      extract, store                               v0.9
  api/        main, auth, routes                           v0.7
frontend/     React app                                    v0.9
tests/        test_<module>.py, fixtures/
eval/         questions.json, run_eval.py
docs/         MILESTONES.md, CHANGELOG.md, design/
```

## Do not read
.venv/, frontend/node_modules/, chroma_db/, data/*.db, output/, eval/results/, __pycache__/. Open a PDF in documents/ only to debug extraction.

## Skills
- karpathy-guidelines: every code change.
- build-module, review-module, milestone: see Workflow.
- unslop: run /unslop on README, report and docs.
