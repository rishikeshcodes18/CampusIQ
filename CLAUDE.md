# College Domain Document Intelligent Platform (IDP)

Local-first RAG assistant for college docs plus student marks and grades. Runs on one Windows laptop. Free, open-source tools only.

## Current milestone
v0.3. Module list and checks: docs/MILESTONES.md.

## Workflow
- One module per request. Sonnet (effort medium) builds with `/build-module <ID>`.
- Opus (effort medium) reviews with `/review-module <ID>`. Sonnet fixes the findings.
- Run `/clear` after each module. Close a milestone with `/milestone`.

## Read before working
Read only the doc for the area you are changing.
- Ingest, OCR, courses, classifier, chunking: docs/design/ingest.md
- Search, fusion, rerank, filters: docs/design/retrieval.md
- Ollama, router, answers, fixed replies: docs/design/llm.md
- SQL schema, rules engine, calc, auth: docs/design/data-and-rules.md
- API and React UI: docs/design/api-ui.md

## Hard rules
1. No model names, thresholds or paths in code. Read them from config.yaml.
2. Pass marks, weightage and grade cutoffs come from docs into the rules table, admin-approved. Never hard-code them. Never put them in config.
3. The LLM never does math. Python computes. The LLM words the answer.
4. The LLM never writes SQL. It calls fixed tools in src/data/tools.py. student_id comes from the JWT.
5. Filter by scope before search.
6. Answers use only retrieved chunks. Code checks every cited chunk_id. No concept explanations.
7. Relative grading: never predict a grade.
8. Marks NULL = exam not held. 0 = scored zero.
9. Chroma is the source of truth. Rebuild BM25 from it at startup.
10. Store the embedding model name in the index. Mismatch: warn and ask to reindex.
11. v1: one course per doc. Warn on more than one course-code heading.
12. Fake data only.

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
  data/       schema.sql, db, tools, calc, seed_fake       v0.7
  rules/      extract_rules, approve                       v0.7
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
