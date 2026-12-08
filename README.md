# College Domain Document Intelligent Platform (IDP), v0.7

A local assistant for college documents and student marks. It answers questions from regulations, syllabi, the academic calendar, circulars and past papers. It also answers a student's own marks and pass questions. Everything runs on one Windows laptop with free, open-source tools. No cloud API is called.

This README covers milestone v0.7: student data, pass and grade answers, and the API. The React UI comes in v0.9.

## What v0.7 adds

- **Student data in SQLite.** Departments, classes, students, courses, enrollments, exams, marks and grades. A NULL mark means the exam was not held yet; 0 means the student scored zero. The two never mix.
- **Seed data.** `data/student_seed.sql` holds fake students (202, across 3 departments) with hand-added edge cases: a retake after an F, a cancelled exam, scores of 0, a student with no enrollments.
- **Login and roles.** Users have the role student or admin. Passwords are bcrypt hashes. The API issues a JWT.
- **Access rules.** A student sees only their own marks. The student id comes from the login, never from the question. An admin names any student id, and code checks it exists.
- **Pass and grade answers.** There is no rules table. For "Will I pass BCSE302L?" the app searches the regulations, circulars and the course's syllabus at question time. The local LLM reads those chunks and the student's marks, does the math, and shows each step.
- **Math guard.** Code works out every step the LLM writes, using a small parser (no `eval`). A wrong result or a wrong comparison rejects the reply, which gets one retry. Python writes the final pass sentence from checked fields, for example: "Yes, you can still pass if you score at least 80.75 / 100 in the FAT."
- **Class data for admins.** "Class average of CAT1 in BCSE302L" returns every enrolled student's row. The LLM computes the average.
- **Document registry.** Every ingested document gets a row and an `ingested_at` time. When two chunks disagree, the newer one wins.
- **FastAPI.** `/login`, `/ask` and `/search`, with Swagger UI.
- **CLI login.** `ask --user <user_id>` answers marks questions from the terminal.

## Requirements

- Windows, PowerShell
- Python 3.11
- [Ollama](https://ollama.com) running locally, with the model named in `config.yaml` under `models.llm` (now `qwen2.5:7b-instruct`)

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct
```

Set a JWT signing secret of at least 32 bytes. The app refuses to start without it. The secret never goes in `config.yaml`.

```powershell
$env:IDP_JWT_SECRET = "<a long random string>"
```

## Load documents and data

```powershell
python -m src.cli ingest documents/
python -m src.cli seed --sql data/student_seed.sql
python -m src.cli user add stu1 --role student --student-id <a student id from the seed file>
python -m src.cli user add admin1 --role admin
```

`user add` asks for the password twice. `seed` replaces all student data and student logins; admin logins are kept.

## Use it

### CLI

```powershell
python -m src.cli search "minimum attendance"
python -m src.cli ask "What is the minimum attendance?"
python -m src.cli ask "Will I pass BCSE302L?" --user stu1
python -m src.cli ask --user stu1
```

Without `--user`, `ask` answers from documents only. With `--user`, it asks for the password and then answers as that user. Run `ask` with no question to start a chat; an empty line ends it.

### API

```powershell
uvicorn src.api.main:app --reload
```

Open http://127.0.0.1:8000/docs for Swagger UI.

| Route | Body | Returns |
|---|---|---|
| `POST /login` | `user_id`, `password` | `access_token` |
| `POST /ask` | `question` | `answer`, `citations` (doc_id, file_name, page, chunk_id), `warnings`, `intents` |
| `POST /search` | `query`, optional `doc_type`, `course_code`, `module_no` | ranked chunks |

`/ask` and `/search` need the header `Authorization: Bearer <token>`. Both roles can use them.

## How a pass question is answered

1. The router reads the question: intents (rules plus marks), course code, and a student id if an admin named one.
2. Access check: a student asking about another student gets "You can only see your own marks and grades."
3. Data tools in `src/data/tools.py` fetch the marks. The LLM never writes SQL. A course that already has a recorded grade returns that grade, with no math.
4. Python turns the marks into labelled lines, for example `CAT1: 27.5 / 50`, `DA: 0 / 30 (scored zero)`, `FAT: not held yet`.
5. Search finds the rule chunks: pass mark, weightage, minimums, grading type.
6. The LLM scales each exam, adds the total, compares it with the pass mark, and works out what is needed in the exam not held yet.
7. Code checks every step and every cited chunk id. Python writes the pass sentence and adds "Attendance is not checked yet."

If no rule chunk is found, the reply is "I can't compute this. The rule was not found in the college documents." For a relatively graded course, the app never predicts a grade.

## Evaluation

```powershell
python -m src.cli eval          # retrieval: Recall@5 and MRR
python -m src.cli eval-llm      # router and guard accuracy
python -m src.cli eval-data     # pass, grade, class average, contradiction and refusal questions
```

`eval-data` runs 18 questions on the seed data. It prints rule-chunk Recall@5 and access-refusal accuracy, and saves each answer, its steps, the marks lines and the cited chunks to `eval/results/`. Claude Code then reads that file and the seed data in a session, redoes each calculation, and writes a verdict file. The app itself never calls Claude.

Numbers measured during v0.7 tuning (qwen2.5:7b-instruct), before the math guard was added:

| Measure | Value |
|---|---|
| Rule-chunk Recall@5 | 1.000 |
| Access refusal accuracy | 1.000 |
| Fixed-reply accuracy | 1.000 |
| Router accuracy | 1.000 (prompt tuned on these questions) |
| Guard accuracy | 0.850 |
| Math accuracy (Claude's check) | 0 / 3 |

The math guard (M7.20) was built to fix the math accuracy. Math accuracy with the guard is not measured yet: run `eval-data` and the Claude check again to get it.

## Tests

```powershell
python -m pytest tests/test_<module>.py -x -q
python -m pytest -q
ruff check <file>; ruff format <file>
```

Tests use small fixtures, no network, and a mocked Ollama.

## Configuration

All model names, paths and thresholds live in `config.yaml`. Code reads them from there. Pass marks, weightage and grade cutoffs are never stored in config, code or a table; they come from the documents at question time.

## Known limits

- The local LLM is weak at arithmetic. The guard rejects a wrong step, so a weak answer can end as "Something went wrong while answering. Please try again." instead of a wrong number.
- The guard cannot tell when the LLM reads a wrong rule value from a chunk. The eval check catches that.
- A pass answer works out the needed score for one exam not held yet. With two open exams, it names only one.
- "Newer" means ingested later, not issued later.
- A class average over 200 rows can hit the 120 s Ollama timeout.
- No circular is ingested yet, so the contradiction case has no real conflicting chunks.
- Student data is fake seed data. Attendance is not checked.
- English only, one user at a time, one laptop, one course per document.

## Project layout

```
config.yaml           settings
src/ingest/           extract, OCR, courses, classifier, chunking, document registry
src/index/            embeddings, Chroma store, BM25, delete
src/retrieve/         search, fusion, rerank
src/llm/              Ollama client, router, answers, pass math and step check, prompts
src/data/             SQLite schema, data tools, seed loader
src/api/              FastAPI app, auth, routes
src/cli.py            command line
eval/                 question files and eval scripts
docs/MILESTONES.md    modules and their status
docs/CHANGELOG.md     eval numbers per milestone
docs/design/          design notes per area
```
