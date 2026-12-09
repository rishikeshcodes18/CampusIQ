# Data and access design

## SQLite tables
- departments(dept_id, name)
- classes(class_id, dept_id, name)
- students(student_id, name, class_id, dept_id, batch)
- users(user_id, student_id nullable, role, password_hash)
- courses(code, name, aliases, credits, grading_type, course_type)
- enrollments(student_id, course_code, semester, attempt)
- exams(exam_id, course_code, semester, name, max_marks, status)
- marks(student_id, exam_id, attempt, score) where score NULL means not held
- grades(student_id, course_code, semester, attempt, grade, grade_points)
- documents: see ingest.md

Roles in v1: student, admin.

## Rules table (v0.9)
- `rules(rule_id, course_code nullable, rule_type, exam_name nullable, value, unit nullable, source_doc_id, source_chunk_id, page, ingested_at)`. `value` is the text as written in the chunk. A rule from a regulations or circular doc has no course_code; one from a course's syllabus has it.
- Rows change only when ingest adds, changes or deletes a doc. The local model extracts them after chunking (see ingest.md). They go live at once. Deleting a doc deletes its rows (foreign key cascade).
- Active row: for one course_code, rule_type and exam_name, the rows of the doc with the newest `ingested_at` win. Older rows stay in the table and are marked inactive by `rules-list`.
- CLI `rules-list [--course CODE]` prints the rows.
- Until M9.8 answers still read chunks, as below. From M9.8 the pass and grade prompt also gets the active rows.

## Rules from chunks (v0.7)
- Pass marks, weightage, grade cutoffs and grading type are read from retrieved chunks each time a question needs them.
- Search scope for a pass or grade question: rules and circular docs, plus the syllabus doc of the asked course. The syllabus course page says whether the course is theory, lab or both.
- The rule docs are searched with the question and with each of `retrieve.rule_queries`; the syllabus with the question and `retrieve.rule_syllabus_query`. Each search keeps `retrieve.rule_keep_per_query` chunks. Reason: "Will I pass X?" shares no words with the regulation text, so the reranker scores every rule chunk near 0 for it (M7.18 eval).
- Two chunks give different values for the same rule: the chunk with the newer `ingested_at` wins.
- No rule chunk found: RULE_MISSING. The LLM never guesses a rule.

## Data tools
- `get_marks(caller, course_code, student_id=None)` and `get_grades(caller, course_code, student_id=None)`.
- Student caller: student_id always comes from the token. A student may name themselves by name or student_id. `resolve_student` turns a named id or name into one student_id (a name matches the full name or its leading whole words, such as the first name, and only when exactly one student matches; a trailing 's is dropped). The student gets their own data when it equals the token's student_id, even if the router set other_student. A different student, an unresolved name, or other_student with no name gives NOT_YOUR_DATA.
- Admin caller: the student_id or name comes from the question and goes through `resolve_student`. Code checks it exists; a name shared by two students gives ASK_WHICH_STUDENT; unknown gives STUDENT_NOT_FOUND. No student_id named: ASK_WHICH_STUDENT.
- `get_class_marks(caller, course_code, exam_name, class_name=None)` in src/data/class_tools.py: admin only. Returns every enrolled student's row (latest attempt in the exam's semester; a missing marks row shows as not held yet). The exam with that name and the highest exam_id is used. Unknown exam: EXAM_NOT_FOUND. Unknown class: CLASS_NOT_FOUND. A class name shared by two departments: CLASS_AMBIGUOUS. A student caller gets NOT_YOUR_DATA, even when the same question also asks for their own marks. The LLM computes the average and shows its steps, and states the semester and the number of students used. An answer with no steps is refused unless the exam is cancelled. A class question that also needs a rule (for example "how many failed CAT1") gives RULE_MISSING, because the class path does not search rule chunks.
- Check enrollment first. Not enrolled: NOT_ENROLLED.
- Use the latest attempt unless asked.
- Documents: both roles read and search the same docs. Only an admin adds, replaces or deletes docs (API routes in v0.9).

## Marks to prompt text (Python)
- Python turns mark rows into labelled lines before they reach the LLM.
- score NULL: `<exam>: not held yet`. score 0: `<exam>: 0 / <max> (scored zero)`. status cancelled: `<exam>: cancelled`. Otherwise `<exam>: <score> / <max>`.
- The word "None" never reaches a prompt.

## Pass and grade math (LLM)
- The LLM gets the marks lines and the rule chunks, does the math, and returns each step: label, expression, result.
- The answer cites the rule chunks it used.
- Grades: a grade already in the grades table is returned as is. This holds for pass questions too: if the latest enrollment of the course is graded, a pass or grade question gets RECORDED_GRADE from code, with no rule search and no math. Code never says whether the grade is a pass. In a question that also asks about documents, the grade goes to the LLM as a fact instead. A retake with no grade yet runs the pass math.
- grading_type relative and asked to predict: RELATIVE_GRADE. Still give the pass check.
- grading_type absolute: predict from the cutoff chunk.
- grading_type not found in any chunk: give both cases, the relative reason and the absolute prediction.
- Every pass answer that does the math adds ATTENDANCE_CAVEAT. A recorded grade is final and gets no caveat.
- Each math step that decides the outcome compares numbers with `>=` or `<`. Code rejects a found-rule answer whose steps have no comparison and retries once.
- Since M7.20, code also works out every step with a safe parser and checks the pass fields against the steps and the marks (see llm.md). This catches a wrong sum or a wrong comparison. It does not catch a wrong rule value read from a chunk; the eval math check (M7.18) does.
- Eval math check (M7.18): the eval script saves the LLM's answers and steps. Claude Code then reads them and the seed data in the session, redoes each calculation and records the verdict. No API key. The app never calls Claude.

## Auth
- passlib bcrypt for passwords. PyJWT tokens, expiry `auth.jwt_expiry_min`.
- Token holds user_id, role, student_id.
- Signing secret comes from the env var named in `auth.jwt_secret_env`, never from config.yaml. Shorter than `auth.jwt_secret_min_bytes`: refuse to start.
- `python -m src.cli user add <user_id> --role student|admin [--student-id <id>]` creates a user. The password is read from a prompt, never from an argument.

## Seed data
- The seed data lives in data/student_seed.sql: one `INSERT` per line, for departments, classes, students, enrollments, exams, marks and grades. It was made once by a Faker generator, which is now removed. Edit the file by hand. Ask the user before adding new fake data.
- 202 students across 3 departments. Completed-semester grades are fake and assigned by rank of score. They do not follow any real cutoff.
- Hand-added edge cases: a second attempt after an F, a cancelled exam, scores of 0, a student in only one course, a student with no enrollments. tests/test_seed_sql.py checks that they stay in the file.
- `seed --sql <file>` loads it: it clears student data and student logins, upserts courses from courses.json, then runs each line in one transaction. Any line that is not one `INSERT` into those tables is refused. Admin logins are kept.
- Real student data replaces seed data later.
