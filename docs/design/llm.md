# LLM design

## Ollama client
- Model from `models.llm`, fallback `models.llm_fallback`. URL and timeout from `ollama`.
- At startup, check the model is pulled. If not, raise an error that says `ollama pull <name>`.
- Fallback: used at startup when the primary is not pulled, and at runtime when a chat with the primary fails with an Ollama error (for example out of memory). Switch once and keep the fallback for the session. Connection errors do not switch.

## Router
- Output (Pydantic): intents (list), course_code or null, module_no or null, needs_data (bool), topic or null, student_id or null, exam or null, class_name or null, other_student (bool).
- student_id: the student id or student name written in the question. Code resolves it to one student_id and compares it with the token (student) or checks it exists (admin). class_marks intent: the question asks about a whole class (average, highest, count).
- topic: set only when the question asks to explain, define or describe a subject topic ("deadlock"). On syllabus and pyq routes, search and rerank use the topic, not the full question, because a topic list scores low against "What is X?". The answer prompt still gets the full question.
- Search scope by intent: rules searches rules and circular docs, calendar searches calendar and circular docs, syllabus and pyq search their own type. Data intents add no doc type.
- Intents: rules, syllabus, course_info, calendar, pyq, marks, grades, class_marks, out_of_scope. course_info is a catalog fact about one course (name, code, credits, LTPC, prerequisites, modules, syllabus): it searches the course's syllabus chunks and never gets the concept reply.
- More than one intent is allowed. "Will I pass X?" gives rules plus marks. Its search scope adds the syllabus doc of course X.
- Course names go through the alias matcher. Not sure of the course: ask back "Did you mean <name> (<code>)?".
- Invalid JSON: retry once. Still invalid: CANT_ANSWER.

## Answer
- The prompt holds: today's date, the question, the retrieved chunks with their chunk_ids and `ingested_at` (newest first), and the marks lines from Python (see data-and-rules.md).
- Chunks that contradict: the model uses the newer one and cites it.
- The model answers only from the supplied text and data. It cites chunk_ids.
- Code checks that every cited chunk_id was supplied. An unknown id rejects the answer: retry once, then CANT_ANSWER.
- A question asking to explain a concept gets only where it appears: course, module, and the PYQ file and page. No explanation. The answer model flags `concept_question`; code then drops its text and builds CONCEPT_LOCATION from the cited chunks. Code honours the flag only when every document intent from the router is syllabus or pyq. Code turns a syllabus intent into course_info when the router named a course and no topic. For rules or calendar routes the flag is ignored and the answer text is kept. PYQ years are not stored on chunks yet, so the file name stands in for the year.
- A cited chunk with `extract_conf` below `confidence.ocr_warn_below` adds the warning key `scan_warning` (text SCAN_WARNING). Pass and grade answers that do the math add `attendance_not_checked` (text ATTENDANCE_CAVEAT). A recorded grade does not. Answers carry keys; the CLI prints the text.
- Python computes only trivial rule-free arithmetic on database rows: highest, lowest, sums of marks, differences and above-N comparisons (`src/llm/marks_reply.py`). Anything that depends on a rule (grade, pass or fail, weightage) stays with the model. NULL is not held and is left out; 0 counts as zero.
- Router gate (`src/llm/question_words.py`, word lists in `config.yaml` under `question_words`): after the model router, marks, grades and class_marks stay only when the question has a personal word (my, me, I) with a marks word, or names a course by code, name or alias. Otherwise they become `rules`. The gate only demotes. Marks words match typos (marx) by fuzzy score. Config `course_aliases` (DSA, OS, CN, DBMS) are merged into the course aliases.
- Marks reply type comes from the question: mark, grade, yes_no (a comparison word and a number, such as "is my CAT1 above 25") or max (highest, lowest). Words in `question_words.all_courses` with no course named mean every course of the caller's student: a table, never "Which course do you mean?". Two named courses give one table and, for compare or difference, a difference of held totals.
- Privacy is decided by code from identity, not from words: marks always come from the token's student_id. A named id or name is refused unless it resolves to exactly the token's student; a mention that is only a marks word, course or code is ignored; relational words (friend, roommate, his, her) refuse a student caller. Router other_student is a hint and is not used.
- Pass, grade and class answers: the model does the math. Output adds `rule_found` (bool), `grading_type` (absolute, relative or unknown) and `steps` (label, expression, result). They cite the rule chunks used.
- Step check: a safe parser (numbers, + - * /, parentheses, comparisons; no `eval`) works out every step. A result off by more than `chat.step_tolerance`, a comparison whose true or false is wrong, or an expression it cannot parse rejects the reply: retry once, then CANT_ANSWER.
- Pass output adds `total_so_far`, `pass_mark`, `outcome` (can_pass, cannot_pass, passed, failed) and, for an exam not held yet, `needed_exam`, `needed_score`, `needed_max`. `total_so_far` and `needed_score` must each be a step's result; `pass_mark` and `needed_max` must appear in a step. can_pass needs `needed_score` at most `needed_max`, cannot_pass above it, passed needs the total at least the pass mark. When the marks show an exam not held yet (NULL, not cancelled), the outcome must be can_pass or cannot_pass and `needed_exam` must be one of those exams; when every exam is held, it must be passed or failed. Python writes the pass sentence from these fields with the PASS_SENTENCES templates (PASS_SENTENCES_ADMIN names the student for an admin caller); it formats, it does no math. A question that also asks for a grade keeps the model's answer after the pass sentence.
- `rule_found` false: code replaces the answer with RULE_MISSING. `grading_type` relative on a grade prediction: RELATIVE_GRADE, plus the pass check.
- Guard: a grade prediction for a course whose `courses.grading_type` is `relative` gets RELATIVE_GRADE from code, before any LLM call. A pass check in the same question still runs. This stops a "both cases" answer from predicting a grade for a course the table marks relative.

- Rules table (v0.9, M9.8): pass and grade prompts get the active rule rows of the course (and general rows) from `get_rules(course_code)`, labelled authoritative, with page and source chunk_id. A row outranks a chunk that differs and the answer names the source. A row's chunk_id passes the citation check. No row: chunks are used. Neither: RULE_MISSING. A cited row chunk that was not retrieved gives no entry in `sources`.

## Follow-ups
- Keep the last `chat.history_turns` turns per user. Never share history between users.
- History stores the question as the student typed it, not the rewrite. A rewrite mistake (such as a copied typo) cannot spread to later turns. Context reaches back only `chat.history_turns` turns.
- Rewrite a follow-up into a full question before routing. Only a message that looks like a follow-up goes to the LLM: at most `chat.follow_up_max_words` words, or a follow-up word ("it", "that", "the course", "too", "what about", a leading "and" or "no" and so on). Any other message is used as typed.
- The rewrite reply has `stands_alone`. True: the message is used as typed, so an unrelated earlier turn is never merged in.
- "yes" (or ok, sure, correct) right after "Did you mean NAME (CODE)?" re-asks the earlier question with CODE confirmed. No rewrite, and no second ask-back.

## Fixed replies
Use these exact strings. The LLM never writes them.
- OUT_OF_SCOPE: "I answer questions about courses, college rules, the academic calendar, PYQs, and your marks and grades. For subject doubts, ask your faculty."
- NO_INFO: "I could not find this in the college documents."
- CANT_ANSWER: "Something went wrong while answering. Please try again."
- RELATIVE_GRADE: "This course uses relative grading. The grade depends on the whole class's marks, so it can't be predicted."
- NOT_ENROLLED: "You are not registered for {course_name} ({course_code})."
- NOT_ENROLLED_ADMIN: "Student {student_id} is not registered for {course_name} ({course_code})." Used when the caller is an admin.
- RULE_MISSING: "I can't compute this. The rule was not found in the college documents."
- RECORDED_GRADE: "Recorded grade in {course_code} ({semester}): {grade}. This course is already graded." Grade points follow the grade when recorded.
- NOT_YOUR_DATA: "You can only see your own marks and grades."
- STUDENT_NOT_FOUND: "No student with id {student_id}."
- ASK_WHICH_STUDENT: "Which student do you mean? Give the student id."
- ATTENDANCE_CAVEAT: "Attendance is not checked yet."
- SCAN_WARNING: "Part of this answer comes from a scanned page. Please check the PDF."
- ASK_COURSE: "Did you mean {course_name} ({course_code})?"
- ASK_WHICH_COURSE: "Which course do you mean?" Used when a marks or grades question names no course. No search and no data tools run.
- CONCEPT_LOCATION: "I don't explain subject topics. For subject doubts, ask your faculty. This topic appears in:\n{locations}"
  Each location line is built by code: `- [PYQ, ]<course_code>, Module <n>, <file name>, page <p>`.
