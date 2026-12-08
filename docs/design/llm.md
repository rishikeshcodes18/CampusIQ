# LLM design

## Ollama client
- Model from `models.llm`, fallback `models.llm_fallback`. URL and timeout from `ollama`.
- At startup, check the model is pulled. If not, raise an error that says `ollama pull <name>`.
- Fallback: used at startup when the primary is not pulled, and at runtime when a chat with the primary fails with an Ollama error (for example out of memory). Switch once and keep the fallback for the session. Connection errors do not switch.

## Router
- Output (Pydantic): intents (list), course_code or null, module_no or null, needs_data (bool), topic or null.
- topic: set only when the question asks to explain, define or describe a subject topic ("deadlock"). On syllabus and pyq routes, search and rerank use the topic, not the full question, because a topic list scores low against "What is X?". The answer prompt still gets the full question.
- Search scope by intent: rules searches rules and circular docs, calendar searches calendar and circular docs, syllabus and pyq search their own type. Data intents add no doc type.
- Intents: rules, syllabus, calendar, pyq, marks, grades, out_of_scope.
- More than one intent is allowed. "Will I pass X?" gives rules plus marks.
- Course names go through the alias matcher. Not sure of the course: ask back "Did you mean <name> (<code>)?".
- Invalid JSON: retry once. Still invalid: CANT_ANSWER.

## Answer
- The prompt holds: today's date, the question, the retrieved chunks with their chunk_ids, and computed data results.
- The model answers only from the supplied text and data. It cites chunk_ids.
- Code checks that every cited chunk_id was supplied. An unknown id rejects the answer: retry once, then CANT_ANSWER.
- A question asking to explain a concept gets only where it appears: course, module, and the PYQ file and page. No explanation. The answer model flags `concept_question`; code then drops its text and builds CONCEPT_LOCATION from the cited chunks. Code honours the flag only when every document intent from the router is syllabus or pyq. For rules or calendar routes the flag is ignored and the answer text is kept. PYQ years are not stored on chunks yet, so the file name stands in for the year.
- A cited chunk with `extract_conf` below `confidence.ocr_warn_below` adds SCAN_WARNING.
- Computed answers (pass check, mark needed) cite the rule row's doc and page, not a retrieved chunk.

## Follow-ups
- Keep the last `chat.history_turns` turns per user. Never share history between users.
- Rewrite a follow-up into a full question before routing.

## Fixed replies
Use these exact strings. The LLM never writes them.
- OUT_OF_SCOPE: "I answer questions about courses, college rules, the academic calendar, PYQs, and your marks and grades. For subject doubts, ask your faculty."
- NO_INFO: "I could not find this in the college documents."
- CANT_ANSWER: "Something went wrong while answering. Please try again."
- RELATIVE_GRADE: "This course uses relative grading. The grade depends on the whole class, so it can't be predicted."
- NOT_ENROLLED: "You are not registered for {course_name} ({course_code})."
- RULE_MISSING: "I can't compute this. The rule was not found in the approved documents."
- CANNOT_REACH: "Even full marks in the remaining exams would not reach the pass mark."
- ATTENDANCE_CAVEAT: "Attendance is not checked yet."
- SCAN_WARNING: "Part of this answer comes from a scanned page. Please check the PDF."
- ASK_COURSE: "Did you mean {course_name} ({course_code})?"
- CONCEPT_LOCATION: "I don't explain subject topics. For subject doubts, ask your faculty. This topic appears in:\n{locations}"
  Each location line is built by code: `- [PYQ, ]<course_code>, Module <n>, <file name>, page <p>`.
