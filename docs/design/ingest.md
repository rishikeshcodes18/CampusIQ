# Ingest design

Flow: PDF, page check, text or OCR, markdown, classify, chunk, embed and index. Docs of the `rules.doc_types` types also go to the rule extractor (v0.9).

## Page check
- Extract each page with pymupdf4llm to markdown.
- Send the page to OCR when any of these is true:
  - text has fewer than `extract.min_text_chars` characters
  - images cover more than `extract.max_image_ratio` of the page area and the text has fewer than `extract.image_page_min_text_chars` characters (a letterhead or watermark behind a full text body keeps its text)
  - junk characters are more than `extract.junk_char_ratio` of the text
- Text pages get `extract_conf = 1.0`, `source = "text"`.

## OCR
- Render the page at `extract.ocr_dpi`, run PaddleOCR (CPU) with `models.ocr_lang`.
- If the image would have more than `extract.ocr_max_pixels` pixels, lower the dpi so it fits. This caps OCR memory use.
- `extract_conf` = mean of line scores weighted by character count.
- `min_digit_conf` = lowest score among lines that contain a digit. 1.0 if no digit lines.
- `source = "ocr"`. OCR output has no headings, so the chunker falls back to recursive split.

## Courses and aliases
- `courses` table: code (primary key), name, aliases (JSON list), credits, grading_type (absolute or relative), course_type (theory, lab, project).
- Match order: exact code, exact alias in lowercase, fuzzy code (router only), fuzzy alias of the same kind (lab or theory). Fuzzy means a rapidfuzz score at or above `confidence.alias_fuzzy_min`. A fuzzy code tied between two codes returns None. Ingest matches heading codes exactly. No match returns None.

## Classifier
- doc_type is one of: rules, syllabus, calendar, pyq, circular.
- v0.3: keywords in the file name and first page, plus a manual override flag in the CLI.
- v0.5: LLM fallback when keyword confidence is below `confidence.classifier_min`. Still below: flag for admin.
- course_code is set per doc in v1 and copied onto every chunk.
- Course-code regex for headings: `^[A-Z]{4}\d{3}[LPJ]`. More than one course-code heading in a doc: warn "multiple courses found, split this PDF".
- A course code inside running text (for example a prerequisite line) does not count.

## Chunking
- Heading chunk: split at markdown headings and numbered clauses. A markdown heading over `chunk.max_heading_words` words is body text (table cells extracted as `#`). Only bold or markdown clauses set the top number for the list-item rule below. A whole-line bold clause (`**9.4 Title**` or `**10. Title**`) is always a heading and, like a markdown heading, is not kept in the body. If it has no body and no child clause, its title becomes its body. A whole-bold line right after it joins its title (wrapped heading). A single-number clause lower than the first top-level number (`**1. Item**` under 9.3) is a list item and nests under the deepest open clause. A plain clause (`^\d+(\.\d+)*\s`) is a heading only after a boundary line and when its title starts with a capital, quote or "(". A sentence cut by a page break stays in one block. Syllabus splits at "Module N" or "Unit N" and sets `module_no`. PYQ splits per question.
- A plain numbered line counts as a clause only after a blank line, a heading, a table, or a line ending in `. : ; ? ! )`. A wrapped line like "75 percent of classes" stays body text.
- Clauses nest by their numbers, not by markdown level: `4` after `## 3.2` is a sibling of 3.2, `3.2.1` is its child.
- Table chunk: a table is never cut mid-row. Big tables split by rows and repeat the header row in every piece. A blank line or a new separator row starts a new table. A header too big for one chunk: warn and split the table as text.
- Recursive split: only when a section is over `chunk.max_tokens`. Order: blank line, sentence end, word. Overlap `chunk.overlap_tokens`.
- Merge: a section under `chunk.min_tokens` merges with the next sibling.
- Every chunk text starts with its heading path, for example `Academic Rules > 3.2 Attendance`.
- Token counts use the embedding model's tokenizer.
- chunk_id = short hash of doc_id, heading_path and part index. Same input gives the same id.

## Chunk fields
chunk_id, doc_id, doc_type, course_code, module_no, heading_path, page_start, page_end, text, extract_conf, min_digit_conf, source, is_latest, applies_to_batch ("all"), ingested_at (UTC ISO, v0.7).

## Documents table
doc_id, file_name, file_hash, doc_type, course_code, effective_date, is_latest, superseded_by, ingested_at.
- Ingest writes one row per doc (v0.7). Every chunk of the doc carries the same `ingested_at`.
- "Newer" means a later `ingested_at`. It is not the date the doc was issued.

## Re-ingest
- Same file hash: skip. `ingested_at` stays.
- Changed hash: delete the old doc's chunks and BM25 entries, then ingest again with a new `ingested_at`.

## Rule extraction (v0.9)
- Runs after chunking, for docs whose doc_type is in `rules.doc_types`. The local model reads each chunk of the doc with the prompt `rules.prompt` and returns rows: rule_type, exam_name, value, unit.
- `rules.rule_types` lists the allowed rule types (pass_mark, weightage, grade_cutoff, exam_minimum, attendance). A row with another type is dropped.
- Code sets course_code from the doc and takes source_chunk_id, page (the chunk's page_start) and ingested_at from the chunk. The model does not choose them.
- Code drops a row whose value text is not in its chunk text (whitespace ignored) or whose chunk_id is not in Chroma.
- The rows of a changed doc are deleted and extracted again. An unchanged doc is skipped and the model is not called. No model reachable: the doc is ingested without rule rows and a warning is logged. A model error during extraction fails the ingest of that doc, and the next ingest retries it.
- Two docs for one course and rule: the newer `ingested_at` is active (data-and-rules.md).
