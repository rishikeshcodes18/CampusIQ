# API and UI design

## API (FastAPI)
- POST /login: returns a JWT.
- POST /ask: question in, answer with citations out. Streaming version for the UI (v0.9).
- POST /search: raw retrieval results, student and admin.
- Admin (v0.9): POST /admin/upload, POST /admin/docs/{doc_id}/confirm, PUT /admin/docs/{doc_id} (replace), DELETE /admin/docs/{doc_id}. A student gets 403.
- Every route reads the user from the token. Pydantic models for every request and response.
- Errors return a short message. Never expose file paths, stack traces or SQL.
- CLI: `ask --user <user_id>` prompts for the password and checks it as /login does. The caller and the database reach the answer for the rest of the process; there is no token and no expiry. Without `--user`, ask is doc-only.

## Answer response
answer, citations (list of doc_id, file_name, page, chunk_id), warnings (list of fixed reply keys), intents.
Warning keys: `scan_warning` (a cited chunk is from a low-confidence scan), `attendance_not_checked` (pass or grade answer ignores attendance). Texts live in `WARNING_TEXTS` in src/llm/prompts.py; the UI maps keys to badges.
Rule citations are normal chunk citations (v0.7: no rules table).

## UI (React)
- Login page.
- Chat page: streaming answer, citation chips, scan warning badge.
- Citation click: open the PDF at the cited page with react-pdf (`/docs/{doc_id}#page=N`).
- Admin pages: upload, confirm doc_type, replace doc, delete doc.
- Warnings shown in the admin UI: multi-course doc, embedding model mismatch, low classifier confidence.
