# API and UI design

## API (FastAPI)
- POST /login: returns a JWT.
- POST /ask: question in, answer with citations out. Streaming version for the UI (v0.9).
- POST /search: raw retrieval results, admin only.
- Admin (v0.9): POST /admin/upload, POST /admin/docs/{doc_id}/confirm, DELETE /admin/docs/{doc_id}, GET /admin/rules, POST /admin/rules/{rule_id}/approve, POST /admin/rules/{rule_id}/reject.
- Every route reads the user from the token. Pydantic models for every request and response.
- Errors return a short message. Never expose file paths, stack traces or SQL.

## Answer response
answer, citations (list of doc_id, file_name, page, chunk_id), warnings (list of fixed reply keys), intents.

## UI (React)
- Login page.
- Chat page: streaming answer, citation chips, scan warning badge.
- Citation click: open the PDF at the cited page with react-pdf (`/docs/{doc_id}#page=N`).
- Admin pages: upload, confirm doc_type, approve or reject rules, mark superseded, delete doc.
- Warnings shown in the admin UI: multi-course doc, embedding model mismatch, low classifier confidence.
