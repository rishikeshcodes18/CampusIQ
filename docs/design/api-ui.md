# API and UI design

## API (FastAPI)
- POST /login: returns a JWT.
- POST /ask: question in, answer with citations out.
- POST /ask/stream (v0.9): same input, NDJSON events. `delta` (only the new answer text, read from the `answer` field of the LLM's JSON while it streams; the UI appends it), `reset` (the reply was rejected and retried: drop the shown text), `done` (the full checked answer response, which replaces the streamed text), `error` (short message, same texts as the HTTP errors). Auth and validation errors come before the stream as normal 401 and 422. Any reply from the general answer step streams, doc or marks. Pass and class answers, fixed replies and routes where a concept question may get its location-only reply send only `done`, so an unchecked explanation is never shown. When the reader disconnects, the server stops the Ollama stream and does not write the turn to history; the UI aborts the request on logout.
- GET /docs/{doc_id} (v0.9): the source PDF, any logged-in user. The file is found by the `documents` row's file_name under `paths.documents`; unknown id or missing file gives 404. The UI sends the token in the request header.
- POST /search: raw retrieval results, student and admin.
- Admin (v0.9): POST /admin/upload, POST /admin/docs/{doc_id}/confirm, PUT /admin/docs/{doc_id} (replace), DELETE /admin/docs/{doc_id}. A student gets 403. Upload takes one PDF as multipart `file`, saves it under `paths.documents` (409 if the name exists, 422 if not a PDF) and returns the proposed doc_type, course_code, needs_review and warnings. Nothing is indexed yet. Confirm takes the admin's `doc_type`, ingests the file with that type, rebuilds BM25 and returns the chunk count; the doc is searchable after it.
- GET /admin/status (v0.9): `model_mismatch` is the embedding-model mismatch text, or null. The admin page reads it on load and shows a warning with the reindex command. Uploads, replace and delete already refuse while it is set.
- Replace (PUT /admin/docs/{doc_id}, multipart `file`) overwrites the stored PDF under its old name and re-ingests with the doc's existing doc_type, so a changed file gets a newer `ingested_at`; the same bytes return `unchanged`. A failed ingest restores the old file. Delete removes the chunks, BM25 entries, the documents row and the PDF. Unknown id gives 404.
- Every route reads the user from the token. Pydantic models for every request and response.
- Errors return a short message. Never expose file paths, stack traces or SQL.
- CLI: `ask --user <user_id>` prompts for the password and checks it as /login does. The caller and the database reach the answer for the rest of the process; there is no token and no expiry. Without `--user`, ask is doc-only.

## Answer response
answer, citations (list of doc_id, file_name, page, chunk_id, scanned: this chunk's extract_conf is below the OCR warn level), warnings (list of fixed reply keys), intents.
Warning keys: `scan_warning` (a cited chunk is from a low-confidence scan), `attendance_not_checked` (pass or grade answer ignores attendance). Texts live in `WARNING_TEXTS` in src/llm/prompts.py; the UI maps keys to badges.
Rule citations are normal chunk citations (v0.7: no rules table).

## UI (React)
- Login page.
- Chat page: streaming answer, citation chips, scan warning badge.
- Citation click: open the PDF at the cited page with react-pdf: the file is `GET /docs/{doc_id}` with the token header, the page is the `pageNumber` prop. The scan badge shows only for a scanned citation.
- Admin pages: upload, confirm doc_type, replace doc, delete doc.
- Warnings shown in the admin UI: multi-course doc, embedding model mismatch, low classifier confidence.

## Theme
Three colours only. Define them once as CSS variables and use the variables everywhere.
- Midnight black `#0B0D12`: page and panel background.
- Electric cobalt blue `#1F51FF`: primary buttons, links, user chat bubbles, active nav. Text on cobalt is white.
- Acid lime `#C6FF00`: accents: citation chips, focus rings, warning badges, streaming cursor. Text on lime is midnight black.
- Body text: off-white `#E6E8EE` on midnight black, for readability. No other hues.
- Cobalt on black is 3.4:1 contrast. Use it for buttons, borders and large text, not body text.

## Frontend build
- Vite 7, React, TypeScript, Vitest. `npm run dev` serves the UI and proxies `/api/*` to the API (strips `/api`), so the API needs no CORS. The API address comes from env `IDP_API_URL`, default `http://localhost:8000`.
- Token: kept in `sessionStorage`. Expired on load, or when `exp` passes while open, means logged out.
- Windows App Control blocks the native DLLs of Vite 8 (rolldown), and rolldown's WASM build cannot open `C:\` paths. So Vite stays on 7, and `overrides` in package.json swap Rollup for `@rollup/wasm-node` and esbuild for `esbuild-wasm`. Do not upgrade Vite or drop the overrides without testing on this laptop.
