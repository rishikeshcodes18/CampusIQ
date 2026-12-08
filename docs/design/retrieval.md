# Retrieval design

Flow: filter, BM25 and vector search, RRF merge, rerank, threshold.

## Stores
- Chroma holds chunk text, embeddings and metadata. It is the source of truth.
- BM25 (rank_bm25) is rebuilt from Chroma at startup and after every ingest or delete.
- The Chroma collection metadata stores the embedding model name. If it differs from `models.embedding`, warn and ask to reindex. Do not search with mixed models.

## Filter
- Runs before search, on metadata only.
- Always: `is_latest = true`.
- From the router: `doc_type`, `course_code`, `module_no` when known. `doc_type` can be one type or a list (any of).
- Chroma uses `where` (`$eq`, or `$in` for a list). BM25 filters its candidate list in Python with the same conditions.
- If the router is unsure of doc_type, search all types.
- Pass and grade questions (v0.7): doc_type rules or circular, plus syllabus chunks of the asked course. Every kept chunk goes to the prompt with its `ingested_at`, newest first.

## Search
- BM25 top `retrieve.top_k_each`.
- Vector top `retrieve.top_k_each` with the bge model. Query and chunks use the same model.

## RRF merge
- score = sum over lists of 1 / (`retrieve.rrf_k` + rank). Rank starts at 1.
- A chunk found by only one list still gets its single term.

## Rerank
- Cross-encoder `models.reranker` scores each (question, chunk) pair from the merged top list.
- Keep the top `retrieve.rerank_keep`.
- Best rerank score below `retrieve.rerank_threshold`: return no chunks. The answer layer then gives the "no info" reply.

## Result record
chunk_id, text, doc_id, file_name, page_start, page_end, heading_path, extract_conf, bm25_rank, vector_rank, rrf_score, rerank_score.

Scores are ranking signals, not probabilities. Never show them to students as confidence.
