from pydantic import BaseModel, ConfigDict


class FusedCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    bm25_rank: int | None
    vector_rank: int | None
    rrf_score: float


def rank_positions(chunk_ids: list[str]) -> dict[str, int]:
    positions: dict[str, int] = {}
    for rank, chunk_id in enumerate(chunk_ids, start=1):
        positions.setdefault(chunk_id, rank)
    return positions


def rrf_term(rank: int | None, rrf_k: int) -> float:
    return 0.0 if rank is None else 1.0 / (rrf_k + rank)


def rrf_fuse(bm25_ids: list[str], vector_ids: list[str], rrf_k: int) -> list[FusedCandidate]:
    bm25_ranks = rank_positions(bm25_ids)
    vector_ranks = rank_positions(vector_ids)
    candidates = [
        FusedCandidate(
            chunk_id=chunk_id,
            bm25_rank=bm25_ranks.get(chunk_id),
            vector_rank=vector_ranks.get(chunk_id),
            rrf_score=rrf_term(bm25_ranks.get(chunk_id), rrf_k)
            + rrf_term(vector_ranks.get(chunk_id), rrf_k),
        )
        for chunk_id in bm25_ranks.keys() | vector_ranks.keys()
    ]
    candidates.sort(key=lambda candidate: (-candidate.rrf_score, candidate.chunk_id))
    return candidates
