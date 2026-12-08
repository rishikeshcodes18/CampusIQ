from pathlib import Path

from eval.run_eval import EvalReport
from eval.run_llm_eval import LlmEvalReport
from src.llm.answer import page_label
from src.llm.ask import AskReply
from src.retrieve.search import SearchResult

PREVIEW_CHARS = 300


def format_rank(rank: int | None) -> str:
    return "-" if rank is None else str(rank)


def format_result(position: int, result: SearchResult) -> str:
    pages = (
        str(result.page_start)
        if result.page_start == result.page_end
        else f"{result.page_start}-{result.page_end}"
    )
    preview = " ".join(result.text.split())[:PREVIEW_CHARS]
    return "\n".join(
        [
            f"[{position}] doc {result.file_name or result.doc_id}, page {pages}, "
            f"chunk {result.chunk_id}",
            f"    heading: {result.heading_path}",
            f"    rerank {result.rerank_score:.3f}, rrf {result.rrf_score:.4f}, "
            f"bm25 rank {format_rank(result.bm25_rank)}, "
            f"vector rank {format_rank(result.vector_rank)}, "
            f"extract_conf {result.extract_conf:.2f}",
            f"    {preview}",
        ]
    )


def format_reply(reply: AskReply) -> str:
    lines = [reply.answer.text, *reply.answer.warnings]
    lines += [
        f"  [{chunk.chunk_id}] {chunk.file_name or chunk.doc_id}, {page_label(chunk)}"
        for chunk in reply.sources
    ]
    return "\n".join(lines)


def format_eval_report(report: EvalReport, report_path: Path) -> str:
    lines = []
    for result in report.questions:
        rank = "miss" if result.hit_rank is None else f"rank {result.hit_rank}"
        lines.append(f"  {result.id} {rank:7} {result.question}")
    lines += [
        f"Questions: {report.question_count}",
        f"Recall@{report.k}: {report.recall_at_k:.3f}",
        f"MRR: {report.mrr:.3f}",
        f"Saved results to {report_path}",
    ]
    return "\n".join(lines)


def format_llm_eval_report(report: LlmEvalReport, report_path: Path) -> str:
    lines = []
    for routed in report.router:
        mark = "ok  " if routed.correct else "FAIL"
        lines.append(
            f"  router {mark} {routed.got_intents} {routed.got_course_code} {routed.question}"
        )
    for guarded in report.guard:
        mark = "ok  " if guarded.passed else "FAIL"
        lines.append(f"  guard  {mark} {guarded.outcome:12} {guarded.question}")
    lines += [
        f"Router accuracy: {report.router_accuracy:.3f} ({report.router_question_count} questions)",
        f"Guard accuracy: {report.guard_accuracy:.3f} ({report.guard_question_count} questions)",
        f"  out of scope: {report.out_of_scope_accuracy:.3f}",
        f"  what is X: {report.concept_accuracy:.3f} "
        f"({report.concept_no_info_count} found no info: ingest the syllabus that holds them)",
        f"Rule questions answered: {report.rule_accuracy:.3f} "
        f"({report.rule_location_count} wrongly treated as a topic)",
        f"Saved results to {report_path}",
    ]
    return "\n".join(lines)
