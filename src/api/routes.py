import logging
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from src.api.auth import INVALID_TOKEN, authenticate, create_access_token, decode_access_token
from src.api.stream import NDJSON_MEDIA_TYPE, ndjson_events
from src.config import Settings
from src.data.db import Database
from src.data.tools import Caller
from src.errors import AuthError, StreamCancelledError
from src.ingest.classify import DocType
from src.ingest.pipeline import IngestTools
from src.ingest.register import find_document
from src.llm.answer_stream import AnswerSink
from src.llm.ask import AskReply, AskServices, answer_question
from src.llm.prompts import WarningKey
from src.llm.rewrite import ChatHistory
from src.retrieve.search import SearchResult, SearchScope, search

logger = logging.getLogger(__name__)

bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter()


@dataclass
class ApiState:
    settings: Settings
    jwt_secret: str
    ask_services: AskServices
    history: ChatHistory
    ingest_tools: IngestTools | None = None


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1)
    password: str = Field(min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class AskRequest(RequestModel):
    question: str = Field(min_length=1)


class Citation(BaseModel):
    doc_id: str
    file_name: str | None
    page: int
    chunk_id: str
    scanned: bool


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    warnings: list[WarningKey]
    intents: list[str]


class SearchRequest(RequestModel):
    query: str = Field(min_length=1)
    doc_type: DocType | None = None
    course_code: str | None = None
    module_no: int | None = None


class SearchResponse(BaseModel):
    results: list[SearchResult]


def api_state(request: Request) -> ApiState:
    return request.app.state.api


def current_caller(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> Caller:
    if credentials is None:
        raise AuthError(INVALID_TOKEN)
    state = api_state(request)
    return decode_access_token(credentials.credentials, state.settings, state.jwt_secret)


def answer_response(reply: AskReply, settings: Settings) -> AnswerResponse:
    chunk_citations = [
        Citation(
            doc_id=source.doc_id,
            file_name=source.file_name,
            page=source.page_start,
            chunk_id=source.chunk_id,
            scanned=source.extract_conf < settings.confidence.ocr_warn_below,
        )
        for source in reply.sources
    ]
    return AnswerResponse(
        answer=reply.answer.text,
        citations=chunk_citations,
        warnings=reply.answer.warnings,
        intents=list(reply.route.intents),
    )


@router.post("/login")
def login(body: LoginRequest, request: Request) -> TokenResponse:
    state = api_state(request)
    with Database(state.settings) as database:
        caller = authenticate(database, body.user_id, body.password)
    logger.info("User %s logged in", caller.user_id)
    return TokenResponse(access_token=create_access_token(caller, state.settings, state.jwt_secret))


def run_ask(
    question: str, state: ApiState, caller: Caller, sink: AnswerSink | None = None
) -> AnswerResponse:
    turns = state.history.recent(caller.user_id)
    with Database(state.settings) as database:
        services = replace(state.ask_services, database=database, answer_sink=sink)
        reply = answer_question(question, turns, date.today(), services, state.settings, caller)
    if sink is not None and sink.cancelled():
        raise StreamCancelledError("The reader left before the answer finished")
    state.history.add(caller.user_id, question, reply.answer.text)
    return answer_response(reply, state.settings)


@router.post("/ask")
def ask(
    body: AskRequest,
    request: Request,
    caller: Annotated[Caller, Depends(current_caller)],
) -> AnswerResponse:
    return run_ask(body.question, api_state(request), caller)


@router.post("/ask/stream")
def ask_stream(
    body: AskRequest,
    request: Request,
    caller: Annotated[Caller, Depends(current_caller)],
) -> StreamingResponse:
    work = partial(run_ask, body.question, api_state(request), caller)
    return StreamingResponse(ndjson_events(work), media_type=NDJSON_MEDIA_TYPE)


DOCUMENT_NOT_FOUND = "Document not found"


def find_document_file(state: ApiState, doc_id: str) -> Path | None:
    with Database(state.settings) as database:
        document = find_document(database, doc_id)
    if document is None or Path(document.file_name).name != document.file_name:
        return None
    root = state.settings.paths.documents
    direct = root / document.file_name
    if direct.is_file():
        return direct
    return next(
        (path for path in root.rglob("*") if path.is_file() and path.name == document.file_name),
        None,
    )


@router.get("/docs/{doc_id}")
def read_document(
    doc_id: str,
    request: Request,
    caller: Annotated[Caller, Depends(current_caller)],
) -> FileResponse:
    path = find_document_file(api_state(request), doc_id)
    if path is None:
        raise HTTPException(status_code=404, detail=DOCUMENT_NOT_FOUND)
    return FileResponse(path, media_type="application/pdf", content_disposition_type="inline")


@router.post("/search")
def search_chunks(
    body: SearchRequest,
    request: Request,
    caller: Annotated[Caller, Depends(current_caller)],
) -> SearchResponse:
    state = api_state(request)
    scope = SearchScope(
        doc_type=body.doc_type, course_code=body.course_code, module_no=body.module_no
    )
    results = search(body.query, scope, state.settings, state.ask_services.search)
    return SearchResponse(results=results)
