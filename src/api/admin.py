import logging
import os
import re
import threading
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict

from src.api.routes import ApiState, api_state, current_caller, find_document_file
from src.data.db import Database
from src.data.tools import Caller
from src.errors import AccessDeniedError, DocumentConflictError, IndexStoreError, InvalidUploadError
from src.index.delete_doc import delete_document
from src.ingest.classify import DocType
from src.ingest.pipeline import IngestTools, ingest_pdf, preview_classification
from src.ingest.register import find_document

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF"
PDF_SUFFIX = ".pdf"
SAFE_STEM = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9 _.\-\[\]()]*[A-Za-z0-9_\])])?$")
INGEST_LOCK = threading.Lock()
UPLOAD_NOT_FOUND = "Uploaded document not found"
DOC_NOT_FOUND = "Document not found"

admin_router = APIRouter(prefix="/admin")


class UploadResponse(BaseModel):
    doc_id: str
    file_name: str
    doc_type: DocType | None
    course_code: str | None
    needs_review: bool
    warnings: list[str]


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_type: DocType


class ConfirmResponse(BaseModel):
    doc_id: str
    doc_type: DocType
    course_code: str | None
    chunks: int
    warnings: list[str]


class ReplaceResponse(BaseModel):
    doc_id: str
    doc_type: DocType
    course_code: str | None
    chunks: int
    unchanged: bool
    warnings: list[str]


class DeleteResponse(BaseModel):
    doc_id: str
    chunks_deleted: int


class StatusResponse(BaseModel):
    model_mismatch: str | None


def current_admin(caller: Annotated[Caller, Depends(current_caller)]) -> Caller:
    if caller.role != "admin":
        raise AccessDeniedError(f"{caller.user_id} is not an admin")
    return caller


def ingest_tools_of(state: ApiState) -> IngestTools:
    tools = state.ingest_tools
    if tools is None:
        raise IndexStoreError("Ingest tools are not loaded")
    if tools.store.model_mismatch_warning:
        raise IndexStoreError(tools.store.model_mismatch_warning)
    return tools


def safe_pdf_name(raw_name: str | None) -> str:
    name = Path(raw_name or "").name
    stem, suffix = Path(name).stem, Path(name).suffix
    if suffix.lower() != PDF_SUFFIX or not SAFE_STEM.match(stem):
        raise InvalidUploadError(f"Not an accepted PDF file name: {raw_name}")
    return f"{stem}{PDF_SUFFIX}"


def pending_pdf_path(state: ApiState, doc_id: str) -> Path | None:
    if not SAFE_STEM.match(doc_id):
        return None
    path = state.settings.paths.documents / f"{doc_id}{PDF_SUFFIX}"
    return path if path.is_file() else None


def save_upload(state: ApiState, name: str, content: bytes) -> Path:
    if not content.startswith(PDF_MAGIC):
        raise InvalidUploadError(f"{name} is not a PDF")
    path = state.settings.paths.documents / name
    with Database(state.settings) as database:
        if find_document(database, path.stem) is not None:
            raise DocumentConflictError(f"{path.stem} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.part")
    temp_path.write_bytes(content)
    os.replace(temp_path, path)
    return path


@admin_router.get("/status")
def index_status(
    request: Request,
    admin: Annotated[Caller, Depends(current_admin)],
) -> StatusResponse:
    tools = api_state(request).ingest_tools
    mismatch = tools.store.model_mismatch_warning if tools else None
    return StatusResponse(model_mismatch=mismatch)


@admin_router.post("/upload")
def upload_document(
    file: UploadFile,
    request: Request,
    admin: Annotated[Caller, Depends(current_admin)],
) -> UploadResponse:
    state = api_state(request)
    name = safe_pdf_name(file.filename)
    tools = ingest_tools_of(state)
    content = file.file.read()
    with INGEST_LOCK:
        path = save_upload(state, name, content)
        try:
            classification = preview_classification(path, tools)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    logger.info("Admin %s uploaded %s", admin.user_id, name)
    return UploadResponse(
        doc_id=path.stem,
        file_name=name,
        doc_type=classification.doc_type,
        course_code=classification.course_code,
        needs_review=classification.needs_review,
        warnings=classification.warnings,
    )


@admin_router.post("/docs/{doc_id}/confirm")
def confirm_document(
    doc_id: str,
    body: ConfirmRequest,
    request: Request,
    admin: Annotated[Caller, Depends(current_admin)],
) -> ConfirmResponse:
    state = api_state(request)
    path = pending_pdf_path(state, doc_id)
    if path is None:
        raise HTTPException(status_code=404, detail=UPLOAD_NOT_FOUND)
    tools = ingest_tools_of(state)
    with INGEST_LOCK, Database(state.settings) as database:
        if find_document(database, doc_id) is not None:
            raise DocumentConflictError(f"{doc_id} is already added")
        outcome = ingest_pdf(path, tools, database, body.doc_type)
        saved = find_document(database, doc_id)
        state.ask_services.search.bm25.rebuild()
    logger.info("Admin %s confirmed %s as %s", admin.user_id, doc_id, body.doc_type)
    warnings = outcome.classification.warnings if outcome.classification else []
    return ConfirmResponse(
        doc_id=doc_id,
        doc_type=body.doc_type,
        course_code=saved.course_code if saved else None,
        chunks=outcome.chunks,
        warnings=warnings,
    )


def restore_file(path: Path, previous: bytes) -> None:
    temp_path = path.with_name(f"{path.name}.part")
    temp_path.write_bytes(previous)
    os.replace(temp_path, path)


@admin_router.put("/docs/{doc_id}")
def replace_document(
    doc_id: str,
    file: UploadFile,
    request: Request,
    admin: Annotated[Caller, Depends(current_admin)],
) -> ReplaceResponse:
    state = api_state(request)
    tools = ingest_tools_of(state)
    content = file.file.read()
    if not content.startswith(PDF_MAGIC):
        raise InvalidUploadError(f"{doc_id} replacement is not a PDF")
    with INGEST_LOCK, Database(state.settings) as database:
        existing = find_document(database, doc_id)
        path = find_document_file(state, doc_id)
        if existing is None or path is None:
            raise HTTPException(status_code=404, detail=DOC_NOT_FOUND)
        previous = path.read_bytes()
        temp_path = path.with_name(f"{path.name}.part")
        temp_path.write_bytes(content)
        os.replace(temp_path, path)
        try:
            outcome = ingest_pdf(path, tools, database, existing.doc_type)
        except Exception:
            restore_file(path, previous)
            raise
        saved = find_document(database, doc_id)
        state.ask_services.search.bm25.rebuild()
    logger.info("Admin %s replaced %s", admin.user_id, doc_id)
    warnings = outcome.classification.warnings if outcome.classification else []
    return ReplaceResponse(
        doc_id=doc_id,
        doc_type=existing.doc_type,
        course_code=saved.course_code if saved else None,
        chunks=outcome.chunks,
        unchanged=outcome.skipped,
        warnings=warnings,
    )


@admin_router.delete("/docs/{doc_id}")
def delete_document_route(
    doc_id: str,
    request: Request,
    admin: Annotated[Caller, Depends(current_admin)],
) -> DeleteResponse:
    state = api_state(request)
    tools = ingest_tools_of(state)
    with INGEST_LOCK, Database(state.settings) as database:
        path = find_document_file(state, doc_id)
        result = delete_document(doc_id, database, tools.store, state.ask_services.search.bm25)
        if not result.document_deleted and result.chunks_deleted == 0:
            raise HTTPException(status_code=404, detail=DOC_NOT_FOUND)
        if path is not None:
            path.unlink(missing_ok=True)
    logger.info("Admin %s deleted %s", admin.user_id, doc_id)
    return DeleteResponse(doc_id=doc_id, chunks_deleted=result.chunks_deleted)
