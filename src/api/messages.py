from src.errors import (
    AccessDeniedError,
    DocumentConflictError,
    ExtractError,
    IndexStoreError,
    InvalidUploadError,
    LlmError,
    RetrievalError,
)

ACCESS_DENIED = "Access denied"
INVALID_REQUEST = "Invalid request"
LLM_UNAVAILABLE = "The assistant cannot answer right now. Try again later."
SEARCH_UNAVAILABLE = "Search is not available right now. Ask an admin to check the index."
SERVER_ERROR = "Something went wrong"
DOCUMENT_EXISTS = "A document with this name already exists"
NOT_A_PDF = "Upload one PDF file"
INDEX_UNAVAILABLE = "Document upload is not available right now"


def failure_reply(error: Exception) -> tuple[int, str]:
    if isinstance(error, AccessDeniedError):
        return 403, ACCESS_DENIED
    if isinstance(error, DocumentConflictError):
        return 409, DOCUMENT_EXISTS
    if isinstance(error, InvalidUploadError):
        return 422, NOT_A_PDF
    if isinstance(error, ExtractError):
        return 422, NOT_A_PDF
    if isinstance(error, IndexStoreError):
        return 503, INDEX_UNAVAILABLE
    if isinstance(error, LlmError):
        return 503, LLM_UNAVAILABLE
    if isinstance(error, RetrievalError):
        return 503, SEARCH_UNAVAILABLE
    return 500, SERVER_ERROR
