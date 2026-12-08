import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.auth import INVALID_TOKEN, WRONG_LOGIN, read_jwt_secret
from src.api.routes import ApiState, router
from src.config import Settings, load_settings
from src.data.db import Database
from src.errors import AccessDeniedError, AuthError, IdpError, LlmError, RetrievalError
from src.index.bm25 import BM25Index
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.ingest.courses import load_courses
from src.llm.ask import AskServices
from src.llm.client import OllamaClient
from src.llm.rewrite import ChatHistory
from src.retrieve.rerank import Reranker
from src.retrieve.search import SearchServices

logger = logging.getLogger(__name__)

CONFIG_PATH = Path("config.yaml")
ACCESS_DENIED = "Access denied"
INVALID_REQUEST = "Invalid request"
LLM_UNAVAILABLE = "The assistant cannot answer right now. Try again later."
SEARCH_UNAVAILABLE = "Search is not available right now. Ask an admin to check the index."
SERVER_ERROR = "Something went wrong"


def load_search_services(settings: Settings) -> SearchServices:
    store = ChromaStore(settings, settings.models.embedding)
    if store.model_mismatch_warning:
        logger.warning("%s Run ingest with --reindex.", store.model_mismatch_warning)
    return SearchServices(
        store=store,
        bm25=BM25Index(store, settings),
        embedder=Embedder(settings),
        reranker=Reranker(settings),
    )


def load_api_state(config_path: Path) -> ApiState:
    settings = load_settings(config_path)
    jwt_secret = read_jwt_secret(settings)
    with Database(settings) as database:
        database.create_schema()
    ask_services = AskServices(
        search=load_search_services(settings),
        client=OllamaClient(settings),
        courses=load_courses(settings.paths.courses),
    )
    return ApiState(
        settings=settings,
        jwt_secret=jwt_secret,
        ask_services=ask_services,
        history=ChatHistory(settings),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not hasattr(app.state, "api"):
        logging.getLogger("src").setLevel(logging.INFO)
        app.state.api = load_api_state(CONFIG_PATH)
    yield


def error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": message})


async def handle_auth_error(request: Request, error: Exception) -> JSONResponse:
    message = str(error) if str(error) == WRONG_LOGIN else INVALID_TOKEN
    return error_response(401, message)


async def handle_access_denied(request: Request, error: Exception) -> JSONResponse:
    logger.info("Access denied on %s: %s", request.url.path, error)
    return error_response(403, ACCESS_DENIED)


async def handle_validation_error(request: Request, error: Exception) -> JSONResponse:
    return error_response(422, INVALID_REQUEST)


async def handle_idp_error(request: Request, error: Exception) -> JSONResponse:
    logger.error("Request to %s failed: %s", request.url.path, error)
    if isinstance(error, LlmError):
        return error_response(503, LLM_UNAVAILABLE)
    if isinstance(error, RetrievalError):
        return error_response(503, SEARCH_UNAVAILABLE)
    return error_response(500, SERVER_ERROR)


def create_app(state: ApiState | None = None) -> FastAPI:
    app = FastAPI(title="College IDP", lifespan=lifespan)
    if state is not None:
        app.state.api = state
    app.include_router(router)
    app.add_exception_handler(AuthError, handle_auth_error)
    app.add_exception_handler(AccessDeniedError, handle_access_denied)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(IdpError, handle_idp_error)
    return app


app = create_app()
