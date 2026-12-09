import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.admin import admin_router
from src.api.auth import INVALID_TOKEN, WRONG_LOGIN, read_jwt_secret
from src.api.messages import ACCESS_DENIED, INVALID_REQUEST, failure_reply
from src.api.routes import ApiState, router
from src.config import Settings, load_settings
from src.data.db import Database
from src.errors import AccessDeniedError, AuthError, IdpError
from src.index.bm25 import BM25Index
from src.index.embed import Embedder
from src.index.store import ChromaStore
from src.ingest.chunk import load_token_counter
from src.ingest.courses import load_courses
from src.ingest.pipeline import IngestTools
from src.llm.ask import AskServices
from src.llm.client import OllamaClient
from src.llm.rewrite import ChatHistory
from src.retrieve.rerank import Reranker
from src.retrieve.search import SearchServices

logger = logging.getLogger(__name__)

CONFIG_PATH = Path("config.yaml")


def load_search_services(settings: Settings, embedder: Embedder) -> SearchServices:
    store = ChromaStore(settings, settings.models.embedding)
    if store.model_mismatch_warning:
        logger.warning("%s Run ingest with --reindex.", store.model_mismatch_warning)
    return SearchServices(
        store=store,
        bm25=BM25Index(store, settings),
        embedder=embedder,
        reranker=Reranker(settings),
    )


def load_api_state(config_path: Path) -> ApiState:
    settings = load_settings(config_path)
    jwt_secret = read_jwt_secret(settings)
    with Database(settings) as database:
        database.create_schema()
    embedder = Embedder(settings)
    search_services = load_search_services(settings, embedder)
    client = OllamaClient(settings)
    courses = load_courses(settings.paths.courses)
    ask_services = AskServices(search=search_services, client=client, courses=courses)
    ingest_tools = IngestTools(
        settings=settings,
        store=search_services.store,
        embedder=embedder,
        count_tokens=load_token_counter(settings),
        courses=courses,
        llm_client=client,
    )
    return ApiState(
        settings=settings,
        jwt_secret=jwt_secret,
        ask_services=ask_services,
        history=ChatHistory(settings),
        ingest_tools=ingest_tools,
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
    return error_response(*failure_reply(error))


def create_app(state: ApiState | None = None) -> FastAPI:
    app = FastAPI(title="College IDP", lifespan=lifespan)
    if state is not None:
        app.state.api = state
    app.include_router(router)
    app.include_router(admin_router)
    app.add_exception_handler(AuthError, handle_auth_error)
    app.add_exception_handler(AccessDeniedError, handle_access_denied)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(IdpError, handle_idp_error)
    return app


app = create_app()
