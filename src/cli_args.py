import argparse
import getpass
from collections.abc import Iterator
from pathlib import Path
from typing import get_args

from src.errors import AuthError, IdpError
from src.ingest.classify import DocType

DEFAULT_CONFIG_PATH = Path("config.yaml")
USER_ROLES = ("student", "admin")


def find_pdfs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise IdpError(f"No file or folder at {path}")
    return sorted(item for item in path.iterdir() if item.suffix.lower() == ".pdf")


def check_ingest_flags(args: argparse.Namespace, ingest_path: Path) -> None:
    if ingest_path.is_dir() and args.doc_type is not None:
        raise IdpError("--doc-type overrides one document. Pass a single PDF, not a folder.")
    if not ingest_path.is_dir() and args.reindex:
        raise IdpError("--reindex clears the whole index. Pass the full documents folder.")


def check_user_flags(args: argparse.Namespace) -> None:
    if args.role == "student" and args.student_id is None:
        raise IdpError("A student user needs --student-id.")
    if args.role == "admin" and args.student_id is not None:
        raise IdpError("An admin user takes no --student-id.")


def build_parser() -> argparse.ArgumentParser:
    doc_types = list(get_args(DocType))
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Ingest a PDF or a folder of PDFs")
    ingest.add_argument("path")
    ingest.add_argument("--doc-type", choices=doc_types, help="Override the classifier")
    ingest.add_argument("--reindex", action="store_true", help="Clear the index first")
    search_parser = commands.add_parser("search", help="Search the index")
    search_parser.add_argument("query")
    search_parser.add_argument("--doc-type", choices=doc_types)
    search_parser.add_argument("--course")
    search_parser.add_argument("--module", type=int)
    rules_list = commands.add_parser("rules-list", help="Print the rules table")
    rules_list.add_argument("--course")
    commands.add_parser("eval", help="Run the retrieval eval: Recall@k and MRR")
    ask_parser = commands.add_parser("ask", help="Answer a question; no question starts a chat")
    ask_parser.add_argument("question", nargs="?")
    ask_parser.add_argument("--user", help="Log in as this user for marks questions")
    commands.add_parser("eval-llm", help="Run the router and guard eval on the LLM")
    commands.add_parser("eval-data", help="Run the pass, grade, class and refusal eval")
    seed_parser = commands.add_parser("seed", help="Replace student data from a SQL file")
    seed_parser.add_argument(
        "--sql", type=Path, required=True, help="Load student data from INSERT lines"
    )
    user_parser = commands.add_parser("user", help="Manage login users")
    user_actions = user_parser.add_subparsers(dest="action", required=True)
    add_user = user_actions.add_parser("add", help="Create a user; the password is prompted")
    add_user.add_argument("user_id")
    add_user.add_argument("--role", choices=USER_ROLES, required=True)
    add_user.add_argument("--student-id")
    return parser


def read_questions() -> Iterator[str]:
    while True:
        try:
            question = input("ask> ").strip()
        except EOFError:
            return
        if not question:
            return
        yield question


def read_new_password() -> str:
    password = getpass.getpass("Password: ")
    if not password:
        raise AuthError("Password cannot be empty")
    if getpass.getpass("Repeat password: ") != password:
        raise AuthError("Passwords do not match")
    return password
