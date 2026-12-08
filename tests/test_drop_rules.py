import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCANNED_FOLDERS = ["src", "tests", "eval"]
DROPPED_MODULES = ("src.rules", "src.data.calc")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


def is_dropped(module: str) -> bool:
    return any(module == name or module.startswith(f"{name}.") for name in DROPPED_MODULES)


def test_no_import_of_dropped_rules_engine() -> None:
    offenders = {
        str(path.relative_to(PROJECT_ROOT)): sorted(filter(is_dropped, imported_modules(path)))
        for folder in SCANNED_FOLDERS
        for path in (PROJECT_ROOT / folder).rglob("*.py")
    }
    assert {path: found for path, found in offenders.items() if found} == {}


def test_dropped_files_are_gone() -> None:
    assert not (PROJECT_ROOT / "src" / "rules").exists()
    assert not (PROJECT_ROOT / "src" / "data" / "calc.py").exists()


def test_schema_has_no_rules_table() -> None:
    schema = (PROJECT_ROOT / "src" / "data" / "schema.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS rules" not in schema
