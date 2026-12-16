"""
metrics_audit/measure_coverage.py
---------------------------------
Measures line execution coverage of the 92-test offline pytest suite
across production modules using Python's built-in `trace` module and AST
statement-line extraction (since pytest-cov/coverage is not in requirements.txt).
"""

import ast
import json
import sys
import trace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def get_executable_lines(py_path: Path) -> set[int]:
    source = py_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(py_path))
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            # Exclude bare module/class/function docstrings
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            lines.add(node.lineno)
    return lines


def main():
    prod_dirs = {"agents", "pipeline", "retrieval", "storage"}
    prod_files = [
        p.resolve()
        for p in ROOT.rglob("*.py")
        if p.is_file()
        and (p.parent == ROOT and p.name in {"app.py", "config.py"} or (p.parts[len(ROOT.parts)] in prod_dirs))
        and p.name != "__init__.py"
    ]

    tracer = trace.Trace(count=1, trace=0)
    exit_code = tracer.runfunc(pytest.main, ["-q"])
    results = tracer.results()

    executed_by_file: dict[Path, set[int]] = {}
    for (filename, lineno), count in results.counts.items():
        if count > 0:
            p = Path(filename).resolve()
            executed_by_file.setdefault(p, set()).add(lineno)

    per_file = []
    total_exec = 0
    total_hit = 0
    for py_path in sorted(prod_files):
        stmt_lines = get_executable_lines(py_path)
        hit_lines = executed_by_file.get(py_path, set()) & stmt_lines
        total_exec += len(stmt_lines)
        total_hit += len(hit_lines)
        pct = round((len(hit_lines) / len(stmt_lines) * 100.0), 1) if stmt_lines else 100.0
        per_file.append({
            "file": str(py_path.relative_to(ROOT)).replace("\\", "/"),
            "statement_lines": len(stmt_lines),
            "executed_lines": len(hit_lines),
            "coverage_pct": pct,
        })

    report = {
        "pytest_exit_code": int(exit_code),
        "total_statement_lines": total_exec,
        "total_executed_lines": total_hit,
        "overall_statement_coverage_pct": round((total_hit / total_exec * 100.0), 2) if total_exec else 0.0,
        "per_file": per_file,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
