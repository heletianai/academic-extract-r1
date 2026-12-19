#!/usr/bin/env python3
"""Zero-dependency Python AST simplicity & decoupling gate."""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

_NESTING_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)


def _count_code_lines(source: str) -> tuple[int, int]:
    lines = source.splitlines()
    code = 0
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#"):
            code += 1
    return code, len(lines)


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        next_depth = depth + (1 if isinstance(child, _NESTING_NODES) else 0)
        best = max(best, _max_nesting(child, next_depth))
    return best


def _top_level_imports(tree: ast.AST) -> list[str]:
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module.split(".")[0])
    return mods


def check_simplicity(
    *,
    src_dir: Path,
    core_dir: Path | None,
    max_total_loc: int,
    max_core_loc: int,
    max_file_loc: int,
    max_func_loc: int,
    max_nesting: int,
    forbid_imports: set[str],
) -> dict:
    py_files = sorted(p for p in src_dir.rglob("*.py") if "__pycache__" not in p.parts)
    by_dir: dict[str, int] = {}
    total_code = 0
    total_raw = 0
    core_code = 0
    violations: list[str] = []
    core_resolved = core_dir.resolve() if core_dir else None

    for path in py_files:
        source = path.read_text(encoding="utf-8")
        code_loc, raw_loc = _count_code_lines(source)
        total_code += code_loc
        total_raw += raw_loc
        rel = path.relative_to(src_dir)
        group = str(rel.parent) if str(rel.parent) != "." else "."
        by_dir[group] = by_dir.get(group, 0) + code_loc

        if core_resolved and core_resolved in path.resolve().parents:
            core_code += code_loc
        if code_loc > max_file_loc:
            violations.append(f"file_loc:{path}:{code_loc}>{max_file_loc}")

        tree = ast.parse(source, filename=str(path))
        bad_imps = sorted({m for m in _top_level_imports(tree) if m in forbid_imports})
        if bad_imps:
            violations.append(f"forbidden_import:{path}:{','.join(bad_imps)}")

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_ln = getattr(node, "end_lineno", node.lineno)
                fn_loc = end_ln - node.lineno + 1
                if fn_loc > max_func_loc:
                    violations.append(f"func_loc:{path}:{node.name}:{fn_loc}>{max_func_loc}")
                nest = _max_nesting(node)
                if nest > max_nesting:
                    violations.append(f"nesting:{path}:{node.name}:{nest}>{max_nesting}")

    if total_code > max_total_loc:
        violations.append(f"total_loc:{total_code}>{max_total_loc}")
    if core_dir and core_code > max_core_loc:
        violations.append(f"core_loc:{core_dir}:{core_code}>{max_core_loc}")

    return {
        "passed": not violations,
        "total_code_loc": total_code,
        "total_raw_loc": total_raw,
        "core_dir": str(core_dir) if core_dir else None,
        "core_code_loc": core_code if core_dir else None,
        "by_dir_code_loc": dict(sorted(by_dir.items())),
        "violations": violations,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Python source simplicity and import boundaries.")
    ap.add_argument("--src-dir", default="src")
    ap.add_argument("--core-dir", default="src/serving")
    ap.add_argument("--max-total-loc", type=int, default=4600)
    ap.add_argument("--max-core-loc", type=int, default=1300)
    ap.add_argument("--max-file-loc", type=int, default=500)
    ap.add_argument("--max-func-loc", type=int, default=320)
    ap.add_argument("--max-nesting", type=int, default=8)
    ap.add_argument("--forbid-imports", default="mcp,opentelemetry")
    args = ap.parse_args()

    forbid = {x.strip() for x in args.forbid_imports.split(",") if x.strip()}
    report = check_simplicity(
        src_dir=Path(args.src_dir),
        core_dir=Path(args.core_dir) if args.core_dir else None,
        max_total_loc=args.max_total_loc,
        max_core_loc=args.max_core_loc,
        max_file_loc=args.max_file_loc,
        max_func_loc=args.max_func_loc,
        max_nesting=args.max_nesting,
        forbid_imports=forbid,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
