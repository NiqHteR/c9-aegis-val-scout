#!/usr/bin/env python3
"""Verifies MIT LICENSE, JetBrains evidence folders, and ZERO raw GRID match file leakage."""
from __future__ import annotations
import sys
from pathlib import Path

FORBIDDEN_EXTS = {".zst", ".jsonl", ".duckdb", ".parquet", ".sqlite", ".db", ".mp4", ".mov", ".avi", ".wav"}
FORBIDDEN_NAMES = {"series.csv", "games.csv"}
REQUIRED_PATHS = [
    "LICENSE",
    ".gitignore",
    ".idea/c9_aegis_val_scout.iml",
    ".junie/guidelines.md",
    ".air/agent_workflow.yaml",
    "docs/WORKFLOW_STORY.md",
]


def run_audit(repo_root: Path) -> dict:
    missing = [p for p in REQUIRED_PATHS if not (repo_root / p).exists()]
    leaked = []
    for p in repo_root.rglob("*"):
        if any(part in {"data_local", "__pycache__", ".git"} for part in p.parts):
            continue
        if p.is_file():
            if p.suffix.lower() in FORBIDDEN_EXTS or p.name in FORBIDDEN_NAMES or p.name.startswith("events_"):
                leaked.append(str(p.relative_to(repo_root)))
    ok = (len(missing) == 0) and (len(leaked) == 0)
    return {"passed": ok, "missing_required": missing, "leaked_grid_files": leaked}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res = run_audit(root)
    print(f"[COMPLIANCE AUDIT] passed={res['passed']} | missing={res['missing_required']} | leaked={res['leaked_grid_files']}")
    sys.exit(0 if res["passed"] else 1)
