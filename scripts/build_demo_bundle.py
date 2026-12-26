#!/usr/bin/env python3
"""CLI entrypoint v6.5.1: prioritizes 100% Authentic Official GRID Tournament Telemetry when Op rounds are present, with Hybrid/Synthetic fallback."""
from __future__ import annotations
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from aegis_scout.counter_strat import build_full_scouting_payload, export_interactive_war_room_html
from aegis_scout.grid_ingestor import generate_synthetic_pro_benchmark, ingest_grid_directory
from aegis_scout.operator_profiler import BayesianOperatorProfiler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-dir", default=os.environ.get("STL_DATA_DIR", ""))
    ap.add_argument("--demo-synthetic", action="store_true")
    ap.add_argument("--export-html", default="dist/index.html")
    ap.add_argument("--export-json", default="dist/scouting_report_v6.json")
    args = ap.parse_args()

    records = []
    meta = {}
    if args.grid_dir and Path(args.grid_dir).is_dir() and not args.demo_synthetic:
        grid_recs, grid_meta = ingest_grid_directory(Path(args.grid_dir), max_files=160)
        n_g_rounds = len(grid_recs)
        n_g_series = int(grid_meta.get("distinct_grid_series", 0))
        n_g_op = int(grid_meta.get("grid_operator_rounds", 0))

        if n_g_rounds >= 500 and n_g_series >= 12 and n_g_op >= 25:
            # 100% Authentic Official GRID Tournament Telemetry (zero synthetic rows mixed in!)
            records = grid_recs
            meta = {
                **grid_meta,
                "mode": "OFFICIAL_GRID_TOURNAMENT_TELEMETRY_100PCT",
                "official_grid_rounds": n_g_rounds,
                "total_combined_rounds": n_g_rounds,
                "total_combined_series": n_g_series,
            }
        elif n_g_rounds > 0 and n_g_op > 0:
            syn_recs, syn_meta = generate_synthetic_pro_benchmark(n_series=75, seed=2026)
            records = list(grid_recs) + list(syn_recs)
            meta = {
                **syn_meta,
                **grid_meta,
                "mode": "OFFICIAL_GRID_STARTER_HYBRID_TELEMETRY",
                "official_grid_rounds": n_g_rounds,
                "total_combined_rounds": len(records),
                "total_combined_series": len({r.series_id for r in records}),
            }
        else:
            # Never mix unlabeled (0-Op) GRID events with labeled synthetic data (prevents domain-shift shortcut!)
            records, syn_meta = generate_synthetic_pro_benchmark(n_series=75, seed=2026)
            meta = {**grid_meta, **syn_meta, "official_grid_rounds": 0, "total_combined_rounds": len(records), "total_combined_series": 75}

    if len(records) < 50:
        records, meta = generate_synthetic_pro_benchmark(n_series=75, seed=2026)

    profiler = BayesianOperatorProfiler(random_state=2026)
    oof = profiler.fit_and_validate_oof(records)
    payload = build_full_scouting_payload(records, profiler, meta)

    out_html = REPO_ROOT / args.export_html
    out_json = REPO_ROOT / args.export_json
    export_interactive_war_room_html(payload, out_html)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    docs_html = REPO_ROOT / "docs" / "index.html"
    docs_html.parent.mkdir(parents=True, exist_ok=True)
    if not (docs_html.exists() and os.path.samefile(out_html, docs_html)): shutil.copy2(out_html, docs_html)
    (REPO_ROOT / "docs" / ".nojekyll").write_text("", encoding="utf-8")
    (out_html.parent / ".nojekyll").write_text("", encoding="utf-8")

    print(
        f"[AEGIS v6.5.1 ENGINE READY] Mode={meta.get('mode')} | Rounds={oof.n_rounds} "
        f"(OfficialGRID={meta.get('official_grid_rounds', 0)}, GridOp={meta.get('grid_operator_rounds', 0)}) | "
        f"Nested 5-Fold OOF AUC={oof.oof_roc_auc:.5f} CI95={oof.auc_ci95} | Brier={oof.oof_brier:.5f} CI95={oof.brier_ci95} | "
        f"LogLoss={oof.oof_logloss:.5f} | ECE={oof.oof_ece:.5f}"
    )


if __name__ == "__main__":
    main()
