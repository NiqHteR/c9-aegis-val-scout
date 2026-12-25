# Bonus Award Case Study: Best AI-Powered Workflow Story
## Multi-Agent Engineering of C9 AEGIS in JetBrains PyCharm, JetBrains Air & Junie

### 1. Problem Decomposition Across Three Parallel JetBrains Air Worktrees
Building an esports tactical engine that bridges calibrated machine learning, computational geometry, multi-round economy lookahead, and server-room coaching UX under strict tournament-data licensing constraints required disciplined agent orchestration. Inside **JetBrains PyCharm**, we orchestrated **JetBrains Air** and **Junie** governed by `.junie/guidelines.md` across three isolated worktrees:

1. **Telemetry Ingestion & In-Memory DuckDB Track (`grid_ingestor.py`, `duckdb_warehouse.py`, `check_license_clean.py`)**
   - Junie implemented dual-mode telemetry parsing supporting official `stl-hackathon-2026-grid-starter` nested `.jsonl.zst` envelopes (`meta/games.csv` filtered to `session_valid == "True"`) alongside a deterministic 1,800-round VCT & Game Changers benchmark (`SEED=2026`).
   - Analytical SQL rollups execute in `:memory:` DuckDB (with `sqlite3` fallback) so zero `.duckdb` or `.zst` artifacts touch tracked git paths.

2. **Nested 5-Fold OOF Operator & Markov-Stackelberg Geometry Track (`operator_profiler.py`, `utility_optimizer.py`)**
   - Guided by `.junie/guidelines.md`, Junie built a 4-family Affordability-Gated ensemble (`HistGradientBoosting`, `LightGBM`/`GradientBoosting`, `Strong-L2 Logistic`, and `Regularized MLP`) blended in dual probability + log-odds space via nested `SLSQP` with 1,000x series-clustered bootstrap 95% confidence intervals.
   - When V1 logs revealed sightline denial dilution (`64.5%` on Ascent GC and `74.3%` on Haven VCT) when stretching 3 utilities across 4 distant lanes, we directed Junie in JetBrains Air to formulate a **Stackelberg Attack-Execute Vector Solver** with **Bounded 2D Nelder-Mead Coordinate Polish** (`||delta_xy||_2 <= 3.8`), **`T+3s` Zero-Cost Initiator Recon EVOI**, and **Two-Round Markov Economy Cliff Conservation** around the `3,900 cr` next-round rifle threshold.

3. **Zero-Backend Live What-If War-Room & GitHub Pages Track (`counter_strat.py`, `dist/index.html`, `docs/index.html`)**
   - Side-by-side diff inspection in JetBrains Air verified client-side JavaScript surrogate calibration against Python OOF posteriors, enabling live 60-FPS What-If sliders (Opponent Credits, Saved-Op Carryover, Loss Streak, Utility Budget Cap) and 1-click printable coach sheets with zero backend or API keys.

### 2. Concrete Human-in-the-Loop Corrections During Diff Review
- **Eliminating Mid-Round & Meta-Level Leakage**: We rejected post-buy round damage features and upgraded ensemble weight fitting to strict nested out-of-fold `SLSQP` so validation folds never see their own meta-weights.
- **Finite-Segment vs Infinite-Line Projection**: Unit test `test_07_finite_segment_smoke_geometry` caught an infinite-line projection bug where a smoke behind a defender sniper anchor could falsely register forward choke occlusion.
- **Collinear Degree-2 Expansion Pruning**: Replacing unconstrained degree-2 polynomial expansion with structural affordability-regime interactions (`can_afford_any * feature`) improved 5-fold OOF Brier error from `0.04687` down to `0.04585` and ROC-AUC to `0.98173`.
