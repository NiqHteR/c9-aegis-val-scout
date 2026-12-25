# Bonus Award Case Study: Best AI-Powered Workflow Story
## Multi-Agent Engineering of C9 AEGIS in JetBrains PyCharm, JetBrains Air & Junie

### 1. Problem Decomposition Across Three Parallel JetBrains Air Worktrees
Building an esports tactical engine that bridges calibrated machine learning, conformal risk sets, computational geometry, Quantal-Response game theory, and server-room coaching UX under tournament-data licensing constraints required disciplined agent orchestration. Inside **JetBrains PyCharm**, we orchestrated **JetBrains Air** and **Junie** governed by `.junie/guidelines.md` across three isolated worktrees:

1. **Telemetry Ingestion & In-Memory DuckDB Track (`grid_ingestor.py`, `duckdb_warehouse.py`, `check_license_clean.py`)**
   - Junie implemented dual-mode telemetry parsing supporting official `stl-hackathon-2026-grid-starter` nested `.jsonl.zst` envelopes (`meta/games.csv` filtered to `session_valid == "True"`) alongside a deterministic 1,800-round VCT & Game Changers benchmark (`SEED=2026`).
   - Analytical SQL rollups execute in `:memory:` DuckDB (with `sqlite3` fallback) so no `.duckdb` or `.zst` match feeds touch tracked git paths.

2. **Nested 5-Fold OOF Operator, Mondrian Conformal & QRE-Stackelberg Track (`operator_profiler.py`, `utility_optimizer.py`)**
   - Guided by `.junie/guidelines.md`, Junie built a 4-family Affordability-Gated ensemble (`Monotonic HistGradientBoosting`, `LightGBM`/`GradientBoosting`, `MultiplicativeHeroDropLogistic`, and version-proof `OrthantSparseL1Logistic`) blended in dual probability + log-odds space via nested `SLSQP` with 1,000x series-clustered bootstrap 95% confidence intervals and 4-regime **Series-Cluster-Adjusted Mondrian Split-Conformal** decision sets (`alpha = 0.10`).
   - When V1 logs revealed sightline denial dilution (`64.5%` on Ascent GC and `74.3%` on Haven VCT) when stretching 3 utilities across 4 distant lanes, we directed Junie in JetBrains Air to formulate a **Stackelberg Attack-Execute Vector Solver** with **Bounded 2D Nelder-Mead Coordinate Polish** (`||delta_xy||_2 <= 3.8`), **Quantal-Response Equilibrium (`lambda`-QRE) Adaptive Sniper Shift**, **`T+3s` Zero-Cost Initiator Recon EVOI**, and **Two-Round Markov Economy Cliff Conservation** around the `3,900 cr` next-round rifle threshold.

3. **Zero-Backend Live 5-Slider What-If War-Room & GitHub Pages Track (`counter_strat.py`, `dist/index.html`, `docs/index.html`)**
   - Side-by-side diff inspection in JetBrains Air verified client-side JavaScript surrogate distillation (`0.00854` OOF MAE) against Python posteriors, enabling live 60-FPS What-If sliders (Opponent Credits, Saved-Op Carryover, Loss Streak, C9 Reserve Bank, and Opponent QRE Adaptation `lambda`), 1-click IGL JSON export, and 1-page printable coach sheets with no backend or API keys.

### 2. Concrete Human-in-the-Loop Corrections During Diff Review
- **Eliminating Mid-Round & Meta-Level Leakage**: We rejected post-buy round damage features and upgraded ensemble weight fitting to strict nested out-of-fold `SLSQP` so validation folds do not see their own meta-weights.
- **Finite-Segment vs Infinite-Line Projection**: Unit test `test_07_finite_segment_smoke_geometry` caught an infinite-line projection bug where a smoke behind a defender sniper anchor could falsely register forward choke occlusion.
- **Scikit-Learn 1.8+ API Future-Proofing & Multiplicative Hero-Drop**: When `LogisticRegression(penalty=...)` hit deprecation removal on Python 3.12 / scikit-learn 1.8+, we replaced solver-specific flags with smooth orthant `L-BFGS-B` analytical-gradient estimators (`OrthantSparseL1Logistic` and `MultiplicativeHeroDropLogistic`), reaching `ROC-AUC = 0.98175` (`95% CI [0.97649, 0.98592]`), `Brier = 0.04562`, `ECE = 0.01036`, and `97.11%` empirical 4-regime cluster-adjusted Mondrian conformal coverage across 26 automated unit tests.
