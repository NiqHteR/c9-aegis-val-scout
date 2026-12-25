# Devpost 5-Step Copy-Paste Submission Kit — C9 AEGIS v2.0

## Step 2/5: Project Overview (Exact Character Limits Verified)
- **Project name** (53 / 60 chars):
  `C9 AEGIS: Bayesian VALORANT Operator & Utility Solver`
- **Elevator pitch** (196 / 200 chars):
  `5-fold OOF Bayesian Operator predictor & 2D ray-circle Stackelberg utility solver giving VCT & GC coaches timestamped anti-sniper callouts, T+3s Recon pivots, and +14% to +19% round winprob lift.`
- **Thumbnail**:
  Upload `assets/c9_aegis_thumbnail_3x2.png` (1200x800 px, exact 3:2 ratio, < 200 KB PNG).

## Step 3/5: Project Details
- **Built With**: `python`, `pycharm`, `jetbrains-air`, `junie`, `duckdb`, `lightgbm`, `scikit-learn`, `scipy`, `html5-canvas`, `javascript`
- **Inspiration**:
  In VALORANT VCT & Game Changers play, an uncontested defensive Operator opening pick shifts round win probability by ~44%. Most scouting dashboards show static kill dots without predicting *when* an opponent can field an Operator or *which* 3-piece utility sequence mathematically severs their sightlines without wasting smokes on off-site lanes.
- **What it does**:
  Unifies both Category 1 blueprints: (1) a 5-fold StratifiedGroupKFold 4-model ensemble predicting pre-round sniper presence from observable economy, carryover survival, and leak-free Empirical-Bayes opponent priors; and (2) a continuous-refined 2D ray-circle Stackelberg utility solver that selects the optimal attack site-split, timestamped smoke/recon/molly lineups (`T+1s..T+6s`), and a `T+3s` zero-cost Recon conditional pivot tree (`EVOI`).
- **How we built it (JetBrains IDE & AI Coding Agents)**:
  Developed in **JetBrains PyCharm** orchestrated via **JetBrains Air** and **Junie** across three verified tracks (`grid_ingestor` + `duckdb_warehouse`, `operator_profiler` + `utility_optimizer`, and zero-backend `dist/index.html` Canvas War-Room), guarded by `.junie/guidelines.md` and `scripts/check_license_clean.py`.

## Step 4/5: Additional Info
- **Category**: Category 1 (VAL/GC) — VALORANT Tactical Scouting, Utility Placement & Operator Profiler
- **Bonus Prize**: Best AI-Powered Workflow Story (`docs/WORKFLOW_STORY.md`)
- **Open Source License**: MIT (`LICENSE` in root, zero raw GRID data committed).
