# C9 AEGIS v6.1 — Spatio-Temporal Bayesian VALORANT Operator Profiler, Mondrian Conformal Risk & QRE-Stackelberg Utility War-Room

[![CI: 26 Tests & Zero-GRID-Leak Audit](https://github.com/NiqHteR/c9-aegis-val-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/NiqHteR/c9-aegis-val-scout/actions/workflows/ci.yml)
[![Live War-Room Simulator](https://img.shields.io/badge/Live_War--Room-60_FPS_Zero--Login_HTML5-00aeef?style=flat&logo=googlechrome&logoColor=white)](https://niqhter.github.io/c9-aegis-val-scout/)
[![License: MIT](https://img.shields.io/badge/License-MIT_Zero--GRID--Leak-22c55e.svg)](LICENSE)
[![JetBrains Air + Junie](https://img.shields.io/badge/Engineered_With-PyCharm_%2B_JetBrains_Air_%2B_Junie-facc15)](docs/WORKFLOW_STORY.md)

Built for **Cloud9 x JetBrains: Sky's The Limit Hackathon 2026**
- **Primary Track:** **Category 1 (VAL / Game Changers)** — *VALORANT Tactical Scouting, Utility Placement & Operator Profiler*
- **Bonus Track:** **Best AI-Powered Workflow Story** ([`docs/WORKFLOW_STORY.md`](docs/WORKFLOW_STORY.md), [`.idea/`](.idea/), [`.junie/guidelines.md`](.junie/guidelines.md), [`.air/agent_workflow.yaml`](.air/agent_workflow.yaml))
- **Live Interactive 5-Slider War-Room (Zero Login / Zero Backend):** **[https://niqhter.github.io/c9-aegis-val-scout/](https://niqhter.github.io/c9-aegis-val-scout/)**

---

## 1. Executive Summary — What Problem Does C9 AEGIS Solve?

In professional **VALORANT (VCT & Game Changers)**, an uncontested defender **Operator (4,700 credits)** converts opening picks at **34%–41%** across long corridors, shifting round win probability by over **+26%**. Yet coaches and IGLs face three recurring buy-phase bottlenecks during a 30-second freeze-time window:
1. **Uncalibrated Pre-Round Sniper Reads:** Point heuristics miss glass-cannon buys (`4,700–5,699 cr`), carryover saved Operators, and teammate hero-drops, while lacking statistical confidence sets on borderline force rounds.
2. **Multi-Lane Utility Dilution & Adaptive Snipers:** Stretching 3 attacker smokes/mollies across all 4 map corridors dilutes sightline occlusion (`64.5%` on Ascent, `74.3%` on Haven) and ignores how rational snipers shift holds toward unoccluded lanes.
3. **Myopic Next-Round Economy Cliffs:** Overspending optional `200 cr` utility when attacker reserves are tight can drop next-round loss bank below VALORANT's **`3,900 cr` rifle + heavy-shield full-buy cliff**.

**C9 AEGIS** unifies **Nested Out-of-Fold Bayesian/Conformal ML**, **2D Computational Geometry**, **Quantal-Response Equilibrium ($\lambda$-QRE) Stackelberg Game Theory**, and **In-Memory DuckDB SQL Analytics** into a zero-backend **60-FPS Buy-Phase War-Room**.

![C9 AEGIS War-Room & Stackelberg Ascent Split](assets/gallery/01_WarRoom_Stackelberg_Ascent_3x2.png)

---

## 2. Mathematical & Game-Theoretic Architecture

### A. Nested 5-Fold Dual-Space Operator Ensemble & Mondrian Conformal Risk Sets (`operator_profiler.py`)
- **Leak-Free Fold Priors:** `FoldEmpiricalBayesEncoder` computes leave-one-out Empirical-Bayes team, side, and map sniper priors strictly inside each `StratifiedGroupKFold(n_splits=5)` fold grouped by `series_id`.
- **4-Family Monotonic & Orthant-Sparse Learners:** Blends `Monotonic HistGradientBoostingClassifier`, `LightGBM` (or `GradientBoosting` fallback), joint-MLE `MultiplicativeHeroDropLogistic` ($P(	ext{Op}|x) = 
ho^{1-a} \sigma(w^	op x + b)$), and version-proof `OrthantSparseL1Logistic` ($w = u - v,\; u,v \ge 0$ via analytical-gradient `L-BFGS-B`).
- **Strict Nested Dual-Space SLSQP Meta-Blender:** Fits probability + log-odds simplex weights strictly on the out-of-target 4 folds, paired with **4-regime Series-Cluster-Adjusted Mondrian Split-Conformal prediction sets** (`Eco_HeroDrop`, `GlassCannon_4700_5699`, `FullArmor_5700_Plus`, `Saved_Carryover` at $lpha = 0.10$) and client-side JS surrogate distillation (`0.00854` OOF MAE).

![Nested 5-Fold OOF Calibration & In-Memory DuckDB Rollup](assets/gallery/02_OOF_Calibration_and_DuckDB_3x2.png)

### B. 2D Ray-Circle Occlusion, $\lambda$-QRE Sniper Adaptation & Markov Cliff Solver (`utility_optimizer.py`)
- **Finite-Segment 2D LoS & Nelder-Mead Coordinate Refinement:** Projects utility centers onto finite sniper rays $[	ext{anchor} 	o 	ext{choke}]$ (`segment_circle_occlusion_score`) and polishes $(x^*, y^*)$ within $\|\Delta xy\|_2 \le 3.8$ units.
- **Stackelberg Site-Split + Quantal-Response ($\lambda$-QRE) Best-Response:** Commits utility to a coordinated 2-to-3 lane execute split (bypassing off-site sniper mass), models adaptive sniper repositioning $q_c(U;\lambda) \propto \pi_c \exp(\lambda \mu_c (1 - D_c(U)))$, evaluates **`T+3s` zero-cost Initiator Recon EVOI**, verifies utility landing prior to the opponent's **`P20` early-peek contact window**, and penalizes crossing below the **`3,900 cr` next-round rifle cliff**.

![Multi-Map Stackelberg Ablation & JetBrains Air/Junie Workflow](assets/gallery/03_MultiMap_Ablation_JetBrains_Air_Junie_3x2.png)

---

## 3. Verified Benchmark Metrics (`N = 1,800` Rounds, `75` Series, `SEED = 2026`)

*Note: Evaluated on the deterministic 1,800-round VCT & Game Changers synthetic pro benchmark (`SEED=2026`); metrics on external live tournament feeds may vary.*

| Evaluation Dimension | Metric / Test | Verified Result |
| :--- | :--- | :--- |
| **Operator Buy Discrimination** | Nested 5-Fold `StratifiedGroupKFold` ROC-AUC | **`0.98175`** (`95% Bootstrap CI [0.97649, 0.98592]`) |
| **Probability Calibration** | Nested OOF Brier / LogLoss / 10-Bin ECE | **Brier `0.04562`** / **LogLoss `0.15181`** / **ECE `0.01036`** |
| **Conformal Risk Guarantee** | 4-Regime Cluster-Adjusted Mondrian Split-Conformal (`alpha=0.10`) | **`97.11%` Empirical Coverage** (`90.94%` Singleton Certainty; all 4 regimes >= 91.6%) |
| **Browser What-If Fidelity** | Client-Side JS Surrogate vs Full 4-Model Ensemble | **`0.00854` OOF MAE** (60-FPS Zero-Backend Parity) |
| **Multi-Site Sightline Denial** | Stackelberg + 2D Nelder-Mead Active Split Denial | **`92.0% – 94.0%`** across Ascent, Haven, Lotus, Bind & Sunset |
| **Automated Verification** | Unit, Game-Theory & MIT Zero-GRID-Leak Tests | **`26 / 26` Passing (`OK`)** + `check_license_clean.py` `passed=True` |

---

## 4. Quick Start (Official GRID Starter Data & Offline Synthetic Benchmark)

```bash
# 1. Install dependencies (Python 3.10 - 3.12+)
pip install -e ".[grid,dev]"

# 2. Verify MIT Zero-GRID-Leak compliance & run all 26 unit tests
python scripts/check_license_clean.py
PYTHONPATH=src python -m unittest discover -s tests -v

# 3A. Build interactive War-Room bundle on deterministic 1,800-round VCT/GC benchmark
python scripts/build_demo_bundle.py --demo-synthetic

# 3B. Or point directly to local official GRID starter feed (.jsonl.zst + meta/games.csv)
STL_DATA_DIR=/path/to/stl-hackathon-2026-grid-starter python scripts/build_demo_bundle.py
```

Open `dist/index.html` in any browser (or visit **[https://niqhter.github.io/c9-aegis-val-scout/](https://niqhter.github.io/c9-aegis-val-scout/)**) to use the 5 live buy-phase What-If sliders, export IGL JSON strat payloads, or print 1-page server-room coach cards.

---

## 5. Repository Structure & JetBrains AI Workflow Evidence

```text
c9_aegis_val_scout/
├── .air/agent_workflow.yaml          # JetBrains Air 3-worktree parallel agent orchestration config
├── .idea/                            # JetBrains PyCharm Professional project metadata
├── .junie/guidelines.md              # Junie coding agent mathematical & zero-leak guardrails
├── .github/workflows/ci.yml          # Automated 26-test & MIT compliance GitHub Actions CI
├── assets/gallery/                   # 3x2 (1200x800) Devpost & README analytical figures
├── dist/ & docs/index.html           # Zero-backend 60-FPS Interactive Buy-Phase War-Room Simulator
├── docs/WORKFLOW_STORY.md            # Bonus Award Case Study: JetBrains Air + Junie engineering story
├── scripts/
│   ├── build_demo_bundle.py          # Dual-mode CLI builder (Official GRID STL_DATA_DIR + Synthetic)
│   └── check_license_clean.py        # Automated MIT & Zero-GRID-Leak compliance auditor
├── src/aegis_scout/
│   ├── map_geometry.py               # Ascent, Haven, Lotus, Bind & Sunset corridors, lineups & splits
│   ├── grid_ingestor.py              # Streaming .jsonl.zst GRID parser (session_valid==True) & benchmark
│   ├── duckdb_warehouse.py           # In-memory DuckDB (SQLite fallback) analytical economy rollups
│   ├── operator_profiler.py          # Nested Dual-SLSQP 4-family ensemble & Mondrian Conformal sets
│   ├── utility_optimizer.py          # 2D Nelder-Mead ray-circle LoS, QRE shift & Markov cliff solver
│   └── counter_strat.py              # Server-room briefing generator & 5-slider HTML5 War-Room exporter
└── tests/test_aegis_engine.py        # 26 unit & integration tests
```

---

## 6. License & Esports Data Compliance

Released under the **MIT License** ([`LICENSE`](LICENSE)). Official tournament schema adapters support `stl-hackathon-2026-grid-starter` feeds strictly via external local pointers (`STL_DATA_DIR`); **no raw GRID tournament feeds (`.jsonl.zst`, `games.csv`, `series.csv`, `.duckdb`) are stored or redistributed in this repository**. C9 AEGIS is not endorsed by Riot Games.
