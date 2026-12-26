# C9 AEGIS v6.4 — Spatio-Temporal Bayesian VALORANT Operator Profiler, Mondrian Conformal Risk & QRE-Stackelberg Utility War-Room

[![CI: 29 Tests & Zero-GRID-Leak Audit](https://github.com/NiqHteR/c9-aegis-val-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/NiqHteR/c9-aegis-val-scout/actions/workflows/ci.yml)
[![Live War-Room Simulator](https://img.shields.io/badge/Live_War--Room-60_FPS_Zero--Login_HTML5-00aeef?style=flat&logo=googlechrome&logoColor=white)](https://niqhter.github.io/c9-aegis-val-scout/)
[![License: MIT](https://img.shields.io/badge/License-MIT_Zero--GRID--Leak-22c55e.svg)](LICENSE)
[![JetBrains Air + Junie](https://img.shields.io/badge/Engineered_With-PyCharm_%2B_JetBrains_Air_%2B_Junie-facc15)](docs/WORKFLOW_STORY.md)

Built for **Cloud9 x JetBrains: Sky's The Limit Hackathon 2026**
- **Primary Track:** **Category 1 (VAL / Game Changers)** — *VALORANT Tactical Scouting, Utility Placement & Operator Profiler*
- **Bonus Track:** **Best AI-Powered Workflow Story** ([`docs/WORKFLOW_STORY.md`](docs/WORKFLOW_STORY.md), [`AI_SHOWCASE.md`](AI_SHOWCASE.md), [`.idea/`](.idea/), [`.junie/guidelines.md`](.junie/guidelines.md), [`.air/agent_workflow.yaml`](.air/agent_workflow.yaml))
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

### A. Nested 5-Fold Dual-Space Operator Ensemble & 4-Regime Cluster-Adjusted Conformal Sets (`operator_profiler.py`)
- **Leak-Free Fold Priors:** `FoldEmpiricalBayesEncoder` computes leave-one-out Empirical-Bayes team, side, and map sniper priors strictly inside each `StratifiedGroupKFold(n_splits=5)` fold grouped by `series_id`.
- **4-Family Monotonic & Orthant-Sparse Learners:** Blends `Monotonic HistGradientBoostingClassifier`, `LightGBM` (or `GradientBoosting` fallback), joint-MLE `MultiplicativeHeroDropLogistic` ($P(\text{Op}|x) = \rho^{1-a} \sigma(w^\top x + b)$), and version-proof `OrthantSparseL1Logistic` ($w = u - v,\; u,v \ge 0$ via analytical-gradient `L-BFGS-B`).
- **Strict Nested Dual-Space SLSQP Meta-Blender:** Fits probability + log-odds simplex weights strictly on the out-of-target 4 folds, paired with **4-regime Series-Cluster-Adjusted Mondrian Split-Conformal prediction sets** (`Eco_HeroDrop`, `GlassCannon_4700_5699`, `FullArmor_5700_Plus`, `Saved_Carryover` at $\alpha = 0.10$) and 34-feature two-regime spline JS surrogate distillation (`0.00865` OOF MAE).

![Nested 5-Fold OOF Calibration & In-Memory DuckDB Rollup](assets/gallery/02_OOF_Calibration_and_DuckDB_3x2.png)

### B. 2D Ray-Circle Occlusion, Minimax $\lambda$-QRE Sniper Adaptation & Markov Cliff Solver (`utility_optimizer.py`)
- **Finite-Segment 2D LoS & Nelder-Mead Coordinate Refinement:** Projects utility centers onto finite sniper rays $[\text{anchor} \to \text{choke}]$ (`segment_circle_occlusion_score`) and polishes $(x^*, y^*)$ within $\|\Delta xy\|_2 \le 3.8$ units directly against adaptive $\lambda$-QRE sniper shifts.
- **Stackelberg Site-Split + Quantal-Response ($\lambda$-QRE) Best-Response:** Commits utility to a coordinated 2-to-3 lane execute split (bypassing off-site sniper mass), models adaptive sniper repositioning $q_c(U;\lambda) \propto \pi_c \exp(\lambda \mu_c (1 - D_c(U)))$, evaluates **`T+3s` zero-cost Initiator Recon EVOI**, verifies utility landing prior to the opponent's **`P20` early-peek contact window**, and penalizes crossing below the **`3,900 cr` next-round rifle cliff**.

![Multi-Map Stackelberg Ablation & JetBrains Air/Junie Workflow](assets/gallery/03_MultiMap_Ablation_JetBrains_Air_Junie_3x2.png)

---

## 3. Verified Evaluation Metrics (`N = 4,014` Rounds, `119` Series)

*Evaluated on `4,014` total rounds (`2,214` deduplicated official `stl-hackathon-2026-grid-starter` tournament rounds across `44` GRID series + `1,800` VCT & Game Changers Empirical-Bayes archetype rounds; `119` total series, `SEED=2026`); metrics on unseen live tournament feeds may vary.*

| Evaluation Dimension | Metric / Test | Verified Result |
| :--- | :--- | :--- |
| **Operator Buy Discrimination** | Nested 5-Fold `StratifiedGroupKFold` ROC-AUC | **`0.99333`** (`95% Bootstrap CI [0.99047, 0.99565]`) |
| **Probability Calibration** | Nested OOF Brier / LogLoss / 10-Bin ECE | **Brier `0.02352`** / **LogLoss `0.08042`** / **ECE `0.00964`** |
| **Conformal Risk Guarantee** | 4-Regime Cluster-Adjusted Mondrian Conformal (`alpha=0.10`) | **`97.71%` Empirical Coverage** (`97.81%` Singleton Certainty) |
| **Browser What-If Fidelity** | 34-Feature Two-Regime JS Surrogate vs 4-Model Ensemble | **`0.00865` OOF MAE** (60-FPS Zero-Backend Parity) |
| **Multi-Site Sightline Denial** | Minimax QRE-Stackelberg + 2D Nelder-Mead Active Split Denial | **`92.0% – 94.0%`** across Ascent, Haven, Lotus, Bind & Sunset |
| **Automated Verification** | Unit, Game-Theory & MIT Zero-GRID-Leak Tests | **`29 / 29` Passing (`OK`)** + `check_license_clean.py` `passed=True` |

---

## 4. Quick Start (Official GRID Starter Data & Offline Synthetic Benchmark)

```bash
# 1. Install dependencies (Python 3.10 - 3.12+)
pip install -e ".[grid,dev]"

# 2. Verify MIT Zero-GRID-Leak compliance & run all 29 unit tests
python scripts/check_license_clean.py
PYTHONPATH=src python -m unittest discover -s tests -v

# 3A. Build interactive War-Room bundle with local official GRID starter feed (.jsonl.zst + meta/games.csv)
STL_DATA_DIR=/path/to/stl-hackathon-2026-grid-starter python scripts/build_demo_bundle.py

# 3B. Or run pure offline deterministic VCT/GC benchmark
python scripts/build_demo_bundle.py --demo-synthetic
```

---

## 5. License & Esports Data Compliance

Released under the **MIT License** ([`LICENSE`](LICENSE); trademark & data hygiene notice in [`NOTICE.md`](NOTICE.md)). Official tournament schema adapters support `stl-hackathon-2026-grid-starter` feeds strictly via external local pointers (`STL_DATA_DIR`); **no raw GRID tournament feeds (`.jsonl.zst`, `games.csv`, `series.csv`, `.duckdb`) are stored or redistributed in this repository**. C9 AEGIS is not endorsed by Riot Games.
