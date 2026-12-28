# C9 AEGIS v6.7.1 — Spatio-Temporal Bayesian VALORANT Operator Profiler, Mondrian Conformal Risk & QRE-Stackelberg Utility War-Room

[![CI: 32 Tests & Zero-GRID-Leak Audit](https://github.com/NiqHteR/c9-aegis-val-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/NiqHteR/c9-aegis-val-scout/actions/workflows/ci.yml)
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

**C9 AEGIS** unifies **Nested Out-of-Fold Bayesian/Conformal ML**, **Pre-Buy Cash Conservation & Causal Sniper Memory**, **2D Computational Geometry**, **Quantal-Response Equilibrium ($\lambda$-QRE) Stackelberg Game Theory**, and **In-Memory DuckDB SQL Analytics** into a zero-backend **60-FPS Buy-Phase War-Room**.

![C9 AEGIS War-Room & Stackelberg Ascent Split](assets/gallery/01_WarRoom_Stackelberg_Ascent_3x2.png)

---

## 2. Mathematical & Game-Theoretic Architecture

### A. Pre-Buy Cash Conservation, Causal Sniper Memory & Nested 5-Fold Conformal Ensemble (`grid_ingestor.py`, `operator_profiler.py`)
- **Pre-Buy Cash Conservation & Post-Round Payout Isolation:** Isolates exact freeze-time purchasing budgets (`[800, 9000]` credits) prior to first contact while blocking post-round `+3,000 cr` win payouts (`ended-round` / `won-round`), enforcing `800 cr` / `0`-Op pistol half invariants (`r in {1, 13}`) and `5,000 cr` overtime resets (`r >= 25`), and routing mid-round scavenged Operators strictly into `r + 1` `prev_op_survived` carryover.
- **Leak-Free Conditional Fold Priors & Causal (`1..r-1`) Sniper Identification:** Tracks each team's designated Operator player strictly from completed rounds `1..r-1` + calibrated agent priors (`Chamber`/`Jett` vs rifle entry duelists `Raze`/`Neon`), paired with `FoldEmpiricalBayesEncoder` leave-one-out `(team, side, map, affordability)` priors inside `StratifiedGroupKFold(n_splits=5)` grouped by `series_id`.
- **4-Family Learners & 4-Regime Cluster-Adjusted Conformal Sets:** Blends `Monotonic HistGradientBoostingClassifier`, `LightGBM`, joint-MLE `MultiplicativeHeroDropLogistic` ($P(\text{Op}|x) = \rho^{1-a} \sigma(w^\top x + b)$), and smooth-orthant `OrthantSparseL1Logistic` ($w = u - v,\; u,v \ge 0$ via analytical-gradient `L-BFGS-B`) via nested dual-space `SLSQP`, paired with **4-regime Series-Cluster-Adjusted Mondrian Split-Conformal prediction sets** (`Eco_HeroDrop`, `GlassCannon_4700_5699`, `FullArmor_5700_Plus`, `Saved_Carryover` at $\alpha = 0.10$) and 34-feature four-regime Pseudo-Huber spline JS distillation (`0.02841` OOF MAE).

![Nested 5-Fold OOF Calibration & In-Memory DuckDB Rollup](assets/gallery/02_OOF_Calibration_and_DuckDB_3x2.png)

### B. 2D Ray-Circle Occlusion, Minimax $\lambda$-QRE Sniper Adaptation & Markov Cliff Solver (`utility_optimizer.py`)
- **Finite-Segment 2D LoS & Nelder-Mead Coordinate Refinement:** Projects utility centers onto finite sniper rays $[\text{anchor} \to \text{choke}]$ (`segment_circle_occlusion_score`) and polishes $(x^*, y^*)$ within $\|\Delta xy\|_2 \le 3.8$ units directly against adaptive $\lambda$-QRE sniper shifts.
- **Stackelberg Site-Split + Quantal-Response ($\lambda$-QRE) Best-Response:** Commits utility to a coordinated 2-to-3 lane execute split (bypassing off-site sniper mass), models adaptive sniper repositioning $q_c(U;\lambda) \propto \pi_c \exp(\lambda \mu_c (1 - D_c(U)))$, evaluates **`T+3s` zero-cost Initiator Recon EVOI**, verifies utility landing prior to the opponent's **`P20` early-peek contact window**, and penalizes crossing below the **`3,900 cr` next-round rifle cliff**.

![Multi-Map Stackelberg Ablation & JetBrains Air/Junie Workflow](assets/gallery/03_MultiMap_Ablation_JetBrains_Air_Junie_3x2.png)

---

## 3. Verified Evaluation Metrics (`N = 15,386` Rounds, `160` Series)

*Evaluated on `15,386` authentic official `stl-hackathon-2026-grid-starter` VALORANT tournament team-rounds (`3,275` buy-phase Operator-fielded rounds across `160` official tournament series and `40` distinct rosters; `session_valid == True`); metrics on unseen live tournament series may vary.*

| Evaluation Dimension | Metric / Test | Verified Result |
| :--- | :--- | :--- |
| **Operator Buy Discrimination** | Nested 5-Fold `StratifiedGroupKFold` ROC-AUC | **`0.94536`** (`95% Bootstrap CI [0.93976, 0.95109]`) |
| **Probability Calibration** | Nested OOF Brier / LogLoss / 10-Bin ECE | **Brier `0.06991`** / **LogLoss `0.22552`** / **ECE `0.00990`** |
| **Conformal Risk Guarantee** | 4-Regime Cluster-Adjusted Mondrian Conformal (`alpha=0.10`) | **`94.13%` Empirical Coverage** (`90.09%` Singleton Certainty) |
| **Browser What-If Fidelity** | 34-Feature Four-Regime Pseudo-Huber JS Surrogate vs 4-Model Ensemble | **`0.02841` OOF MAE** (60-FPS Zero-Backend Parity) |
| **Multi-Site Sightline Denial** | Minimax QRE-Stackelberg + 2D Nelder-Mead Active Split Denial | **`92.0% – 94.0%`** across Ascent, Haven, Lotus, Bind & Sunset |
| **Automated Verification** | Unit, Game-Theory & MIT Zero-GRID-Leak Tests | **`32 / 32` Passing (`OK`)** + `check_license_clean.py` `passed=True` |

---

## 4. Quick Start (Official GRID Starter Data & Offline Synthetic Benchmark)

```bash
# 1. Install dependencies (Python 3.10 - 3.12+)
pip install -e ".[grid,dev]"

# 2. Verify MIT Zero-GRID-Leak compliance & run all 32 unit tests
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
