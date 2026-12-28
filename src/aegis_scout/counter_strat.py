"""V6.7.1 Markov-Stackelberg Anti-Strat Coach Briefing & Zero-Backend Interactive What-If Simulator War-Room."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Dict, List

from .duckdb_warehouse import run_analytical_sql_rollups
from .grid_ingestor import RoundTelemetry
from .map_geometry import MAP_SCHEMATICS
from .operator_profiler import BayesianOperatorProfiler
from .utility_optimizer import solve_optimal_utility_package, solve_stackelberg_execute_plan


def build_full_scouting_payload(
    records: List[RoundTelemetry],
    profiler: BayesianOperatorProfiler,
    ingest_meta: Dict[str, object],
) -> Dict[str, object]:
    t_freq = Counter(r.team_name for r in records)
    c9_teams = [t for t in t_freq if "cloud9" in t.lower() or t.lower().startswith("c9")]
    teams = sorted(
        set(c9_teams + [t for t, _ in t_freq.most_common(12)]),
        key=lambda t: (0 if ("cloud9" in t.lower() or t.lower().startswith("c9")) else 1, -t_freq[t], t.lower()),
    )[:12]
    maps = list(MAP_SCHEMATICS.keys())
    matchups: Dict[str, Dict[str, object]] = {}
    sql_summary = run_analytical_sql_rollups(records)
    js_surrogate = profiler.export_client_js_surrogate()

    for team in teams:
        matchups[team] = {}
        for mname in maps:
            prof = profiler.profile_team_on_map(records, team_name=team, map_name=mname, side="DEF")
            pkg_global = solve_optimal_utility_package(
                mname, prof["corridors"], max_utilities=3, budget_credits=650, allow_continuous_refinement=True
            )
            pkg_v1_disc = solve_optimal_utility_package(
                mname, prof["corridors"], max_utilities=3, budget_credits=650, allow_continuous_refinement=False
            )
            pkg_eco = solve_optimal_utility_package(
                mname, prof["corridors"], max_utilities=2, budget_credits=350, allow_continuous_refinement=True
            )

            triggers = {}
            for label, creds, tmean, surv, phase in [
                ("Pistol_800", 800, 800.0, 0, "PISTOL"),
                ("Force_3900_Bonus", 3900, 3750.0, 0, "ECO_FORCE"),
                ("FullBuy_5200_Fresh", 5200, 4800.0, 0, "FULL_BUY"),
                ("Carryover_Op_Survived", 3400, 4400.0, 1, "FULL_BUY"),
            ]:
                probe = RoundTelemetry(
                    series_id="PROBE",
                    game_id="PROBE",
                    round_num=5,
                    map_name=mname,
                    team_name=team,
                    tier="VCT",
                    side="DEF",
                    round_phase=phase,
                    sniper_credits=creds,
                    team_mean_credits=tmean,
                    loss_streak=0,
                    prev_op_survived=surv,
                    ult_orb_delta=0,
                    score_diff=0,
                    sniper_agent_aggro=0.72,
                    operator_fielded=0,
                    hold_corridor_id=prof["corridors"][0]["corridor_id"],
                    hold_x=50.0,
                    hold_y=25.0,
                    hold_angle_deg=90.0,
                    first_contact_sec=12.0,
                    opening_kill_by_op=0,
                )
                triggers[label] = round(profiler.predict_round_threat(probe), 4)

            stackelberg = solve_stackelberg_execute_plan(
                map_name=mname,
                corridor_profiles=prof["corridors"],
                full_buy_op_prob=triggers["FullBuy_5200_Fresh"],
                budget_credits=650,
                attacker_reserve_credits=650,
            )
            stackelberg_tight_cliff = solve_stackelberg_execute_plan(
                map_name=mname,
                corridor_profiles=prof["corridors"],
                full_buy_op_prob=triggers["FullBuy_5200_Fresh"],
                budget_credits=650,
                attacker_reserve_credits=400,
            )
            rec_exec = stackelberg["recommended_execute"]
            rec_pkg = rec_exec["package"]
            callouts = [
                f"{step['timestamp']} {step['name']} ({step['agent_archetype']})"
                for step in rec_pkg["execution_timeline"]
            ]
            briefing = (
                f"[{team} | {mname} DEF] Stackelberg Optimal Call: {rec_exec['execute_name']} -> {rec_exec['target_site']} "
                f"(Bypasses {rec_exec['bypassed_sniper_share_pct']:.1f}% off-site Op mass; Active Split Denial "
                f"{rec_exec['active_split_denial_pct']:.1f}%; Map-Wide Neutralization "
                f"{rec_exec['effective_map_neutralization_pct']:.1f}%). Lineups: {' | '.join(callouts)}. "
                f"Modeled Net Round Lift: +{rec_exec['total_expected_winprob_lift']*100:.2f}% "
                f"(incl. +{rec_exec['recon_evoi_winprob_lift']*100:.2f}% T+3s Recon EVOI)."
            )

            matchups[team][mname] = {
                "profile": prof,
                "economy_triggers": triggers,
                "stackelberg_plan": stackelberg,
                "stackelberg_tight_cliff_plan": stackelberg_tight_cliff,
                "optimal_stackelberg_package": rec_pkg,
                "optimal_markov_cliff_package": stackelberg_tight_cliff["recommended_execute"]["package"],
                "optimal_full_buy_package": pkg_global,
                "v1_discrete_global_package": pkg_v1_disc,
                "optimal_low_budget_package": pkg_eco,
                "sites": {k: [v[0], v[1]] for k, v in MAP_SCHEMATICS[mname]["sites"].items()},
                "coach_server_room_brief": briefing,
            }

    oof_dict = profiler.oof_report.__dict__ if profiler.oof_report else {}
    return {
        "engine": "C9 AEGIS v6.7.1 — Nested 5-Fold Dual-Space Bayesian Operator Profiler & Markov-Stackelberg Simulator",
        "category": "Category 1 (VAL/GC): VALORANT Tactical Scouting, Utility Placement & Operator Profiler",
        "ingest_meta": ingest_meta,
        "oof_validation": oof_dict,
        "client_js_surrogate": js_surrogate,
        "sql_warehouse": sql_summary,
        "teams": teams,
        "maps": maps,
        "matchups": matchups,
    }


def export_interactive_war_room_html(payload: Dict[str, object], out_html: Path) -> None:
    json_blob = json.dumps(payload, ensure_ascii=False)
    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>C9 AEGIS v6.7.1 — Live VALORANT Buy-Phase What-If Simulator &amp; Stackelberg War-Room</title>
  <style>
    :root {
      --bg: #060c16; --panel: #0e1827; --border: #1d3352;
      --c9: #00aeef; --ok: #22c55e; --danger: #ff4655; --warn: #facc15;
      --text: #e2e8f0; --muted: #94a3b8;
    }
    * { box-sizing: border-box; font-family: 'Inter', system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 16px; }
    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 12px; flex-wrap: wrap; gap: 10px; }
    .badge { background: rgba(0,174,239,0.14); border: 1px solid var(--c9); color: #38bdf8; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    select, button { background: var(--panel); color: var(--text); border: 1px solid var(--border); padding: 7px 11px; border-radius: 8px; font-size: 12.5px; cursor: pointer; }
    button.primary { background: var(--c9); color: #04101c; font-weight: 800; border-color: var(--c9); }
    .sim-bar { background: #0a1423; border: 1px solid #1e3a5f; border-radius: 10px; padding: 11px 14px; margin-bottom: 14px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; align-items: center; }
    @media (max-width: 1080px) { .sim-bar { grid-template-columns: 1fr 1fr; } }
    .sim-ctrl label { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); font-weight: 700; margin-bottom: 4px; }
    .sim-ctrl input[type=range] { width: 100%; accent-color: var(--c9); cursor: pointer; }
    .grid { display: grid; grid-template-columns: 510px 1fr; gap: 16px; }
    @media (max-width: 1080px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 15px; }
    canvas { width: 100%; max-width: 480px; height: auto; background: #081220; border: 1px solid #1a2f4d; border-radius: 10px; display: block; margin: 0 auto; }
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; margin-bottom: 12px; }
    .kpi { background: #09111e; border: 1px solid var(--border); border-radius: 8px; padding: 9px; }
    .kpi .lbl { color: var(--muted); font-size: 10.5px; text-transform: uppercase; }
    .kpi .val { font-size: 19px; font-weight: 800; color: var(--c9); margin-top: 3px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6px; }
    th, td { text-align: left; padding: 7px 6px; border-bottom: 1px solid #17273e; }
    th { color: var(--muted); font-size: 10.5px; text-transform: uppercase; }
    .brief { background: rgba(0,174,239,0.08); border-left: 4px solid var(--c9); padding: 11px; border-radius: 6px; font-size: 12.5px; line-height: 1.48; margin-top: 10px; }
    .pivot-box { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; }
    .p-hit { background: rgba(255,70,85,0.09); border: 1px solid rgba(255,70,85,0.45); border-radius: 8px; padding: 9px; font-size: 12px; }
    .p-clr { background: rgba(34,197,94,0.09); border: 1px solid rgba(34,197,94,0.45); border-radius: 8px; padding: 9px; font-size: 12px; }
    @media print { body { background: #fff; color: #000; } .controls button, .sim-bar { display: none; } }
  </style>
</head>
<body>
  <header>
    <div>
      <div style="font-size:19px;font-weight:800;">C9 AEGIS v6.7.1 // Live Buy-Phase What-If Simulator &amp; Markov-Stackelberg War-Room</div>
      <div style="font-size:11.5px;color:var(--muted);margin-top:2px;">Cloud9 x JetBrains: Sky's The Limit 2026 &bull; Category 1 (VAL/GC) &bull; PyCharm + JetBrains Air + Junie + DuckDB</div>
    </div>
    <div class="controls">
      <span class="badge" id="oofBadge">OOF Loading...</span>
      <select id="teamSel"></select>
      <select id="mapSel"></select>
      <select id="modeSel">
        <option value="auto_whatif">Live What-If Markov-Stackelberg Auto-Router (Recommended)</option>
        <option value="optimal_stackelberg_package">Healthy Bank Stackelberg Split (650cr / 3 Util)</option>
        <option value="optimal_markov_cliff_package">Tight Next-Round Cliff Conservation Split (3,900cr Guard)</option>
        <option value="optimal_full_buy_package">Global 4-Lane Map Control Package (650cr / 3 Util)</option>
        <option value="optimal_low_budget_package">Eco/Force Anti-Op Package (350cr / 2 Util)</option>
      </select>
      <button onclick="exportStratJSON()">Export IGL JSON</button>
      <button class="primary" onclick="window.print()">Print 1-Page Coach Sheet</button>
    </div>
  </header>

  <div class="sim-bar" style="grid-template-columns: repeat(5, 1fr);">
    <div class="sim-ctrl">
      <label><span>OPP SNIPER CREDITS</span><span id="lblCreds" style="color:#38bdf8;">5200 cr</span></label>
      <input type="range" id="slCreds" min="800" max="9000" step="100" value="5200" />
    </div>
    <div class="sim-ctrl">
      <label><span>PREV-ROUND OP SURVIVED</span><span id="lblSurv" style="color:#4ade80;">Fresh Buy (0)</span></label>
      <input type="range" id="slSurv" min="0" max="1" step="1" value="0" />
    </div>
    <div class="sim-ctrl">
      <label><span>OPP LOSS STREAK</span><span id="lblLoss" style="color:#facc15;">0 Rounds</span></label>
      <input type="range" id="slLoss" min="0" max="4" step="1" value="0" />
    </div>
    <div class="sim-ctrl">
      <label><span>C9 RESERVE AFTER RIFLES</span><span id="lblBank" style="color:#c084fc;">650 cr (Healthy)</span></label>
      <input type="range" id="slBank" min="250" max="800" step="50" value="650" />
    </div>
    <div class="sim-ctrl">
      <label><span>OPP QRE ADAPTATION (&lambda;)</span><span id="lblQRE" style="color:#fb923c;">&lambda;=4.0 (Adaptive)</span></label>
      <input type="range" id="slQRE" min="0" max="8" step="0.5" value="4.0" />
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong id="canvasTitle">2D Sightline &amp; Continuous-Refined Utility Canvas</strong>
        <span style="font-size:11px;color:var(--muted);">Red=Contested Ray &bull; Dim=Bypassed</span>
      </div>
      <canvas id="tacCanvas" width="480" height="480"></canvas>
      <div class="brief" id="coachBrief"></div>
      <div class="pivot-box">
        <div class="p-hit"><strong style="color:#ff6b78;">IF T+3s RECON SPOTS OP (<span id="pSpot">-</span>):</strong><div id="txtHit" style="margin-top:4px;"></div></div>
        <div class="p-clr"><strong style="color:#4ade80;">IF T+3s RECON CONFIRMS CLEAR:</strong><div id="txtClr" style="margin-top:4px;"></div></div>
      </div>
    </div>

    <div class="card">
      <div class="kpis">
        <div class="kpi"><div class="lbl">Live What-If P(Op)</div><div class="val" id="kpiOpProb">-</div></div>
        <div class="kpi"><div class="lbl">Active Split Denial</div><div class="val" id="kpiDenial" style="color:#22c55e;">-</div></div>
        <div class="kpi"><div class="lbl">2-Rnd Markov Lift</div><div class="val" id="kpiWP" style="color:#facc15;">-</div></div>
        <div class="kpi"><div class="lbl">Next-Rnd Loss Bank</div><div class="val" id="kpiNextBank" style="color:#c084fc;">-</div></div>
      </div>

      <strong>Continuous-Refined Submodular Utility Timeline</strong>
      <table id="utilTable">
        <thead><tr><th>Time</th><th>Utility Callout</th><th>Type</th><th>Agent Role</th><th>Refined (x*,y*)</th><th>Cr</th></tr></thead>
        <tbody></tbody>
      </table>

      <div style="margin-top:13px;"><strong>Bayesian Sniper Corridor Posteriors &amp; Lane Status</strong></div>
      <table id="corrTable">
        <thead><tr><th>Anchor &rarr; Choke</th><th>Share</th><th>FK Conv</th><th>Lane Status</th><th>Occluded</th></tr></thead>
        <tbody></tbody>
      </table>

      <div style="margin-top:13px;display:flex;justify-content:space-between;align-items:center;">
        <strong>Embedded SQL Telemetry Rollup (<span id="sqlEng">DuckDB</span>)</strong>
        <span style="font-size:11px;color:var(--muted);" id="ensWeights"></span>
      </div>
      <table id="sqlTable">
        <thead><tr><th>Economy Bracket</th><th>Rounds</th><th>Empirical Op Buy %</th><th>Op Opening-Kill %</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <script>
    const DATA = __JSON_BLOB__;
    const teamSel = document.getElementById('teamSel');
    const mapSel = document.getElementById('mapSel');
    const modeSel = document.getElementById('modeSel');
    const slCreds = document.getElementById('slCreds');
    const slSurv = document.getElementById('slSurv');
    const slLoss = document.getElementById('slLoss');
    const slBank = document.getElementById('slBank');
    const slQRE = document.getElementById('slQRE');
    let CURRENT_STRAT_EXPORT = {};

    const oof = DATA.oof_validation || {};
    const ciStr = (oof.auc_ci95 && oof.auc_ci95.length === 2) ? ` [${oof.auc_ci95[0].toFixed(4)}, ${oof.auc_ci95[1].toFixed(4)}]` : '';
    document.getElementById('oofBadge').textContent =
      `Nested 5-Fold AUC: ${oof.oof_roc_auc}${ciStr} | Brier: ${oof.oof_brier} | ECE: ${oof.oof_ece}`;
    document.getElementById('sqlEng').textContent = (DATA.sql_warehouse || {}).sql_engine || 'DuckDB';
    if (oof.ensemble_weights) {
      document.getElementById('ensWeights').textContent = 'Nested Dual-SLSQP: ' +
        Object.entries(oof.ensemble_weights).map(([k,v]) => `${k}=${v}`).join(' • ');
    }

    const sqlBody = document.querySelector('#sqlTable tbody');
    ((DATA.sql_warehouse || {}).economy_brackets || []).forEach(r => {
      sqlBody.innerHTML += `<tr><td>${r.bracket}</td><td>${r.rounds}</td><td>${(r.op_rate*100).toFixed(1)}%</td><td>${(r.op_fk_rate*100).toFixed(1)}%</td></tr>`;
    });

    DATA.teams.forEach(t => { const o = document.createElement('option'); o.value = t; o.textContent = t; teamSel.appendChild(o); });
    DATA.maps.forEach(m => { const o = document.createElement('option'); o.value = m; o.textContent = m; mapSel.appendChild(o); });

    function predictLiveOpProb(team, map, creds, surv, lossStreak) {
      const sur = DATA.client_js_surrogate;
      if (!sur || !sur.weights) return 0.5;
      if (creds <= 800 && surv === 0) return 0.0001;
      const canBuy = creds >= 4700 ? 1.0 : 0.0;
      const canAff = (creds >= 4700 || surv === 1) ? 1.0 : 0.0;
      const isDef = 1.0;
      const isPis = creds <= 900 ? 1.0 : 0.0;
      const isFul = creds >= 3900 ? 1.0 : 0.0;
      const opSurp = Math.max(0.0, (creds - 4200.0) / 1000.0);
      const tMean = Math.max(800.0, creds - 250.0);
      const isOpMap = (map === 'Ascent' || map === 'Haven' || map === 'Sunset') ? 1.0 : 0.0;
      const mapOh = sur.maps.map(m => m === map ? 1.0 : 0.0);
      const teamOh = sur.known_teams.map(t => t === team ? 1.0 : 0.0);
      const tmdp = ((sur.team_map_def_priors || {})[team] || {})[map];
      const jointPrior = Array.isArray(tmdp) ? (surv === 1 && tmdp.length >= 3 ? tmdp[2] : (canAff > 0.5 ? tmdp[1] : tmdp[0])) : sur.global_op_prior;

      const h47 = Math.max(0.0, (creds - 4700.0) / 1000.0);
      const h57 = Math.max(0.0, (creds - 5700.0) / 1000.0);
      const feats = [
        canAff, canBuy, surv, isDef, canAff * isDef,
        opSurp, canAff * opSurp,
        (creds - 3800.0) / 1000.0, (tMean - 3800.0) / 1000.0, canAff * ((tMean - 3800.0) / 1000.0),
        lossStreak, canAff * lossStreak,
        0.0, 0.0, 0.72, 0.0, isPis, isFul, isOpMap, jointPrior,
        ...mapOh.map(m => canAff * m),
        ...teamOh.map(t => canAff * t),
        opSurp * opSurp, h47, h57, surv * isDef, canAff * surv
      ];
      const regKey = surv === 1 ? 'Saved_Carryover' : (creds >= 5700 ? 'FullArmor_5700_Plus' : (creds >= 4700 ? 'GlassCannon_4700_5699' : 'Eco_HeroDrop'));
      const has4Reg = sur.regime_weights && Array.isArray(sur.regime_weights[regKey]);
      const useEco = (canAff < 0.5 && Array.isArray(sur.eco_weights));
      const wVec = has4Reg ? sur.regime_weights[regKey] : (useEco ? sur.eco_weights : sur.weights);
      let z = has4Reg ? sur.regime_intercepts[regKey] : (useEco ? sur.eco_intercept : sur.intercept);
      for (let i = 0; i < Math.min(feats.length, wVec.length); i++) z += feats[i] * wVec[i];
      return 1.0 / (1.0 + Math.exp(-Math.max(-15, Math.min(15, z))));
    }

    function render() {
      const team = teamSel.value, map = mapSel.value;
      const creds = parseInt(slCreds.value, 10);
      const surv = parseInt(slSurv.value, 10);
      const loss = parseInt(slLoss.value, 10);
      const bank = parseInt(slBank.value, 10);
      const qreLam = parseFloat(slQRE.value);

      document.getElementById('lblCreds').textContent = creds + ' cr';
      document.getElementById('lblSurv').textContent = surv ? 'Saved Carryover (1)' : 'Fresh Buy (0)';
      document.getElementById('lblLoss').textContent = loss + ' Rounds';
      document.getElementById('lblBank').textContent = bank + (bank <= 400 ? ' cr (3.9k Cliff Risk)' : ' cr (Healthy)');
      document.getElementById('lblQRE').textContent = 'λ=' + qreLam.toFixed(1) + (qreLam < 0.5 ? ' (Static)' : (qreLam >= 5.5 ? ' (Nash Counter)' : ' (Adaptive)'));

      const liveP = predictLiveOpProb(team, map, creds, surv, loss);
      const cell = DATA.matchups[team][map];
      const prof = cell.profile;

      let chosenMode = modeSel.value;
      if (chosenMode === 'auto_whatif') {
        if (bank <= 350 || liveP < 0.20) chosenMode = 'optimal_low_budget_package';
        else if (bank <= 450) chosenMode = 'optimal_markov_cliff_package';
        else chosenMode = 'optimal_stackelberg_package';
      }

      const isCliffMode = (chosenMode === 'optimal_markov_cliff_package');
      const recExec = isCliffMode ? cell.stackelberg_tight_cliff_plan.recommended_execute : cell.stackelberg_plan.recommended_execute;
      const pkg = cell[chosenMode];
      const isStack = (chosenMode === 'optimal_stackelberg_package' || chosenMode === 'optimal_markov_cliff_package');
      const activeSet = new Set(isStack ? recExec.contested_corridors : prof.corridors.map(c => c.corridor_id));

      const nextLossBank = Math.max(0, bank - pkg.total_cost_credits) + 1900 + 1650;
      const cliffDeficit = Math.max(0, 3900 - nextLossBank);
      const cliffPen = cliffDeficit > 0 ? Math.min(0.045, 0.012 + 0.000055 * cliffDeficit) * 0.48 : 0.0;
      const scaledSpotProb = Math.min(0.96, recExec.recon_spot_probability * (liveP / Math.max(0.08, cell.economy_triggers.FullBuy_5200_Fresh)));
      const baseLift = isStack ? recExec.total_expected_winprob_lift : pkg.expected_round_winprob_lift;
      const liveMarkovLift = Math.max(0.008, baseLift * (0.35 + 0.65 * liveP) - cliffPen);

      document.getElementById('canvasTitle').textContent = isStack
        ? `${map} // ${recExec.execute_name} (-> ${recExec.target_site})`
        : `${map} // Global All-Corridor Denial Mode`;
      document.getElementById('kpiOpProb').textContent = (liveP * 100).toFixed(1) + '%';
      document.getElementById('kpiOpProb').style.color = liveP >= 0.60 ? '#ff4655' : (liveP >= 0.25 ? '#facc15' : '#4ade80');
      document.getElementById('kpiDenial').textContent = pkg.sightline_denial_pct.toFixed(1) + '%';
      document.getElementById('kpiWP').textContent = '+' + (liveMarkovLift * 100).toFixed(2) + '%';
      document.getElementById('kpiNextBank').textContent = nextLossBank + ' cr';
      document.getElementById('kpiNextBank').style.color = nextLossBank >= 3900 ? '#4ade80' : '#f97316';

      let qWeights = [], qBaseEv = 0.0, qResEv = 0.0;
      prof.corridors.forEach(c => {
        const inLane = activeSet.has(c.corridor_id);
        const dFrac = inLane ? (pkg.per_corridor_denial[c.corridor_id] || 0.0) : 0.0;
        const remLeth = inLane ? (c.opening_kill_conversion * Math.max(0.0, 1.0 - dFrac)) : 0.0;
        const w = Math.max(1e-6, c.posterior_presence_share) * Math.exp(Math.min(20.0, qreLam * remLeth));
        qWeights.push({c, w, remLeth, inLane, dFrac});
        if (inLane) qBaseEv += c.expected_uncontested_fk_ev;
      });
      const qSum = qWeights.reduce((acc, o) => acc + o.w, 0.0) || 1.0;
      qWeights.forEach(o => { o.qShare = o.w / qSum; if (o.inLane) qResEv += o.qShare * o.remLeth; });
      const qreActiveDenialPct = qBaseEv > 1e-6 ? Math.max(0.0, 100.0 * (1.0 - (qResEv / qBaseEv))) : pkg.sightline_denial_pct;
      document.getElementById('kpiDenial').textContent = qreActiveDenialPct.toFixed(1) + '%';

      const cThreshMap = (DATA.client_js_surrogate || {}).conformal_thresholds || {};
      const regKey = surv === 1 ? 'Saved_Carryover' : (creds >= 5700 ? 'FullArmor_5700_Plus' : (creds >= 4700 ? 'GlassCannon_4700_5699' : 'Eco_HeroDrop'));
      const cThr = typeof cThreshMap[regKey] === 'number' ? cThreshMap[regKey] : 0.15;
      const inc1 = liveP >= cThr, inc0 = (1.0 - liveP) >= cThr;
      const confSetLbl = (inc1 && !inc0) ? '90% CONFORMAL: CERTAIN OP {1}' : ((!inc1 && inc0) ? '90% CONFORMAL: RIFLE CLEAR {0}' : '90% CONFORMAL: AMBIGUOUS {0,1} (PROBE)');

      const p20Sec = prof.p20_first_contact_sec || 9.5;
      document.getElementById('coachBrief').textContent =
        `[${confSetLbl} | P20 Early-Peek=${p20Sec}s | QRE λ=${qreLam.toFixed(1)}] ` +
        `Calibrated P(Op)=${(liveP*100).toFixed(1)}% -> ${chosenMode.replace('optimal_','').toUpperCase()} ` +
        `(${pkg.total_cost_credits}cr; QRE Robust Denial=${qreActiveDenialPct.toFixed(1)}%; Next-Rnd Loss Bank=${nextLossBank}cr ${nextLossBank>=3900 ? '>=3900cr Safe' : '<3900cr Cliff'}).`;
      document.getElementById('pSpot').textContent = 'P=' + (scaledSpotProb * 100).toFixed(1) + '%';
      document.getElementById('txtHit').textContent = recExec.branch_if_recon_hit;
      document.getElementById('txtClr').textContent = recExec.branch_if_recon_clear;

      const uBody = document.querySelector('#utilTable tbody');
      uBody.innerHTML = '';
      pkg.execution_timeline.forEach(u => {
        const marginSec = (p20Sec - (u.exec_sec || 3)).toFixed(1);
        uBody.innerHTML += `<tr><td><b>${u.timestamp}</b> <span style="color:#4ade80;font-size:10px;">(-${marginSec}s&lt;P20)</span></td><td>${u.name}</td><td>${u.util_type}</td><td>${u.agent_archetype}</td><td>(${u.center_xy[0]}, ${u.center_xy[1]})</td><td>${u.cost_credits}</td></tr>`;
      });

      const cBody = document.querySelector('#corrTable tbody');
      cBody.innerHTML = '';
      qWeights.forEach(o => {
        const c = o.c;
        const den = o.inLane ? ((o.dFrac * 100).toFixed(1) + '%') : 'BYPASSED (Off-Site)';
        const stBadge = o.inLane ? '<span style="color:#f87171;">Contested Split</span>' : '<span style="color:#4ade80;">Off-Site Bypassed</span>';
        cBody.innerHTML += `<tr><td>${c.callout_from} &rarr; ${c.callout_to}</td><td>${(c.posterior_presence_share*100).toFixed(1)}% &rarr; <b>${(o.qShare*100).toFixed(1)}%</b></td><td>${(c.opening_kill_conversion*100).toFixed(1)}%</td><td>${stBadge}</td><td><b>${den}</b></td></tr>`;
      });

      CURRENT_STRAT_EXPORT = {
        engine: DATA.engine, team, map, mode: chosenMode,
        what_if_inputs: {opp_credits: creds, prev_op_survived: surv, opp_loss_streak: loss, c9_reserve_credits: bank, qre_lambda: qreLam},
        calibrated_op_prob: Number(liveP.toFixed(4)), conformal_90_decision: confSetLbl,
        qre_robust_denial_pct: Number(qreActiveDenialPct.toFixed(2)), two_round_markov_lift: Number(liveMarkovLift.toFixed(4)),
        next_round_loss_bank: nextLossBank, p20_early_peek_sec: p20Sec, timeline: pkg.execution_timeline
      };

      const cv = document.getElementById('tacCanvas');
      const ctx = cv.getContext('2d');
      ctx.clearRect(0, 0, cv.width, cv.height);
      const S = 4.8;

      ctx.strokeStyle = '#122136'; ctx.lineWidth = 1;
      for (let g = 10; g < 100; g += 10) {
        ctx.beginPath(); ctx.moveTo(g*S, 0); ctx.lineTo(g*S, 480); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, g*S); ctx.lineTo(480, g*S); ctx.stroke();
      }

      Object.entries(cell.sites).forEach(([sname, xy]) => {
        const isTarget = isStack && (sname === recExec.target_site);
        ctx.fillStyle = isTarget ? 'rgba(34,197,94,0.20)' : 'rgba(0,174,239,0.12)';
        ctx.strokeStyle = isTarget ? '#22c55e' : '#00aeef';
        ctx.lineWidth = isTarget ? 2.4 : 1.4;
        ctx.beginPath(); ctx.roundRect(xy[0]*S - 29, xy[1]*S - 22, 58, 44, 6); ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#e2e8f0'; ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'center';
        ctx.fillText(sname, xy[0]*S, xy[1]*S + 4);
      });

      prof.corridors.forEach(c => {
        const inLane = activeSet.has(c.corridor_id);
        const ax = c.anchor_xy[0]*S, ay = c.anchor_xy[1]*S, tx = c.target_xy[0]*S, ty = c.target_xy[1]*S;
        ctx.strokeStyle = inLane ? (liveP >= 0.45 ? '#ff4655' : '#facc15') : 'rgba(148,163,184,0.24)';
        ctx.lineWidth = inLane ? (1.8 + 1.6 * liveP) : 1.3;
        ctx.setLineDash(inLane ? [6, 4] : [3, 5]);
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(tx, ty); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = inLane ? '#ff4655' : '#64748b';
        ctx.beginPath(); ctx.arc(ax, ay, inLane ? 5.5 : 3.8, 0, Math.PI*2); ctx.fill();
        ctx.fillStyle = inLane ? '#e2e8f0' : '#64748b';
        ctx.font = '10px sans-serif'; ctx.textAlign = 'left';
        ctx.fillText(c.callout_from, ax + 7, ay - 5);
      });

      const colors = { SMOKE: ['rgba(56,189,248,0.32)', '#38bdf8'], MOLLY: ['rgba(249,115,22,0.32)', '#f97316'], RECON: ['rgba(168,85,247,0.20)', '#a855f7'], FLASH: ['rgba(250,204,21,0.28)', '#facc15'] };
      pkg.execution_timeline.forEach(u => {
        const col = colors[u.util_type] || colors.SMOKE;
        ctx.fillStyle = col[0]; ctx.strokeStyle = col[1]; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(u.center_xy[0]*S, u.center_xy[1]*S, u.effect_radius*S, 0, Math.PI*2);
        ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#ffffff'; ctx.font = 'bold 10px sans-serif'; ctx.textAlign = 'center';
        ctx.fillText(u.timestamp, u.center_xy[0]*S, u.center_xy[1]*S + 3);
      });
    }

    function exportStratJSON() {
      const blob = new Blob([JSON.stringify(CURRENT_STRAT_EXPORT, null, 2)], {type: 'application/json'});
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
      a.download = `C9_AEGIS_IGL_${teamSel.value.replace(/\s+/g,'_')}_${mapSel.value}.json`; a.click();
    }
    [teamSel, mapSel, modeSel, slCreds, slSurv, slLoss, slBank, slQRE].forEach(el => { el.oninput = render; el.onchange = render; });
    render();
  </script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html.replace("__JSON_BLOB__", json_blob), encoding="utf-8", newline="\n")
