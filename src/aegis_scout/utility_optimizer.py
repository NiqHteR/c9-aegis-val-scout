"""Blueprint 1 (v4.0): 2D Nelder-Mead Ray-Circle Occlusion + Stackelberg Execute + Two-Round Markov Economy Cliff Solver."""
from __future__ import annotations

from dataclasses import replace
import itertools
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .map_geometry import ExecuteVector, MAP_SCHEMATICS, UtilityCandidate


def segment_circle_occlusion_score(
    anchor_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    center_xy: Tuple[float, float],
    radius: float,
    util_type: str,
) -> float:
    ax, ay = anchor_xy
    tx, ty = target_xy
    cx, cy = center_xy

    if util_type == "MOLLY":
        dist_anchor = math.hypot(cx - ax, cy - ay)
        if dist_anchor > radius:
            return 0.0
        return round(0.88 * (1.0 - 0.35 * (dist_anchor / max(radius, 1e-6))), 4)

    if util_type == "RECON":
        dist_anchor = math.hypot(cx - ax, cy - ay)
        if dist_anchor > radius:
            return 0.0
        return round(0.68 * (1.0 - 0.30 * (dist_anchor / max(radius, 1e-6))), 4)

    vx, vy = tx - ax, ty - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq < 1e-9:
        return 0.0

    t = ((cx - ax) * vx + (cy - ay) * vy) / seg_len_sq
    t_clamped = max(0.0, min(1.0, t))
    px = ax + t_clamped * vx
    py = ay + t_clamped * vy
    perp_dist = math.hypot(cx - px, cy - py)

    if perp_dist > radius:
        return 0.0

    chord_ratio = math.sqrt(max(0.0, 1.0 - (perp_dist / max(radius, 1e-6)) ** 2))
    if util_type == "SMOKE":
        if t < 0.05 or t > 0.98:
            return 0.0
        return round(0.94 * chord_ratio, 4)

    if util_type == "FLASH":
        if t < 0.25:
            return 0.0
        return round(0.62 * chord_ratio, 4)

    return 0.0


def compute_qre_corridor_distribution(
    corridor_profiles: Sequence[Dict[str, object]],
    per_corridor_denial: Dict[str, float],
    qre_lambda: float = 4.0,
) -> Tuple[Dict[str, float], float]:
    """
    Quantal-Response Equilibrium (QRE) Adaptive Sniper Best-Response:
      q_c(U; lambda) proportional to pi_c * exp(lambda * mu_c * (1 - D_c(U)))
    Returns (adaptive_corridor_probabilities, qre_residual_opening_kill_ev).
    """
    if not corridor_profiles:
        return {}, 0.0
    weights = []
    res_leth = []
    cids = []
    for c in corridor_profiles:
        cid = str(c["corridor_id"])
        pi_c = max(1e-6, float(c["posterior_presence_share"]))
        mu_c = float(c["opening_kill_conversion"])
        d_c = float(per_corridor_denial.get(cid, 0.0))
        rem_leth = mu_c * max(0.0, 1.0 - d_c)
        cids.append(cid)
        res_leth.append(rem_leth)
        weights.append(pi_c * math.exp(min(25.0, max(0.0, qre_lambda) * rem_leth)))

    w_sum = max(sum(weights), 1e-12)
    q_probs = {cid: round(w / w_sum, 4) for cid, w in zip(cids, weights)}
    qre_residual_ev = sum((w / w_sum) * rl for w, rl in zip(weights, res_leth))
    return q_probs, round(qre_residual_ev, 5)


def evaluate_package_denial(
    selected_utils: Sequence[UtilityCandidate],
    corridor_profiles: Sequence[Dict[str, object]],
    qre_lambda: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    total_ev_suppressed = 0.0
    baseline_ev = 0.0
    per_corridor_denial: Dict[str, float] = {}

    for c in corridor_profiles:
        cid = str(c["corridor_id"])
        ax, ay = float(c["anchor_xy"][0]), float(c["anchor_xy"][1])
        tx, ty = float(c["target_xy"][0]), float(c["target_xy"][1])
        ev_c = float(c["expected_uncontested_fk_ev"])
        baseline_ev += ev_c

        residual_exposure = 1.0
        for u in selected_utils:
            d_uc = segment_circle_occlusion_score((ax, ay), (tx, ty), u.center_xy, u.effect_radius, u.util_type)
            residual_exposure *= 1.0 - d_uc

        denied_frac = 1.0 - residual_exposure
        per_corridor_denial[cid] = round(denied_frac, 4)
        total_ev_suppressed += ev_c * denied_frac

    if qre_lambda > 1e-6 and corridor_profiles:
        # Under QRE opponent adaptation across active lanes, normalize prior shares within active subset
        pi_sum = max(1e-9, sum(float(c["posterior_presence_share"]) for c in corridor_profiles))
        _, qre_res_cond = compute_qre_corridor_distribution(corridor_profiles, per_corridor_denial, qre_lambda=qre_lambda)
        qre_residual_ev = pi_sum * qre_res_cond
        qre_suppressed = max(0.0, baseline_ev - qre_residual_ev)
        # Robust convex blend (50% static historical + 50% QRE worst-case shift) guides minimax utility placement
        return 0.5 * total_ev_suppressed + 0.5 * qre_suppressed, per_corridor_denial

    return total_ev_suppressed, per_corridor_denial


def refine_utility_coordinates_2d(
    combo: List[UtilityCandidate],
    corridor_profiles: Sequence[Dict[str, object]],
    max_shift_units: float = 3.8,
    qre_lambda: float = 4.0,
) -> List[UtilityCandidate]:
    if not combo:
        return combo
    refined: List[UtilityCandidate] = list(combo)

    for idx, u in enumerate(refined):
        x0, y0 = u.center_xy

        def neg_obj(delta: np.ndarray) -> float:
            dx, dy = float(delta[0]), float(delta[1])
            norm = math.hypot(dx, dy)
            if norm > max_shift_units:
                dx *= max_shift_units / norm
                dy *= max_shift_units / norm
            trial = list(refined)
            trial[idx] = replace(u, center_xy=(round(x0 + dx, 2), round(y0 + dy, 2)))
            val, _ = evaluate_package_denial(trial, corridor_profiles, qre_lambda=qre_lambda)
            return -(val - 1e-4 * (dx * dx + dy * dy))

        best_init = np.zeros(2, dtype=np.float64)
        best_score = neg_obj(best_init)
        for ang in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
            probe = np.array([2.2 * math.cos(ang), 2.2 * math.sin(ang)])
            sc = neg_obj(probe)
            if sc < best_score:
                best_score = sc
                best_init = probe

        res = minimize(neg_obj, x0=best_init, method="Nelder-Mead", options={"maxiter": 22, "xatol": 0.12})
        dx, dy = float(res.x[0]), float(res.x[1])
        norm = math.hypot(dx, dy)
        if norm > max_shift_units:
            dx *= max_shift_units / norm
            dy *= max_shift_units / norm
        refined[idx] = replace(u, center_xy=(round(x0 + dx, 2), round(y0 + dy, 2)))

    return refined


def compute_next_round_cliff_penalty(
    spent_credits: int,
    attacker_reserve_after_rifles: int = 450,
    next_round_loss_bonus: int = 1900,
    full_buy_threshold: int = 3900,
) -> Tuple[float, int]:
    """
    Markov Round-(t+1) Economy Lookahead:
    If the attacker loses Round t, next-round bank is `max(0, attacker_reserve_after_rifles - spent_credits) + next_round_loss_bonus + 1600_team_plant_or_save_buffer`.
    Crossing below `full_buy_threshold` (3,900 cr Vandal/Phantom + Heavy Shields) incurs a modeled next-round win-prob penalty.
    """
    projected_loss_bank = max(0, attacker_reserve_after_rifles - spent_credits) + next_round_loss_bonus + 1650
    deficit = max(0, full_buy_threshold - projected_loss_bank)
    if deficit <= 0:
        return 0.0, projected_loss_bank
    # Smooth quadratic-linear penalty up to 4.5% next-round WP loss discounted by ~0.48 round-loss hazard
    wp_penalty = min(0.045, 0.012 + 0.000055 * deficit) * 0.48
    return round(wp_penalty, 5), projected_loss_bank


def solve_optimal_utility_package(
    map_name: str,
    corridor_profiles: List[Dict[str, object]],
    max_utilities: int = 3,
    budget_credits: int = 650,
    allow_continuous_refinement: bool = True,
    attacker_reserve_credits: int = 650,
    qre_lambda: float = 4.0,
) -> Dict[str, object]:
    pool: List[UtilityCandidate] = list(MAP_SCHEMATICS[map_name]["utility_pool"])
    baseline_total_ev = sum(float(c["expected_uncontested_fk_ev"]) for c in corridor_profiles)

    greedy_selected: List[UtilityCandidate] = []
    spent = 0
    curr_val = 0.0
    for _ in range(max_utilities):
        best_cand = None
        best_gain = 0.0
        for cand in pool:
            if cand in greedy_selected or (spent + cand.cost_credits) > budget_credits:
                continue
            val, _ = evaluate_package_denial(greedy_selected + [cand], corridor_profiles, qre_lambda=qre_lambda)
            gain = val - curr_val
            if gain > best_gain + 1e-9:
                best_gain = gain
                best_cand = cand
        if best_cand is None:
            break
        greedy_selected.append(best_cand)
        spent += best_cand.cost_credits
        curr_val += best_gain

    exact_best_combo: List[UtilityCandidate] = list(greedy_selected)
    exact_qre_obj, exact_denial_map = evaluate_package_denial(exact_best_combo, corridor_profiles, qre_lambda=qre_lambda)
    best_markov_net = exact_qre_obj * 0.44 - compute_next_round_cliff_penalty(
        sum(u.cost_credits for u in exact_best_combo), attacker_reserve_credits
    )[0]

    for k in range(1, min(max_utilities, len(pool)) + 1):
        for combo in itertools.combinations(pool, k):
            c_cost = sum(u.cost_credits for u in combo)
            if c_cost > budget_credits:
                continue
            q_obj, dmap = evaluate_package_denial(list(combo), corridor_profiles, qre_lambda=qre_lambda)
            cliff_pen, _ = compute_next_round_cliff_penalty(c_cost, attacker_reserve_credits)
            markov_net = q_obj * 0.44 - cliff_pen
            if markov_net > best_markov_net + 1e-9:
                best_markov_net = markov_net
                exact_qre_obj = q_obj
                exact_best_combo = list(combo)
                exact_denial_map = dmap

    greedy_val, _ = evaluate_package_denial(greedy_selected, corridor_profiles, qre_lambda=qre_lambda)
    greedy_ratio = round(greedy_val / max(exact_qre_obj, 1e-9), 4)

    if allow_continuous_refinement and exact_best_combo:
        refined_combo = refine_utility_coordinates_2d(
            exact_best_combo, corridor_profiles, max_shift_units=3.8, qre_lambda=qre_lambda
        )
        ref_qre_obj, ref_map = evaluate_package_denial(refined_combo, corridor_profiles, qre_lambda=qre_lambda)
        if ref_qre_obj >= exact_qre_obj - 1e-9:
            exact_best_combo = refined_combo
            exact_denial_map = ref_map

    exact_best_val, exact_denial_map = evaluate_package_denial(exact_best_combo, corridor_profiles, qre_lambda=0.0)

    exact_best_combo.sort(key=lambda u: u.exec_timestamp_sec)
    final_cost = sum(u.cost_credits for u in exact_best_combo)
    cliff_pen, next_loss_bank = compute_next_round_cliff_penalty(final_cost, attacker_reserve_credits)
    residual_fk_ev = max(0.0, baseline_total_ev - exact_best_val)
    win_prob_lift = round(exact_best_val * 0.44, 4)
    two_round_markov_lift = round(exact_best_val * 0.44 - cliff_pen, 4)
    denial_pct = round(100.0 * exact_best_val / max(baseline_total_ev, 1e-6), 2)

    pi_sum = max(1e-9, sum(float(c["posterior_presence_share"]) for c in corridor_profiles))
    qre_shift_probs, qre_cond_res = compute_qre_corridor_distribution(corridor_profiles, exact_denial_map, qre_lambda=4.0)
    qre_residual_ev = round(pi_sum * qre_cond_res, 4)
    qre_denial_pct = round(100.0 * max(0.0, baseline_total_ev - qre_residual_ev) / max(baseline_total_ev, 1e-6), 2)

    timeline = [
        {
            "step": idx + 1,
            "timestamp": f"T+{u.exec_timestamp_sec}s",
            "exec_sec": u.exec_timestamp_sec,
            "util_id": u.util_id,
            "name": u.name,
            "util_type": u.util_type,
            "agent_archetype": u.agent_archetype,
            "center_xy": [u.center_xy[0], u.center_xy[1]],
            "effect_radius": u.effect_radius,
            "cost_credits": u.cost_credits,
        }
        for idx, u in enumerate(exact_best_combo)
    ]

    return {
        "map_name": map_name,
        "budget_credits": budget_credits,
        "total_cost_credits": final_cost,
        "baseline_uncontested_fk_ev": round(baseline_total_ev, 4),
        "suppressed_fk_ev": round(exact_best_val, 4),
        "residual_fk_ev": round(residual_fk_ev, 4),
        "qre_adaptive_residual_fk_ev": qre_residual_ev,
        "sightline_denial_pct": denial_pct,
        "qre_robust_denial_pct": qre_denial_pct,
        "qre_corridor_shift": qre_shift_probs,
        "expected_round_winprob_lift": win_prob_lift,
        "markov_next_round_cliff_penalty": round(cliff_pen, 4),
        "projected_next_round_loss_bank": next_loss_bank,
        "two_round_markov_net_lift": two_round_markov_lift,
        "greedy_vs_exact_ratio": greedy_ratio,
        "per_corridor_denial": exact_denial_map,
        "execution_timeline": timeline,
    }


def solve_stackelberg_execute_plan(
    map_name: str,
    corridor_profiles: List[Dict[str, object]],
    full_buy_op_prob: float,
    budget_credits: int = 650,
    attacker_reserve_credits: int = 650,
) -> Dict[str, object]:
    vectors: List[ExecuteVector] = list(MAP_SCHEMATICS[map_name].get("execute_vectors", []))
    total_map_ev = sum(float(c["expected_uncontested_fk_ev"]) for c in corridor_profiles)
    candidates_out: List[Dict[str, object]] = []

    for vec in vectors:
        active_corrs = [c for c in corridor_profiles if str(c["corridor_id"]) in vec.contested_corridors]
        bypassed_corrs = [c for c in corridor_profiles if str(c["corridor_id"]) not in vec.contested_corridors]

        pkg = solve_optimal_utility_package(
            map_name=map_name,
            corridor_profiles=active_corrs,
            max_utilities=3,
            budget_credits=budget_credits,
            allow_continuous_refinement=True,
            attacker_reserve_credits=attacker_reserve_credits,
        )

        bypassed_ev = sum(float(c["expected_uncontested_fk_ev"]) for c in bypassed_corrs)
        active_ev = sum(float(c["expected_uncontested_fk_ev"]) for c in active_corrs)
        suppressed_active_ev = float(pkg["suppressed_fk_ev"])

        effective_total_neutralized_ev = bypassed_ev + suppressed_active_ev
        effective_map_neutralization_pct = round(
            100.0 * effective_total_neutralized_ev / max(total_map_ev, 1e-6), 2
        )

        recon_pool = [u for u in MAP_SCHEMATICS[map_name]["utility_pool"] if u.util_type == "RECON"]
        best_recon_cov = 0.0
        best_recon_name = "Signature Recon Probe (0cr)"
        for rc in recon_pool:
            cov_sum = 0.0
            for c in active_corrs:
                sc_r = segment_circle_occlusion_score(
                    (float(c["anchor_xy"][0]), float(c["anchor_xy"][1])),
                    (float(c["target_xy"][0]), float(c["target_xy"][1])),
                    rc.center_xy,
                    rc.effect_radius,
                    "RECON",
                )
                cov_sum += float(c["posterior_presence_share"]) * (sc_r / 0.68)
            if cov_sum > best_recon_cov:
                best_recon_cov = cov_sum
                best_recon_name = f"T+{rc.exec_timestamp_sec}s {rc.name} ({rc.agent_archetype}, 0cr)"
        p_recon_spot = round(min(0.95, full_buy_op_prob * max(best_recon_cov, 0.28)), 4)
        residual_active_ev = max(0.0, active_ev - suppressed_active_ev)
        evoi_lift = round(
            p_recon_spot * (0.032 + residual_active_ev * 0.35) + (1.0 - p_recon_spot) * 0.014,
            4,
        )
        net_winprob_lift = round(
            effective_total_neutralized_ev * 0.44 + evoi_lift - float(pkg["markov_next_round_cliff_penalty"]),
            4,
        )

        candidates_out.append(
            {
                "vector_id": vec.vector_id,
                "execute_name": vec.name,
                "target_site": vec.target_site,
                "contested_corridors": list(vec.contested_corridors),
                "bypassed_sniper_share_pct": round(
                    100.0 * sum(float(c["posterior_presence_share"]) for c in bypassed_corrs), 1
                ),
                "active_split_denial_pct": pkg["sightline_denial_pct"],
                "effective_map_neutralization_pct": effective_map_neutralization_pct,
                "signature_recon_probe": best_recon_name,
                "recon_spot_probability": p_recon_spot,
                "recon_evoi_winprob_lift": evoi_lift,
                "markov_cliff_penalty": pkg["markov_next_round_cliff_penalty"],
                "projected_next_round_loss_bank": pkg["projected_next_round_loss_bank"],
                "total_expected_winprob_lift": net_winprob_lift,
                "branch_if_recon_hit": vec.pivot_route_on_recon_hit,
                "branch_if_recon_clear": vec.fast_commit_on_recon_clear,
                "package": pkg,
            }
        )

    candidates_out.sort(key=lambda d: float(d["total_expected_winprob_lift"]), reverse=True)
    return {
        "recommended_execute": candidates_out[0],
        "all_execute_vectors": candidates_out,
    }
