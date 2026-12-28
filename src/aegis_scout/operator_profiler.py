"""Blueprint 2 (v6.7.1): Strict Nested 5-Fold Dual-Space (Prob + Log-Odds) SLSQP Ensemble + Conditional Empirical-Bayes + Bootstrap 95% CIs."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .grid_ingestor import RoundTelemetry
from .map_geometry import MAP_SCHEMATICS

MAP_LIST = list(MAP_SCHEMATICS.keys())

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


@dataclass
class OOFValidationReport:
    n_rounds: int
    positive_rate: float
    oof_roc_auc: float
    oof_brier: float
    oof_logloss: float
    oof_ece: float
    blend_weight_gbdt: float
    logit_space_share: float = 0.50
    auc_ci95: List[float] = field(default_factory=list)
    brier_ci95: List[float] = field(default_factory=list)
    ensemble_weights: Dict[str, float] = field(default_factory=dict)
    reliability_bins: List[Dict[str, float]] = field(default_factory=list)
    mondrian_conformal: Dict[str, object] = field(default_factory=dict)


def _eb_regime(r: RoundTelemetry) -> int:
    if r.round_num in (1, 13) and r.prev_op_survived == 0 and r.sniper_credits <= 900: return 0
    if r.prev_op_survived == 1: return 3
    if r.sniper_credits >= 4700: return 2
    return 1

class FoldEmpiricalBayesEncoder:
    def __init__(self, m_smooth: float = 12.0) -> None:
        self.m = m_smooth; self.global_op: float = 0.50
        self.ts_cnt: Dict[Tuple[str, str], List[int]] = {}; self.tm_cnt: Dict[Tuple[str, str], List[int]] = {}; self.t_cnt: Dict[str, List[int]] = {}
        self.sr_cnt: Dict[Tuple[str, int], List[int]] = {}; self.msr_cnt: Dict[Tuple[str, str, int], List[int]] = {}
        self.tsr_cnt: Dict[Tuple[str, str, int], List[int]] = {}; self.tmr_cnt: Dict[Tuple[str, str, int], List[int]] = {}
        self.known_teams: List[str] = ["Apex Aggro Collective", "Cloud9 VCT", "Cloud9 White GC", "Sentinel Anchor Guild"]

    def fit(self, train_records: Sequence[RoundTelemetry]) -> "FoldEmpiricalBayesEncoder":
        if not train_records: return self
        from collections import Counter as _Counter
        t_freq = _Counter(r.team_name for r in train_records)
        default_4 = ["Apex Aggro Collective", "Cloud9 VCT", "Cloud9 White GC", "Sentinel Anchor Guild"]
        if not set(default_4).issubset(set(t_freq.keys())):
            top4 = [t for t, _ in t_freq.most_common(4)]
            for d_t in default_4:
                if len(top4) < 4 and d_t not in top4: top4.append(d_t)
            self.known_teams = sorted(top4[:4])
        self.global_op = float(np.mean([r.operator_fielded for r in train_records]))
        ts_cnt, tm_cnt, t_cnt, sr_cnt, msr_cnt, tsr_cnt, tmr_cnt = {}, {}, {}, {}, {}, {}, {}
        for r in train_records:
            y_i = int(r.operator_fielded); rg = _eb_regime(r)
            for d, k in ((ts_cnt, (r.team_name, r.side)), (tm_cnt, (r.team_name, r.map_name)), (t_cnt, r.team_name), (sr_cnt, (r.side, rg)), (msr_cnt, (r.map_name, r.side, rg)), (tsr_cnt, (r.team_name, r.side, rg)), (tmr_cnt, (r.team_name, r.map_name, rg))):
                c = d.setdefault(k, [0, 0]); c[0] += y_i; c[1] += 1
        self.ts_cnt, self.tm_cnt, self.t_cnt = ts_cnt, tm_cnt, t_cnt
        self.sr_cnt, self.msr_cnt, self.tsr_cnt, self.tmr_cnt = sr_cnt, msr_cnt, tsr_cnt, tmr_cnt
        return self

    def transform_one(self, r: RoundTelemetry, is_train: bool = False) -> Tuple[float, float, float]:
        y_self = int(r.operator_fielded) if is_train else 0; n_sub = 1 if is_train else 0
        tc = self.t_cnt.get(r.team_name)
        t_rate = ((tc[0] - y_self) + self.m * self.global_op) / max(1.0, (tc[1] - n_sub) + self.m) if tc else self.global_op
        tsc = self.ts_cnt.get((r.team_name, r.side))
        ts_rate = ((tsc[0] - y_self) + self.m * t_rate) / max(1.0, (tsc[1] - n_sub) + self.m) if tsc else t_rate
        tmc = self.tm_cnt.get((r.team_name, r.map_name))
        tm_rate = ((tmc[0] - y_self) + self.m * t_rate) / max(1.0, (tmc[1] - n_sub) + self.m) if tmc else t_rate
        return t_rate, ts_rate, tm_rate

    def transform_joint_prior(self, r: RoundTelemetry, is_train: bool = False) -> float:
        rg = _eb_regime(r)
        if rg == 0: return 0.0002
        y_self = int(r.operator_fielded) if is_train else 0; n_sub = 1 if is_train else 0
        src = self.sr_cnt.get((r.side, rg))
        sr_b = ((src[0] - y_self) + 6.0 * self.global_op) / max(1.0, (src[1] - n_sub) + 6.0) if src else self.global_op
        msrc = self.msr_cnt.get((r.map_name, r.side, rg))
        msr_b = ((msrc[0] - y_self) + 12.0 * sr_b) / max(1.0, (msrc[1] - n_sub) + 12.0) if msrc else sr_b
        tsrc = self.tsr_cnt.get((r.team_name, r.side, rg))
        tsr_r = ((tsrc[0] - y_self) + 8.0 * msr_b) / max(1.0, (tsrc[1] - n_sub) + 8.0) if tsrc else msr_b
        tmrc = self.tmr_cnt.get((r.team_name, r.map_name, rg))
        tmr_r = ((tmrc[0] - y_self) + 10.0 * msr_b) / max(1.0, (tmrc[1] - n_sub) + 10.0) if tmrc else msr_b
        return float(np.clip(0.56 * tsr_r + 0.44 * tmr_r, 1e-4, 1.0 - 1e-4))


def _build_features_with_encoder(
    records: Sequence[RoundTelemetry], encoder: FoldEmpiricalBayesEncoder, is_train_matrix: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_rows: List[List[float]] = []
    y_list: List[int] = []
    groups: List[str] = []

    for r in records:
        can_buy_self = 1.0 if r.sniper_credits >= 4700 else 0.0
        can_afford_any = 1.0 if (r.sniper_credits >= 4700 or r.prev_op_survived == 1) else 0.0
        is_def = 1.0 if r.side == "DEF" else 0.0
        is_pistol = 1.0 if r.round_phase == "PISTOL" else 0.0
        is_full = 1.0 if r.round_phase == "FULL_BUY" else 0.0
        op_surplus = max(0.0, (r.sniper_credits - 4200.0) / 1000.0)
        is_op_map = 1.0 if r.map_name in ("Ascent", "Haven", "Sunset") else 0.0
        map_oh = [1.0 if r.map_name == m else 0.0 for m in MAP_LIST]
        team_oh = [1.0 if r.team_name == tn else 0.0 for tn in encoder.known_teams]
        joint_eb_prior = encoder.transform_joint_prior(r, is_train=is_train_matrix)

        row = [
            can_afford_any,
            can_buy_self,
            float(r.prev_op_survived),
            is_def,
            can_afford_any * is_def,
            op_surplus,
            can_afford_any * op_surplus,
            (r.sniper_credits - 3800.0) / 1000.0,
            (r.team_mean_credits - 3800.0) / 1000.0,
            can_afford_any * ((r.team_mean_credits - 3800.0) / 1000.0),
            float(r.loss_streak),
            can_afford_any * float(r.loss_streak),
            float(r.score_diff),
            can_afford_any * float(r.score_diff),
            float(r.sniper_agent_aggro),
            float(r.ult_orb_delta),
            is_pistol,
            is_full,
            is_op_map,
            joint_eb_prior,
            *[can_afford_any * m for m in map_oh],
            *[can_afford_any * t for t in team_oh],
        ]
        X_rows.append(row)
        y_list.append(int(r.operator_fielded))
        groups.append(r.series_id)

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_list, dtype=np.int32), np.asarray(groups)


def compute_ece_and_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, float]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (int(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))

    q_edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, 9)))
    bin_rows: List[Dict[str, float]] = []
    for i in range(len(q_edges) - 1):
        lo, hi = q_edges[i], q_edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < len(q_edges) - 2 else y_prob <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            bin_rows.append(
                {
                    "bin_range": f"{lo:.2f}-{hi:.2f}",
                    "count": cnt,
                    "mean_pred": round(float(np.mean(y_prob[mask])), 4),
                    "empirical_rate": round(float(np.mean(y_true[mask])), 4),
                }
            )
    return float(ece), bin_rows


def series_bootstrap_ci95(
    y_true: np.ndarray, y_prob: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 2026
) -> Tuple[List[float], List[float]]:
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_indices = [np.where(groups == ug)[0] for ug in uniq_g]
    aucs: List[float] = []
    briers: List[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq_g), size=len(uniq_g))
        idx = np.concatenate([g_indices[i] for i in pick])
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], y_prob[idx])))
        briers.append(float(brier_score_loss(y_true[idx], y_prob[idx])))
    return (
        [round(float(np.percentile(aucs, 2.5)), 5), round(float(np.percentile(aucs, 97.5)), 5)],
        [round(float(np.percentile(briers, 2.5)), 5), round(float(np.percentile(briers, 97.5)), 5)],
    )


class OrthantSparseL1Logistic(BaseEstimator, ClassifierMixin):
    """
    Scikit-learn 1.0-1.8+ / 2.x version-proof exact L1-Sparse Logistic Regression via smooth orthant split
    w = u - v (u >= 0, v >= 0) solved with analytical-gradient L-BFGS-B. Uses zero deprecated `penalty` kwargs.
    """

    def __init__(self, C: float = 0.35, max_iter: int = 400) -> None:
        self.C = C
        self.max_iter = max_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OrthantSparseL1Logistic":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        _, n_features = X_arr.shape
        l1_reg = 1.0 / max(float(self.C), 1e-6)

        def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            u = theta[:n_features]
            v = theta[n_features : 2 * n_features]
            b = float(theta[-1])
            w = u - v
            z = X_arr @ w + b
            loss_data = float(np.sum(np.logaddexp(0.0, z) - y_arr * z))
            loss_reg = l1_reg * float(np.sum(u) + np.sum(v))

            diff = expit(z) - y_arr
            grad_w = X_arr.T @ diff
            grad = np.empty_like(theta)
            grad[:n_features] = grad_w + l1_reg
            grad[n_features : 2 * n_features] = -grad_w + l1_reg
            grad[-1] = float(np.sum(diff))
            return loss_data + loss_reg, grad

        x0 = np.zeros(2 * n_features + 1, dtype=np.float64)
        p_bar = float(np.clip(np.mean(y_arr), 1e-4, 1.0 - 1e-4))
        x0[-1] = math.log(p_bar / (1.0 - p_bar))
        bounds = [(0.0, None)] * (2 * n_features) + [(None, None)]

        res = minimize(
            obj_and_grad,
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.coef_ = res.x[:n_features] - res.x[n_features : 2 * n_features]
        self.intercept_ = float(res.x[-1])
        self.classes_ = np.array([0, 1], dtype=np.int32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        z = np.clip(X_arr @ self.coef_ + self.intercept_, -20.0, 20.0)
        p1 = expit(z)
        return np.column_stack([1.0 - p1, p1])


class MultiplicativeHeroDropLogistic(BaseEstimator, ClassifierMixin):
    """
    Joint Maximum-Likelihood VALORANT Buy-Phase Propensity Classifier (sklearn 1.8+ compatible, no `penalty` kwarg):
      P(Op | x) = sigmoid(w^T x + b)          if can_afford_any == 1
      P(Op | x) = rho * sigmoid(w^T x + b)    if can_afford_any == 0 (teammate hero-drop regime)
    Solved via analytical-gradient L-BFGS-B over smooth orthant coordinates w = u - v (u, v >= 0).
    """

    def __init__(self, C: float = 0.42, l1_share: float = 0.85, max_iter: int = 450) -> None:
        self.C = C
        self.l1_share = l1_share
        self.max_iter = max_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultiplicativeHeroDropLogistic":
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        aff_thresh = float(np.mean(Xa[:, 0]))
        aff = (Xa[:, 0] > aff_thresh).astype(np.float64)
        _, d = Xa.shape
        reg = 1.0 / max(float(self.C), 1e-6)
        l1_w = reg * float(self.l1_share)
        l2_w = reg * (1.0 - float(self.l1_share))
        rho0 = -3.32
        eps = 1e-12

        def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            u, v = theta[:d], theta[d : 2 * d]
            b, rho_l = float(theta[2 * d]), float(theta[2 * d + 1])
            w = u - v
            z = np.clip(Xa @ w + b, -20.0, 20.0)
            s = expit(z)
            rho = float(expit(np.clip(rho_l, -10.0, 4.0)))
            mult = np.where(aff > 0.5, 1.0, rho)
            p = np.clip(mult * s, eps, 1.0 - eps)

            nll = -float(np.sum(ya * np.log(p) + (1.0 - ya) * np.log(1.0 - p)))
            pen = l1_w * float(np.sum(u) + np.sum(v)) + 0.5 * l2_w * float(np.sum(w * w)) + 0.175 * ((rho_l - rho0) ** 2)

            d_nll_dz = np.where(aff > 0.5, s - ya, (p - ya) * (1.0 - s) / np.maximum(1.0 - p, eps))
            gw = Xa.T @ d_nll_dz + l2_w * w
            d_nll_drho = float(np.sum(np.where(aff > 0.5, 0.0, (p - ya) * (1.0 - rho) / np.maximum(1.0 - p, eps)))) + 0.35 * (rho_l - rho0)

            grad = np.empty_like(theta)
            grad[:d] = gw + l1_w
            grad[d : 2 * d] = -gw + l1_w
            grad[2 * d] = float(np.sum(d_nll_dz))
            grad[2 * d + 1] = d_nll_drho
            return nll + pen, grad

        x0 = np.zeros(2 * d + 2, dtype=np.float64)
        pb = float(np.clip(np.mean(ya[aff > 0.5]) if np.any(aff > 0.5) else np.mean(ya), 1e-3, 1.0 - 1e-3))
        x0[2 * d] = math.log(pb / (1.0 - pb))
        x0[2 * d + 1] = rho0
        bounds = [(0.0, None)] * (2 * d) + [(None, None), (-8.0, 2.0)]

        res = minimize(
            obj_and_grad, x0=x0, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-11, "gtol": 1e-7},
        )
        self.coef_ = res.x[:d] - res.x[d : 2 * d]
        self.intercept_ = float(res.x[2 * d])
        self.hero_drop_mult_ = float(expit(res.x[2 * d + 1]))
        self.aff_threshold_ = aff_thresh
        self.classes_ = np.array([0, 1], dtype=np.int32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X, dtype=np.float64)
        s = expit(np.clip(Xa @ self.coef_ + self.intercept_, -20.0, 20.0))
        p1 = np.where(Xa[:, 0] > self.aff_threshold_, s, np.clip(self.hero_drop_mult_ * s, 1e-6, 0.45))
        return np.column_stack([1.0 - p1, p1])


def calibrate_mondrian_oof_conformal(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    X_raw: np.ndarray,
    groups: np.ndarray,
    fold_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    alpha: float = 0.10,
) -> Dict[str, object]:
    is_full_armor = X_raw[:, 7] >= 1.8999
    regimes = np.where(
        X_raw[:, 2] > 0.5, 3, np.where(X_raw[:, 0] < 0.5, 0, np.where(is_full_armor, 2, 1))
    )
    reg_names = {
        0: "Eco_HeroDrop",
        1: "GlassCannon_4700_5699",
        2: "FullArmor_5700_Plus",
        3: "Saved_Carryover",
    }
    covered = np.zeros(len(y_true), dtype=bool)
    set_sizes = np.zeros(len(y_true), dtype=np.int32)
    q_by_reg: Dict[int, List[float]] = {k: [] for k in reg_names}

    for _, va_idx in fold_splits:
        oth = np.ones(len(y_true), dtype=bool)
        oth[va_idx] = False
        va_mask = ~oth
        for r_id in reg_names:
            cal_m = oth & (regimes == r_id)
            val_m = va_mask & (regimes == r_id)
            if not np.any(val_m) or not np.any(cal_m):
                continue
            p_true_cal = np.where(y_true[cal_m] == 1, y_prob[cal_m], 1.0 - y_prob[cal_m])
            s_cal = np.sort(1.0 - p_true_cal)
            n_c = len(s_cal)
            n_clusters = max(1, len(np.unique(groups[cal_m])))
            eff_conf = min(0.985, (1.0 - alpha) + 0.12 / math.sqrt(n_clusters))
            k_idx = min(n_c - 1, max(0, math.ceil((n_c + 1) * eff_conf) - 1))
            q_hat = max(0.5001, float(s_cal[k_idx]))
            q_by_reg[r_id].append(q_hat)

            thresh = 1.0 - q_hat
            inc_1 = y_prob[val_m] >= thresh
            inc_0 = (1.0 - y_prob[val_m]) >= thresh
            covered[val_m] = np.where(y_true[val_m] == 1, inc_1, inc_0)
            set_sizes[val_m] = inc_1.astype(np.int32) + inc_0.astype(np.int32)

    regime_stats = {}
    thresholds_export = {}
    for r_id, r_label in reg_names.items():
        rm = regimes == r_id
        q_mean = float(np.mean(q_by_reg[r_id])) if q_by_reg[r_id] else 0.85
        thresholds_export[r_label] = round(1.0 - q_mean, 4)
        regime_stats[r_label] = {
            "rounds": int(np.sum(rm)),
            "empirical_coverage": round(float(np.mean(covered[rm])), 4) if np.any(rm) else 1.0,
            "singleton_certainty_rate": round(float(np.mean(set_sizes[rm] == 1)), 4) if np.any(rm) else 1.0,
            "inclusion_prob_threshold": round(1.0 - q_mean, 4),
        }

    return {
        "target_confidence": round(1.0 - alpha, 2),
        "overall_empirical_coverage": round(float(np.mean(covered)), 4),
        "overall_singleton_rate": round(float(np.mean(set_sizes == 1)), 4),
        "thresholds": thresholds_export,
        "regimes": regime_stats,
    }


class TacticalTreeAugmenter(BaseEstimator, TransformerMixin):
    def fit(self, X: np.ndarray, y: object = None) -> "TacticalTreeAugmenter": return self
    def transform(self, X: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X, dtype=np.float64)
        eb_l = logit(np.clip(Xa[:, 19], 1e-4, 1.0 - 1e-4)); wsp = Xa[:, 8] - Xa[:, 7]
        hz = (1.0 - Xa[:, 1]) * (1.0 - Xa[:, 2]) * np.maximum(0.0, Xa[:, 8] + 0.30)
        fda = Xa[:, 1] * Xa[:, 3] * Xa[:, 14]; fde = (1.0 - Xa[:, 2]) * Xa[:, 3] * Xa[:, 19]; ac = np.maximum(0.0, Xa[:, 7] - 1.90)
        return np.column_stack([Xa, eb_l, wsp, hz, fda, fde, ac])


class BayesianOperatorProfiler:
    """Strict Nested 5-Fold Dual-Space (Prob + Log-Odds) Ensemble + Distilled Two-Regime JS Surrogate Exporter."""

    def __init__(self, random_state: int = 2026) -> None:
        self.random_state = random_state
        self.fold_encoders: List[FoldEmpiricalBayesEncoder] = []
        self.fold_models: List[Dict[str, object]] = []
        self.model_names: List[str] = ["mono_hist_gbdt", "lgbm_or_gbdt", "mult_herodrop_lr", "sparse_l1_lr"]
        self.weights: np.ndarray = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        self.logit_share: float = 0.50
        self.oof_report: OOFValidationReport | None = None
        self._distilled_surrogate: Dict[str, object] = {}

    def _make_fold_learners(self, seed: int, n_samples: int = 1800) -> Dict[str, object]:
        is_large = n_samples > 3000
        if is_large:
            mono_cst = [1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 1] + [0] * 9 + [1, 0, 1, 1, 1, 0]
        else:
            mono_cst = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, -1, -1, 0, 0, 0, 0, -1, 0, 1, 1] + [0] * 9

        m_gbdt = HistGradientBoostingClassifier(
            max_iter=(300 if is_large else 150),
            learning_rate=0.035,
            max_depth=(6 if is_large else 3),
            max_leaf_nodes=(31 if is_large else 15),
            min_samples_leaf=(20 if is_large else 25),
            l2_regularization=(3.0 if is_large else 4.0),
            monotonic_cst=mono_cst,
            random_state=seed,
        )
        if HAS_LGBM:
            m_second: object = LGBMClassifier(
                n_estimators=(320 if is_large else 150),
                learning_rate=0.028,
                num_leaves=(31 if is_large else 9),
                min_child_samples=(20 if is_large else 25),
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=(0.8 if is_large else 1.2),
                reg_lambda=(2.5 if is_large else 3.5),
                random_state=seed,
                verbose=-1,
                n_jobs=1,
            )
        else:
            m_second = GradientBoostingClassifier(
                n_estimators=(220 if is_large else 130),
                learning_rate=0.035,
                max_depth=(4 if is_large else 3),
                min_samples_leaf=(20 if is_large else 24),
                subsample=0.85,
                random_state=seed,
            )
        if is_large:
            m_gbdt = Pipeline([("aug", TacticalTreeAugmenter()), ("clf", m_gbdt)])
            m_second = Pipeline([("aug", TacticalTreeAugmenter()), ("clf", m_second)])
        m_herodrop = Pipeline([("scaler", StandardScaler()), ("clf", MultiplicativeHeroDropLogistic(C=0.42, l1_share=0.85, max_iter=450))])
        m_sparse = Pipeline([("scaler", StandardScaler()), ("clf", OrthantSparseL1Logistic(C=0.35, max_iter=400))])
        return {
            "mono_hist_gbdt": m_gbdt,
            "lgbm_or_gbdt": m_second,
            "mult_herodrop_lr": m_herodrop,
            "sparse_l1_lr": m_sparse,
        }

    def fit_and_validate_oof(self, records: List[RoundTelemetry]) -> OOFValidationReport:
        dummy_enc = FoldEmpiricalBayesEncoder().fit(records)
        _, y_all, groups_all = _build_features_with_encoder(records, dummy_enc)
        X_placeholder = np.zeros((len(records), 2))
        cv = StratifiedGroupKFold(n_splits=5)

        n_m = len(self.model_names)
        oof_matrix = np.zeros((len(records), n_m), dtype=np.float64)
        X_oof_29 = np.zeros((len(records), 29), dtype=np.float64)
        self.fold_encoders.clear()
        self.fold_models.clear()
        fold_splits = list(cv.split(X_placeholder, y_all, groups_all))

        for fold_idx, (tr_idx, va_idx) in enumerate(fold_splits):
            tr_recs = [records[i] for i in tr_idx]
            va_recs = [records[i] for i in va_idx]

            enc = FoldEmpiricalBayesEncoder(m_smooth=12.0).fit(tr_recs)
            X_tr, y_tr, _ = _build_features_with_encoder(tr_recs, enc, is_train_matrix=True)
            X_va, _, _ = _build_features_with_encoder(va_recs, enc)
            X_oof_29[va_idx] = X_va

            learners = self._make_fold_learners(self.random_state + fold_idx * 17, len(records))
            for m_idx, m_name in enumerate(self.model_names):
                clf = learners[m_name]
                clf.fit(X_tr, y_tr)
                oof_matrix[va_idx, m_idx] = clf.predict_proba(X_va)[:, 1]

            self.fold_encoders.append(enc)
            self.fold_models.append(learners)

        L_matrix = logit(np.clip(oof_matrix, 1e-6, 1.0 - 1e-6))
        oof_pred = np.zeros(len(records), dtype=np.float64)
        fold_w_records: List[np.ndarray] = []
        fold_alpha_records: List[float] = []

        for _, va_idx in fold_splits:
            other_mask = np.ones(len(records), dtype=bool)
            other_mask[va_idx] = False
            P_oth = oof_matrix[other_mask]
            L_oth = L_matrix[other_mask]
            y_oth = y_all[other_mask]

            def nested_dual_loss(params: np.ndarray) -> float:
                w = np.maximum(0.0, params[:n_m])
                w = w / max(float(np.sum(w)), 1e-12)
                alpha_l = float(params[n_m])
                p_prob = P_oth @ w
                p_logit = expit(L_oth @ w)
                pred = np.clip((1.0 - alpha_l) * p_prob + alpha_l * p_logit, 1e-6, 1.0 - 1e-6)
                return float(log_loss(y_oth, pred) + 2.5 * brier_score_loss(y_oth, pred))

            x0 = np.array([*(1.0 / n_m for _ in range(n_m)), 0.50], dtype=np.float64)
            opt = minimize(
                nested_dual_loss,
                x0=x0,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * (n_m + 1),
                constraints={"type": "eq", "fun": lambda z: float(np.sum(z[:n_m])) - 1.0},
                options={"maxiter": 200, "ftol": 1e-9},
            )
            wf = np.maximum(0.0, opt.x[:n_m])
            wf = wf / np.sum(wf)
            af = float(opt.x[n_m])
            fold_w_records.append(wf)
            fold_alpha_records.append(af)

            oof_pred[va_idx] = np.clip(
                (1.0 - af) * (oof_matrix[va_idx] @ wf) + af * expit(L_matrix[va_idx] @ wf),
                1e-6,
                1.0 - 1e-6,
            )

        self.weights = np.mean(fold_w_records, axis=0)
        self.weights = self.weights / np.sum(self.weights)
        self.logit_share = float(np.mean(fold_alpha_records))
        pistol_mask = np.array([r.round_num in (1, 13) and r.prev_op_survived == 0 and r.sniper_credits <= 900 for r in records], dtype=bool)
        if np.any(pistol_mask) and int(np.sum(y_all[pistol_mask])) == 0:
            oof_pred[pistol_mask] = np.minimum(oof_pred[pistol_mask], 1e-4)

        ece, rel_bins = compute_ece_and_bins(y_all, oof_pred, n_bins=10)
        auc_ci, brier_ci = series_bootstrap_ci95(y_all, oof_pred, groups_all, n_boot=1000, seed=self.random_state)

        second_key = "lightgbm" if HAS_LGBM else "sklearn_gbdt"
        w_dict = {
            "mono_hist_gbdt": round(float(self.weights[0]), 4),
            second_key: round(float(self.weights[1]), 4),
            "mult_herodrop_lr": round(float(self.weights[2]), 4),
            "sparse_l1_lr": round(float(self.weights[3]), 4),
        }

        creds_vec = np.array([float(r.sniper_credits) for r in records], dtype=np.float64)
        X_js = np.column_stack([X_oof_29, X_oof_29[:, 5] ** 2, np.maximum(0.0, (creds_vec - 4700.0) / 1000.0), np.maximum(0.0, (creds_vec - 5700.0) / 1000.0), X_oof_29[:, 2] * X_oof_29[:, 3], X_oof_29[:, 0] * X_oof_29[:, 2]])
        def _fit_prob_huber(Xm: np.ndarray, pm: np.ndarray, reg_l2: float = 0.08, delta: float = 0.0025) -> Tuple[np.ndarray, float]:
            sc = StandardScaler().fit(Xm); Xs = sc.transform(Xm)
            zm = logit(np.clip(pm, 1e-5, 1.0 - 1e-5)); sw = (pm * (1.0 - pm)) ** 2 + 1e-3
            rg = Ridge(alpha=0.30, random_state=self.random_state).fit(Xs, zm, sample_weight=sw)
            d_f = Xs.shape[1]; x_init = np.append(rg.coef_.astype(np.float64), float(rg.intercept_))
            def _obj(th: np.ndarray) -> Tuple[float, np.ndarray]:
                wv, bv = th[:d_f], float(th[d_f]); zr = Xs @ wv + bv; zc = np.clip(zr, -15.0, 15.0)
                ph = expit(zc); er = ph - pm; s = np.sqrt(delta * delta + er * er)
                ls = float(np.sum(s - delta)) + 0.5 * reg_l2 * float(np.sum(wv * wv))
                gz = np.where((zr > -15.0) & (zr < 15.0), (er / s) * ph * (1.0 - ph), 0.0)
                return ls, np.append(Xs.T @ gz + reg_l2 * wv, float(np.sum(gz)))
            opt_s = minimize(_obj, x0=x_init, jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-11, "gtol": 1e-7})
            sd = np.where(sc.scale_ > 1e-9, sc.scale_, 1.0); wr = opt_s.x[:d_f] / sd
            return wr, float(opt_s.x[d_f] - np.sum((opt_s.x[:d_f] * sc.mean_) / sd))
        aff_mask = (X_oof_29[:, 0] > 0.5) & (~pistol_mask); eco_np = (~(X_oof_29[:, 0] > 0.5)) & (~pistol_mask)
        w_fb, b_fb = _fit_prob_huber(X_js[~pistol_mask] if np.sum(~pistol_mask) >= 8 else X_js, oof_pred[~pistol_mask] if np.sum(~pistol_mask) >= 8 else oof_pred, 0.12)
        w_ab, b_ab = _fit_prob_huber(X_js[aff_mask], oof_pred[aff_mask], 0.08) if np.sum(aff_mask) >= 8 else (w_fb, b_fb)
        w_eb, b_eb = _fit_prob_huber(X_js[eco_np], oof_pred[eco_np], 0.14) if np.sum(eco_np) >= 8 else (w_fb, b_fb)
        reg_masks = {"Eco_HeroDrop": (X_oof_29[:, 2] <= 0.5) & (X_oof_29[:, 0] < 0.5) & (~pistol_mask), "GlassCannon_4700_5699": (X_oof_29[:, 2] <= 0.5) & (X_oof_29[:, 0] >= 0.5) & (creds_vec < 5700.0) & (~pistol_mask), "FullArmor_5700_Plus": (X_oof_29[:, 2] <= 0.5) & (X_oof_29[:, 0] >= 0.5) & (creds_vec >= 5700.0) & (~pistol_mask), "Saved_Carryover": (X_oof_29[:, 2] > 0.5) & (~pistol_mask)}
        reg_w: Dict[str, List[float]] = {}; reg_b: Dict[str, float] = {}; p_sur_all = np.full(len(records), 1e-4, dtype=np.float64)
        for rk, rmask in reg_masks.items():
            wr_i, br_i = _fit_prob_huber(X_js[rmask], oof_pred[rmask], 0.06 if rk != "Eco_HeroDrop" else 0.12) if int(np.sum(rmask)) >= 12 else ((w_eb, b_eb) if rk == "Eco_HeroDrop" else (w_ab, b_ab))
            reg_w[rk] = [round(float(v), 6) for v in wr_i]; reg_b[rk] = round(float(br_i), 6)
            if np.any(rmask): p_sur_all[rmask] = expit(np.clip(X_js[rmask] @ np.asarray(reg_w[rk], dtype=np.float64) + reg_b[rk], -15.0, 15.0))
        surrogate_mae = round(float(np.mean(np.abs(p_sur_all - oof_pred))), 5)
        conformal_rep = calibrate_mondrian_oof_conformal(y_all, oof_pred, X_oof_29, groups_all, fold_splits, alpha=0.10)
        team_map_def_priors: Dict[str, Dict[str, List[float]]] = {}; sample_base = records[0]
        for tn in sorted({r.team_name for r in records}):
            team_map_def_priors[tn] = {}
            for mn in MAP_LIST:
                pr_eco = dummy_enc.transform_joint_prior(RoundTelemetry(**{**sample_base.__dict__, "team_name": tn, "map_name": mn, "side": "DEF", "round_num": 5, "sniper_credits": 2400, "prev_op_survived": 0}), is_train=False)
                pr_aff = dummy_enc.transform_joint_prior(RoundTelemetry(**{**sample_base.__dict__, "team_name": tn, "map_name": mn, "side": "DEF", "round_num": 5, "sniper_credits": 5500, "prev_op_survived": 0}), is_train=False)
                pr_car = dummy_enc.transform_joint_prior(RoundTelemetry(**{**sample_base.__dict__, "team_name": tn, "map_name": mn, "side": "DEF", "round_num": 5, "sniper_credits": 3400, "prev_op_survived": 1}), is_train=False)
                team_map_def_priors[tn][mn] = [round(pr_eco, 5), round(pr_aff, 5), round(pr_car, 5)]
        self._distilled_surrogate = {"feature_order": "v6_7_1_four_regime_prob_huber_spline_34", "maps": MAP_LIST, "known_teams": self.fold_encoders[0].known_teams, "global_op_prior": round(float(self.fold_encoders[0].global_op), 4), "team_map_def_priors": team_map_def_priors, "distillation_oof_mae": surrogate_mae, "conformal_thresholds": conformal_rep["thresholds"], "weights": reg_w["FullArmor_5700_Plus"], "intercept": reg_b["FullArmor_5700_Plus"], "eco_weights": reg_w["Eco_HeroDrop"], "eco_intercept": reg_b["Eco_HeroDrop"], "regime_weights": reg_w, "regime_intercepts": reg_b}

        self.oof_report = OOFValidationReport(
            n_rounds=int(len(y_all)),
            positive_rate=round(float(np.mean(y_all)), 4),
            oof_roc_auc=round(float(roc_auc_score(y_all, oof_pred)), 5),
            oof_brier=round(float(brier_score_loss(y_all, oof_pred)), 5),
            oof_logloss=round(float(log_loss(y_all, oof_pred)), 5),
            oof_ece=round(ece, 5),
            blend_weight_gbdt=round(float(self.weights[0] + self.weights[1]), 4),
            logit_space_share=round(self.logit_share, 4),
            auc_ci95=auc_ci,
            brier_ci95=brier_ci,
            ensemble_weights=w_dict,
            reliability_bins=rel_bins,
            mondrian_conformal=conformal_rep,
        )
        return self.oof_report

    def predict_round_threat(self, sample_round: RoundTelemetry) -> float:
        if sample_round.round_num in (1, 13) and sample_round.prev_op_survived == 0 and sample_round.sniper_credits <= 900:
            return 1e-4
        fold_preds = []
        for enc, learners in zip(self.fold_encoders, self.fold_models):
            X_s, _, _ = _build_features_with_encoder([sample_round], enc)
            p_vec = np.clip(
                np.array([learners[m].predict_proba(X_s)[0, 1] for m in self.model_names], dtype=np.float64),
                1e-6,
                1.0 - 1e-6,
            )
            p_prob = float(p_vec @ self.weights)
            p_log = float(expit(logit(p_vec) @ self.weights))
            fold_preds.append((1.0 - self.logit_share) * p_prob + self.logit_share * p_log)
        return float(np.clip(np.mean(fold_preds), 0.0, 1.0))

    def export_client_js_surrogate(self) -> Dict[str, object]:
        return dict(self._distilled_surrogate)

    def profile_team_on_map(
        self, records: List[RoundTelemetry], team_name: str, map_name: str, side: str = "DEF"
    ) -> Dict[str, object]:
        subset = [r for r in records if r.team_name == team_name and r.map_name == map_name and r.side == side]
        op_rounds = [r for r in subset if r.operator_fielded == 1]
        corridors = MAP_SCHEMATICS[map_name]["corridors"]

        counts = {c.corridor_id: 0 for c in corridors}
        fk_counts = {c.corridor_id: 0 for c in corridors}
        angles_by_c: Dict[str, List[float]] = {c.corridor_id: [] for c in corridors}
        xy_by_c: Dict[str, List[Tuple[float, float]]] = {c.corridor_id: [] for c in corridors}

        for r in op_rounds:
            if r.hold_corridor_id in counts:
                counts[r.hold_corridor_id] += 1
                fk_counts[r.hold_corridor_id] += r.opening_kill_by_op
                angles_by_c[r.hold_corridor_id].append(r.hold_angle_deg)
                xy_by_c[r.hold_corridor_id].append((r.hold_x, r.hold_y))

        denom = len(op_rounds) + len(corridors) * 1.0
        corridor_profiles: List[Dict[str, object]] = []
        for c in corridors:
            cid = c.corridor_id
            post_prob = (counts[cid] + 1.0) / denom
            fk_rate = (fk_counts[cid] + 0.5 * c.base_lethality) / (counts[cid] + 1.5)

            if angles_by_c[cid]:
                rads = np.radians(angles_by_c[cid])
                mean_sin = float(np.mean(np.sin(rads)))
                mean_cos = float(np.mean(np.cos(rads)))
                mean_deg = float(math.degrees(math.atan2(mean_sin, mean_cos)))
                r_bar = math.hypot(mean_cos, mean_sin)
                pts = np.asarray(xy_by_c[cid], dtype=float)
                cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
            else:
                dx = c.target_xy[0] - c.anchor_xy[0]
                dy = c.target_xy[1] - c.anchor_xy[1]
                mean_deg = float(math.degrees(math.atan2(dy, dx)))
                r_bar = 0.92
                cx, cy = c.anchor_xy

            expected_threat = post_prob * fk_rate
            corridor_profiles.append(
                {
                    "corridor_id": cid,
                    "callout_from": c.callout_from,
                    "callout_to": c.callout_to,
                    "anchor_xy": [round(cx, 2), round(cy, 2)],
                    "target_xy": [round(c.target_xy[0], 2), round(c.target_xy[1], 2)],
                    "sample_op_rounds": counts[cid],
                    "posterior_presence_share": round(post_prob, 4),
                    "opening_kill_conversion": round(fk_rate, 4),
                    "expected_uncontested_fk_ev": round(expected_threat, 4),
                    "mean_hold_angle_deg": round(mean_deg, 2),
                    "angular_concentration_r": round(r_bar, 4),
                }
            )

        corridor_profiles.sort(key=lambda d: float(d["expected_uncontested_fk_ev"]), reverse=True)
        contact_times = [r.first_contact_sec for r in op_rounds]
        early_15s_hazard = (
            float(np.mean([1.0 if t <= 15.0 else 0.0 for t in contact_times])) if contact_times else 0.45
        )
        median_contact = float(np.median(contact_times)) if contact_times else 13.5
        p20_contact = float(np.percentile(contact_times, 20.0)) if contact_times else 9.2

        return {
            "team_name": team_name,
            "map_name": map_name,
            "side": side,
            "total_side_rounds": len(subset),
            "total_op_rounds": len(op_rounds),
            "empirical_op_rate": round(len(op_rounds) / max(1, len(subset)), 4),
            "early_15s_peek_hazard": round(early_15s_hazard, 4),
            "p20_first_contact_sec": round(p20_contact, 2),
            "median_first_contact_sec": round(median_contact, 2),
            "corridors": corridor_profiles,
        }
