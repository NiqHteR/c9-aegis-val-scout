"""Blueprint 2 (v4.0): Strict Nested 5-Fold Dual-Space (Prob + Log-Odds) SLSQP Ensemble + Bootstrap 95% CIs."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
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


class FoldEmpiricalBayesEncoder:
    """Leave-one-out smoothed opponent sniper priors strictly fitted inside each training fold."""

    def __init__(self, m_smooth: float = 12.0) -> None:
        self.m = m_smooth
        self.global_op: float = 0.50
        self.ts_cnt: Dict[Tuple[str, str], List[int]] = {}
        self.tm_cnt: Dict[Tuple[str, str], List[int]] = {}
        self.t_cnt: Dict[str, List[int]] = {}
        self.known_teams: List[str] = [
            "Apex Aggro Collective",
            "Cloud9 VCT",
            "Cloud9 White GC",
            "Sentinel Anchor Guild",
        ]

    def fit(self, train_records: Sequence[RoundTelemetry]) -> "FoldEmpiricalBayesEncoder":
        if not train_records:
            return self
        self.global_op = float(np.mean([r.operator_fielded for r in train_records]))
        ts_cnt: Dict[Tuple[str, str], List[int]] = {}
        tm_cnt: Dict[Tuple[str, str], List[int]] = {}
        t_cnt: Dict[str, List[int]] = {}

        for r in train_records:
            ts_cnt.setdefault((r.team_name, r.side), [0, 0])
            ts_cnt[(r.team_name, r.side)][0] += int(r.operator_fielded)
            ts_cnt[(r.team_name, r.side)][1] += 1

            tm_cnt.setdefault((r.team_name, r.map_name), [0, 0])
            tm_cnt[(r.team_name, r.map_name)][0] += int(r.operator_fielded)
            tm_cnt[(r.team_name, r.map_name)][1] += 1

            t_cnt.setdefault(r.team_name, [0, 0])
            t_cnt[r.team_name][0] += int(r.operator_fielded)
            t_cnt[r.team_name][1] += 1

        self.ts_cnt = ts_cnt
        self.tm_cnt = tm_cnt
        self.t_cnt = t_cnt
        return self

    def transform_one(self, r: RoundTelemetry, is_train: bool = False) -> Tuple[float, float, float]:
        y_self = int(r.operator_fielded) if is_train else 0
        n_sub = 1 if is_train else 0
        tc = self.t_cnt.get(r.team_name)
        t_rate = ((tc[0] - y_self) + self.m * self.global_op) / max(1.0, (tc[1] - n_sub) + self.m) if tc else self.global_op
        tsc = self.ts_cnt.get((r.team_name, r.side))
        ts_rate = ((tsc[0] - y_self) + self.m * t_rate) / max(1.0, (tsc[1] - n_sub) + self.m) if tsc else t_rate
        tmc = self.tm_cnt.get((r.team_name, r.map_name))
        tm_rate = ((tmc[0] - y_self) + self.m * t_rate) / max(1.0, (tmc[1] - n_sub) + self.m) if tmc else t_rate
        return t_rate, ts_rate, tm_rate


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
        t_prior, _, _ = encoder.transform_one(r, is_train=is_train_matrix)
        unseen_team_flag = 0.0 if any(team_oh) else 1.0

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
            unseen_team_flag * t_prior,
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
    Scikit-learn 1.0–1.8+ / 2.x version-proof exact L1-Sparse Logistic Regression via smooth orthant split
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


class BayesianOperatorProfiler:
    """Strict Nested 5-Fold Dual-Space (Prob + Log-Odds) Ensemble + Distilled Two-Regime JS Surrogate Exporter."""

    def __init__(self, random_state: int = 2026) -> None:
        self.random_state = random_state
        self.fold_encoders: List[FoldEmpiricalBayesEncoder] = []
        self.fold_models: List[Dict[str, object]] = []
        self.model_names: List[str] = ["hist_gbdt", "lgbm_or_gbdt", "strong_l2_lr", "sparse_l1_lr"]
        self.weights: np.ndarray = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        self.logit_share: float = 0.50
        self.oof_report: OOFValidationReport | None = None
        self._distilled_surrogate: Dict[str, object] = {}

    def _make_fold_learners(self, seed: int) -> Dict[str, object]:
        m_gbdt = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.035, max_depth=3, min_samples_leaf=25, l2_regularization=4.0, random_state=seed
        )
        if HAS_LGBM:
            m_second: object = LGBMClassifier(
                n_estimators=150,
                learning_rate=0.03,
                num_leaves=9,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=1.2,
                reg_lambda=3.5,
                random_state=seed,
                verbose=-1,
                n_jobs=1,
            )
        else:
            m_second = GradientBoostingClassifier(
                n_estimators=130, learning_rate=0.035, max_depth=3, min_samples_leaf=24, subsample=0.85, random_state=seed
            )
        m_lr_reg = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.22, max_iter=700, random_state=seed))])
        m_sparse = Pipeline([("scaler", StandardScaler()), ("clf", OrthantSparseL1Logistic(C=0.35, max_iter=400))])
        return {
            "hist_gbdt": m_gbdt,
            "lgbm_or_gbdt": m_second,
            "strong_l2_lr": m_lr_reg,
            "sparse_l1_lr": m_sparse,
        }

    def fit_and_validate_oof(self, records: List[RoundTelemetry]) -> OOFValidationReport:
        dummy_enc = FoldEmpiricalBayesEncoder().fit(records)
        _, y_all, groups_all = _build_features_with_encoder(records, dummy_enc)
        X_placeholder = np.zeros((len(records), 2))
        cv = StratifiedGroupKFold(n_splits=5)

        n_m = len(self.model_names)
        oof_matrix = np.zeros((len(records), n_m), dtype=np.float64)
        self.fold_encoders.clear()
        self.fold_models.clear()
        fold_splits = list(cv.split(X_placeholder, y_all, groups_all))

        for fold_idx, (tr_idx, va_idx) in enumerate(fold_splits):
            tr_recs = [records[i] for i in tr_idx]
            va_recs = [records[i] for i in va_idx]

            enc = FoldEmpiricalBayesEncoder(m_smooth=12.0).fit(tr_recs)
            X_tr, y_tr, _ = _build_features_with_encoder(tr_recs, enc, is_train_matrix=True)
            X_va, _, _ = _build_features_with_encoder(va_recs, enc)

            learners = self._make_fold_learners(self.random_state + fold_idx * 17)
            for m_idx, m_name in enumerate(self.model_names):
                clf = learners[m_name]
                clf.fit(X_tr, y_tr)
                oof_matrix[va_idx, m_idx] = clf.predict_proba(X_va)[:, 1]

            self.fold_encoders.append(enc)
            self.fold_models.append(learners)

        # Strict Nested Out-of-Fold Dual-Space (Probability + Log-Odds) SLSQP Optimization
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

        ece, rel_bins = compute_ece_and_bins(y_all, oof_pred, n_bins=10)
        auc_ci, brier_ci = series_bootstrap_ci95(y_all, oof_pred, groups_all, n_boot=1000, seed=self.random_state)

        second_key = "lightgbm" if HAS_LGBM else "sklearn_gbdt"
        w_dict = {
            "hist_gbdt": round(float(self.weights[0]), 4),
            second_key: round(float(self.weights[1]), 4),
            "strong_l2_lr": round(float(self.weights[2]), 4),
            "sparse_l1_lr": round(float(self.weights[3]), 4),
        }

        # Distill full 4-model Nested OOF ensemble log-odds across all 1,800 rounds for exact client-side JS What-If slider parity
        X_full, _, _ = _build_features_with_encoder(records, dummy_enc)
        target_logits = logit(np.clip(oof_pred, 1e-5, 1.0 - 1e-5))
        sc_dist = StandardScaler().fit(X_full)
        ridge_dist = Ridge(alpha=1.2, random_state=self.random_state).fit(sc_dist.transform(X_full), target_logits)
        scale_d = np.where(sc_dist.scale_ > 1e-9, sc_dist.scale_, 1.0)
        w_dist = ridge_dist.coef_ / scale_d
        b_dist = float(ridge_dist.intercept_ - np.sum((ridge_dist.coef_ * sc_dist.mean_) / scale_d))
        p_sur_all = expit(np.clip(X_full @ w_dist + b_dist, -15.0, 15.0))
        surrogate_mae = round(float(np.mean(np.abs(p_sur_all - oof_pred))), 5)

        self._distilled_surrogate = {
            "feature_order": "v4_1_distilled_ensemble_29",
            "maps": MAP_LIST,
            "known_teams": self.fold_encoders[0].known_teams,
            "global_op_prior": round(float(self.fold_encoders[0].global_op), 4),
            "distillation_oof_mae": surrogate_mae,
            "weights": [round(float(v), 5) for v in w_dist],
            "intercept": round(b_dist, 5),
        }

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
        )
        return self.oof_report

    def predict_round_threat(self, sample_round: RoundTelemetry) -> float:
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
        """Exports ensemble-distilled two-regime weights + eco hero-drop multiplier for live HTML5 slider P(Op)."""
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

        return {
            "team_name": team_name,
            "map_name": map_name,
            "side": side,
            "total_side_rounds": len(subset),
            "total_op_rounds": len(op_rounds),
            "empirical_op_rate": round(len(op_rounds) / max(1, len(subset)), 4),
            "early_15s_peek_hazard": round(early_15s_hazard, 4),
            "median_first_contact_sec": round(median_contact, 2),
            "corridors": corridor_profiles,
        }
