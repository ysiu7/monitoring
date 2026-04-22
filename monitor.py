"""ModelMonitor — monitoring modeli z rozdzieleniem input-time i outcome-time."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

try:
    from evidently import Dataset, DataDefinition, Report
    from evidently.metrics import ValueDrift

    EVIDENTLY_AVAILABLE = True
except Exception:
    EVIDENTLY_AVAILABLE = False


def _load(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Plik nie istnieje: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Nieobsługiwany format: {path.suffix}")


def _safe_mean(x):
    s = pd.Series(x).dropna()
    return float(s.mean()) if len(s) else float("nan")


def _safe_rate(df, col):
    if df is None or len(df) == 0 or col not in df.columns:
        return float("nan")
    return _safe_mean(df[col])


class ModelMonitor:
    def __init__(self, name: str, cfg: dict):
        self.name = name
        self.cfg = cfg
        self.task = cfg["task"]
        self.ref_df = _load(cfg["reference_path"])
        self.cur_df = _load(cfg["current_path"])
        self.features = cfg["features"]
        self.summary_input = {}
        self.summary_outcome = {}
        self.summary = {}
        self.evidently_input = {}
        self.drift_stats = self._compute_feature_drift()
        self.n_drifted = sum(1 for d in self.drift_stats.values() if d["drift"])
        self._compute_input_monitoring()
        self._compute_outcome_monitoring()
        self._build_legacy_summary()

    def _compute_feature_drift(self):
        stats = {}
        for feat in self.features:
            if feat in self.ref_df.columns and feat in self.cur_df.columns:
                stat, pval = ks_2samp(
                    self.ref_df[feat].dropna(), self.cur_df[feat].dropna()
                )
                stats[feat] = {
                    "ks_stat": round(float(stat), 4),
                    "p_value": round(float(pval), 4),
                    "drift": bool(pval < 0.05),
                }
        return stats

    def _observed_slice(self, df):
        col = self.cfg.get("outcome_observed_col")
        if col and col in df.columns:
            return df[df[col] == 1].copy()
        return df.copy()

    def _score_drift(self, score_col):
        if score_col not in self.ref_df.columns or score_col not in self.cur_df.columns:
            return {"ks_stat": float("nan"), "p_value": float("nan"), "drift": False}
        stat, pval = ks_2samp(
            self.ref_df[score_col].dropna(), self.cur_df[score_col].dropna()
        )
        return {
            "ks_stat": round(float(stat), 4),
            "p_value": round(float(pval), 4),
            "drift": bool(pval < 0.05),
        }

    def _run_evidently_value_drift(self, columns):
        if not EVIDENTLY_AVAILABLE:
            return {}
        usable = [
            c for c in columns if c in self.ref_df.columns and c in self.cur_df.columns
        ]
        if not usable:
            return {}
        try:
            data_def = DataDefinition(numerical_columns=usable)
            ref_ds = Dataset.from_pandas(self.ref_df[usable], data_definition=data_def)
            cur_ds = Dataset.from_pandas(self.cur_df[usable], data_definition=data_def)
            report = Report([ValueDrift(column=c) for c in usable])
            snap = report.run(reference_data=ref_ds, current_data=cur_ds)
            return {"metrics": snap.metric_results}
        except Exception:
            return {}

    def _compute_input_monitoring(self):
        if self.task == "binary":
            self._compute_binary_input()
        else:
            self._compute_uplift_input()

    def _compute_outcome_monitoring(self):
        if self.task == "binary":
            self._compute_binary_outcome()
        else:
            self._compute_uplift_outcome()

    def _compute_binary_input(self):
        pred = self.cfg["prediction_col"]
        sc = self.cfg["score_col"]
        threshold = self.cfg.get("decision_threshold", 0.5)
        score_drift = self._score_drift(sc)
        self.evidently_input = self._run_evidently_value_drift(self.features + [sc])
        self.summary_input = {
            "n_features": len(self.features),
            "n_drifted": self.n_drifted,
            "has_drift": self.n_drifted > 0,
            "score_drift": score_drift,
            "volume_ref": int(len(self.ref_df)),
            "volume_cur": int(len(self.cur_df)),
            "pred_positive_rate_ref": _safe_rate(self.ref_df, pred),
            "pred_positive_rate_cur": _safe_rate(self.cur_df, pred),
            "score_mean_ref": _safe_mean(self.ref_df[sc]),
            "score_mean_cur": _safe_mean(self.cur_df[sc]),
            "share_above_threshold_ref": float((self.ref_df[sc] >= threshold).mean()),
            "share_above_threshold_cur": float((self.cur_df[sc] >= threshold).mean()),
            "missing_rate_cur": float(self.cur_df[self.features].isna().mean().mean())
            if self.features
            else 0.0,
            "alerts": (["feature drift"] if self.n_drifted > 0 else [])
            + (["score drift"] if score_drift["drift"] else []),
        }

    def _compute_binary_outcome(self):
        tgt = self.cfg["target"]
        pred = self.cfg["prediction_col"]
        sc = self.cfg["score_col"]
        cur_obs = self._observed_slice(self.cur_df)
        ref_obs = self._observed_slice(self.ref_df)
        self.outcome_cur_df = cur_obs
        self.outcome_ref_df = ref_obs
        coverage_cur = len(cur_obs) / len(self.cur_df) if len(self.cur_df) else 0.0
        coverage_ref = len(ref_obs) / len(self.ref_df) if len(self.ref_df) else 0.0

        if len(cur_obs) == 0:
            self.summary_outcome = {
                "outcome_coverage_ref": coverage_ref,
                "outcome_coverage_cur": coverage_cur,
                "alerts": ["no observed outcomes"],
            }
            self.ref_metrics = {}
            self.cm = np.array([[0, 0], [0, 0]])
            self.fpr, self.tpr, self.prec_curve, self.rec_curve = (
                [0, 1],
                [0, 1],
                [1, 0],
                [0, 1],
            )
            self.roc_auc_val = float("nan")
            self.score_0 = pd.Series(dtype=float)
            self.score_1 = pd.Series(dtype=float)
            return

        self.cm = confusion_matrix(cur_obs[tgt], cur_obs[pred], labels=[0, 1])
        self.fpr, self.tpr, _ = roc_curve(cur_obs[tgt], cur_obs[sc])
        self.roc_auc_val = auc(self.fpr, self.tpr)
        self.prec_curve, self.rec_curve, _ = precision_recall_curve(
            cur_obs[tgt], cur_obs[sc]
        )
        self.score_0 = cur_obs[cur_obs[tgt] == 0][sc]
        self.score_1 = cur_obs[cur_obs[tgt] == 1][sc]

        self.ref_metrics = {
            "accuracy": round(accuracy_score(ref_obs[tgt], ref_obs[pred]), 4)
            if len(ref_obs)
            else float("nan"),
            "f1": round(f1_score(ref_obs[tgt], ref_obs[pred], zero_division=0), 4)
            if len(ref_obs)
            else float("nan"),
            "precision": round(
                precision_score(ref_obs[tgt], ref_obs[pred], zero_division=0), 4
            )
            if len(ref_obs)
            else float("nan"),
            "recall": round(
                recall_score(ref_obs[tgt], ref_obs[pred], zero_division=0), 4
            )
            if len(ref_obs)
            else float("nan"),
            "roc_auc": round(roc_auc_score(ref_obs[tgt], ref_obs[sc]), 4)
            if len(ref_obs) and len(ref_obs[tgt].unique()) > 1
            else float("nan"),
        }

        acc = round(accuracy_score(cur_obs[tgt], cur_obs[pred]), 4)
        f1 = round(f1_score(cur_obs[tgt], cur_obs[pred], zero_division=0), 4)
        prec = round(precision_score(cur_obs[tgt], cur_obs[pred], zero_division=0), 4)
        rec = round(recall_score(cur_obs[tgt], cur_obs[pred], zero_division=0), 4)
        rauc = (
            round(roc_auc_score(cur_obs[tgt], cur_obs[sc]), 4)
            if len(cur_obs[tgt].unique()) > 1
            else float("nan")
        )
        thresh = self.cfg.get("thresholds", {})
        self.summary_outcome = {
            "accuracy": acc,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "roc_auc": rauc,
            "outcome_coverage_ref": coverage_ref,
            "outcome_coverage_cur": coverage_cur,
            "target_rate_ref": _safe_rate(ref_obs, tgt),
            "target_rate_cur": _safe_rate(cur_obs, tgt),
            "alerts": (["accuracy"] if acc < thresh.get("accuracy", 0) else [])
            + (["f1"] if f1 < thresh.get("f1", 0) else [])
            + (
                ["roc_auc"]
                if pd.notna(rauc) and rauc < thresh.get("roc_auc", 0)
                else []
            ),
        }

    def _compute_uplift_input(self):
        sc = self.cfg["uplift_score_col"]
        threshold = self.cfg.get("decision_threshold", 0.5)
        score_drift = self._score_drift(sc)
        self.evidently_input = self._run_evidently_value_drift(self.features + [sc])
        self.summary_input = {
            "n_features": len(self.features),
            "n_drifted": self.n_drifted,
            "has_drift": self.n_drifted > 0,
            "score_drift": score_drift,
            "volume_ref": int(len(self.ref_df)),
            "volume_cur": int(len(self.cur_df)),
            "score_mean_ref": _safe_mean(self.ref_df[sc]),
            "score_mean_cur": _safe_mean(self.cur_df[sc]),
            "score_q10_ref": float(self.ref_df[sc].quantile(0.1)),
            "score_q50_ref": float(self.ref_df[sc].quantile(0.5)),
            "score_q90_ref": float(self.ref_df[sc].quantile(0.9)),
            "score_q10_cur": float(self.cur_df[sc].quantile(0.1)),
            "score_q50_cur": float(self.cur_df[sc].quantile(0.5)),
            "score_q90_cur": float(self.cur_df[sc].quantile(0.9)),
            "share_above_threshold_ref": float((self.ref_df[sc] >= threshold).mean()),
            "share_above_threshold_cur": float((self.cur_df[sc] >= threshold).mean()),
            "recommended_treat_ref": int((self.ref_df[sc] >= threshold).sum()),
            "recommended_treat_cur": int((self.cur_df[sc] >= threshold).sum()),
            "recommended_control_ref": int((self.ref_df[sc] < threshold).sum()),
            "recommended_control_cur": int((self.cur_df[sc] < threshold).sum()),
            "missing_rate_cur": float(self.cur_df[self.features].isna().mean().mean())
            if self.features
            else 0.0,
            "alerts": (["feature drift"] if self.n_drifted > 0 else [])
            + (["uplift score drift"] if score_drift["drift"] else []),
        }

    def _compute_uplift_outcome(self):
        trt = self.cfg["treatment_col"]
        out = self.cfg["outcome_col"]
        sc = self.cfg["uplift_score_col"]
        threshold = self.cfg.get("decision_threshold", 0.5)
        cur_obs = self._observed_slice(self.cur_df)
        ref_obs = self._observed_slice(self.ref_df)
        self.outcome_cur_df = cur_obs
        self.outcome_ref_df = ref_obs
        coverage_cur = len(cur_obs) / len(self.cur_df) if len(self.cur_df) else 0.0
        coverage_ref = len(ref_obs) / len(self.ref_df) if len(self.ref_df) else 0.0
        self.score_treat_ref = self.ref_df[self.ref_df[trt] == 1][sc]
        self.score_ctrl_ref = self.ref_df[self.ref_df[trt] == 0][sc]
        self.score_treat_cur = self.cur_df[self.cur_df[trt] == 1][sc]
        self.score_ctrl_cur = self.cur_df[self.cur_df[trt] == 0][sc]
        self.closed_decile_df = self._compute_uplift_closed_deciles(cur_obs)

        if len(cur_obs) == 0:
            self.summary_outcome = {
                "outcome_coverage_ref": coverage_ref,
                "outcome_coverage_cur": coverage_cur,
                "alerts": ["no observed outcomes"],
            }
            return

        policy_treat_cur = cur_obs[cur_obs[sc] >= threshold]
        policy_ctrl_cur = cur_obs[cur_obs[sc] < threshold]
        policy_treat_ref = ref_obs[ref_obs[sc] >= threshold]
        obs_rate = round(_safe_rate(cur_obs, out), 4)
        treat_rate = round(_safe_rate(cur_obs, trt), 4)
        policy_treat_outcome = round(_safe_rate(policy_treat_cur, out), 4)
        policy_ctrl_outcome = round(_safe_rate(policy_ctrl_cur, out), 4)
        realized_gap = (
            round(policy_treat_outcome - policy_ctrl_outcome, 4)
            if pd.notna(policy_treat_outcome) and pd.notna(policy_ctrl_outcome)
            else float("nan")
        )
        thresh_cfg = self.cfg.get("thresholds", {})
        self.summary_outcome = {
            "outcome_coverage_ref": coverage_ref,
            "outcome_coverage_cur": coverage_cur,
            "observed_outcome_rate": obs_rate,
            "realized_treatment_rate": treat_rate,
            "policy_treat_outcome_rate": policy_treat_outcome,
            "policy_control_outcome_rate": policy_ctrl_outcome,
            "realized_policy_gap": realized_gap,
            "policy_treat_share_cur": len(policy_treat_cur) / len(cur_obs)
            if len(cur_obs)
            else float("nan"),
            "policy_treat_share_ref": len(policy_treat_ref) / len(ref_obs)
            if len(ref_obs)
            else float("nan"),
            "alerts": (
                ["low observed outcome"]
                if pd.notna(obs_rate)
                and obs_rate < thresh_cfg.get("observed_outcome_min", 0)
                else []
            ),
        }

    def _compute_uplift_closed_deciles(self, df):
        if df is None or len(df) == 0:
            return pd.DataFrame(
                columns=["decile", "n", "outcome_rate", "treatment_rate", "score_mean"]
            )
        sc = self.cfg["uplift_score_col"]
        out = self.cfg["outcome_col"]
        trt = self.cfg["treatment_col"]
        x = df.copy()
        x["decile"] = pd.qcut(
            x[sc], q=min(10, x[sc].nunique()), labels=False, duplicates="drop"
        )
        rows = []
        for d, grp in x.groupby("decile"):
            rows.append(
                {
                    "decile": int(d) + 1,
                    "n": int(len(grp)),
                    "outcome_rate": _safe_rate(grp, out),
                    "treatment_rate": _safe_rate(grp, trt),
                    "score_mean": _safe_mean(grp[sc]),
                }
            )
        return pd.DataFrame(rows)

    def _build_legacy_summary(self):
        self.summary = {
            **self.summary_input,
            **self.summary_outcome,
            "has_drift": self.summary_input.get("has_drift", False),
            "alerts": self.summary_input.get("alerts", [])
            + self.summary_outcome.get("alerts", []),
        }
