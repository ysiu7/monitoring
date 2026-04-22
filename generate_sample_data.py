"""
Generuje przykładowe dane dla wszystkich modeli w rejestrze.
Uruchom raz przed pierwszym startem dashboardu.

Nowa wersja dodaje kolumnę `outcome_observed`, dzięki której
dashboard może rozdzielać metryki:
- input-time  (znane w chwili scoringu),
- outcome-time (znane po domknięciu okna obserwacji).

Zastąp te dane własnymi plikami .parquet lub .csv —
wystarczy zaktualizować ścieżki w config.py.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

np.random.seed(42)


# ── HELPERS ────────────────────────────────────────────────────────


def _make_binary_df(
    X,
    y,
    cols,
    model,
    drift_idx=None,
    drift_amt=1.8,
    observed_share=0.70,
    decision_threshold=0.50,
    seed=123,
):
    rng = np.random.RandomState(seed)
    Xd = X.copy()

    if drift_idx:
        for i in drift_idx:
            Xd[:, i] += rng.normal(drift_amt, 0.4, len(Xd))

    df = pd.DataFrame(Xd, columns=cols)
    df["target"] = y
    df["score"] = model.predict_proba(Xd)[:, 1]
    df["prediction"] = (df["score"] >= decision_threshold).astype(int)
    df["outcome_observed"] = (rng.rand(len(df)) < observed_share).astype(int)
    return df


def _gen_uplift(
    n,
    drift=False,
    seed=99,
    observed_share=0.65,
    decision_threshold=0.50,
):
    rng = np.random.RandomState(seed)

    age = rng.normal(38, 12, n)
    tenure = rng.exponential(24, n)
    spend = rng.lognormal(4, 1, n) + (rng.normal(1.2, 0.4, n) if drift else 0)
    logins = np.clip(
        rng.poisson(5, n) - (rng.poisson(1, n) if drift else 0),
        0,
        30,
    ).astype(float)
    segment = rng.randint(1, 5, n).astype(float)

    raw_score = (
        0.35 * logins / 30
        + 0.35 * (spend - spend.min()) / (spend.max() - spend.min() + 1e-9)
        + 0.30 * (5 - segment) / 4
        + rng.normal(0, 0.04, n)
    )
    uplift_score = np.clip(raw_score, 0, 1)

    # Symulujemy wdrożoną politykę progową:
    # treat tylko dla klientów z uplift_score >= threshold.
    treatment = (uplift_score >= decision_threshold).astype(int)

    p_base = 0.09 + 0.005 * logins
    p_treat = np.clip(p_base + 0.10 - 0.01 * (segment == 4), 0, 1)
    p = np.where(treatment == 1, p_treat, p_base)
    outcome = rng.binomial(1, p, n)

    # Nie wszystkie rekordy mają już znany outcome.
    outcome_observed = (rng.rand(n) < observed_share).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "tenure": tenure,
            "spend_30d": spend,
            "logins_7d": logins,
            "segment": segment,
            "treatment": treatment,
            "outcome": outcome,
            "uplift_score": uplift_score,
            "outcome_observed": outcome_observed,
        }
    )


# ── CHURN PREDICTION (binary) ──────────────────────────────────────
print("Generuję dane: Churn Prediction...")

X, y = make_classification(
    n_samples=1200,
    n_features=5,
    n_informative=3,
    n_redundant=1,
    flip_y=0.05,
    random_state=42,
)
model_churn = LogisticRegression(max_iter=500).fit(X[:600], y[:600])

COLS_CHURN = [
    "tenure_months",
    "monthly_charges",
    "num_products",
    "support_calls",
    "satisfaction",
]

ref = _make_binary_df(
    X[:600],
    y[:600],
    COLS_CHURN,
    model_churn,
    observed_share=1.00,
    decision_threshold=0.50,
    seed=1,
)
cur = _make_binary_df(
    X[600:],
    y[600:],
    COLS_CHURN,
    model_churn,
    drift_idx=[1, 3],
    drift_amt=1.8,
    observed_share=0.68,
    decision_threshold=0.50,
    seed=2,
)

ref.to_parquet(DATA_DIR / "churn_reference.parquet", index=False)
cur.to_parquet(DATA_DIR / "churn_current.parquet", index=False)

ref_obs = ref[ref["outcome_observed"] == 1]
cur_obs = cur[cur["outcome_observed"] == 1]

print(
    f"  ref acc(closed)={(ref_obs.target == ref_obs.prediction).mean():.3f}  "
    f"cur acc(closed)={(cur_obs.target == cur_obs.prediction).mean():.3f}  "
    f"coverage_cur={cur['outcome_observed'].mean():.2%}  "
    f"drift_feats=monthly_charges,support_calls"
)


# ── FRAUD DETECTION (binary, imbalanced) ───────────────────────────
print("Generuję dane: Fraud Detection...")

X2, y2 = make_classification(
    n_samples=2000,
    n_features=5,
    n_informative=3,
    n_redundant=1,
    weights=[0.96, 0.04],
    flip_y=0.01,
    random_state=7,
)
model_fraud = LogisticRegression(max_iter=500, class_weight="balanced").fit(
    X2[:1000], y2[:1000]
)

COLS_FRAUD = [
    "amount",
    "hour_of_day",
    "merchant_cat",
    "distance_km",
    "prev_txn_gap",
]

ref2 = _make_binary_df(
    X2[:1000],
    y2[:1000],
    COLS_FRAUD,
    model_fraud,
    observed_share=1.00,
    decision_threshold=0.50,
    seed=3,
)
cur2 = _make_binary_df(
    X2[1000:],
    y2[1000:],
    COLS_FRAUD,
    model_fraud,
    drift_idx=[0, 4],
    drift_amt=1.2,
    observed_share=0.61,
    decision_threshold=0.50,
    seed=4,
)

ref2.to_parquet(DATA_DIR / "fraud_reference.parquet", index=False)
cur2.to_parquet(DATA_DIR / "fraud_current.parquet", index=False)

ref2_obs = ref2[ref2["outcome_observed"] == 1]
cur2_obs = cur2[cur2["outcome_observed"] == 1]

print(
    f"  ref f1(closed)={f1_score(ref2_obs.target, ref2_obs.prediction):.3f}  "
    f"cur f1(closed)={f1_score(cur2_obs.target, cur2_obs.prediction):.3f}  "
    f"coverage_cur={cur2['outcome_observed'].mean():.2%}  "
    f"drift_feats=amount,prev_txn_gap"
)


# ── PROMO UPLIFT (policy-threshold deployment sample) ─────────────
print("Generuję dane: Promo Uplift...")

ref3 = _gen_uplift(
    1200,
    drift=False,
    seed=99,
    observed_share=1.00,
    decision_threshold=0.50,
)
cur3 = _gen_uplift(
    1000,
    drift=True,
    seed=77,
    observed_share=0.58,
    decision_threshold=0.50,
)

ref3.to_parquet(DATA_DIR / "uplift_reference.parquet", index=False)
cur3.to_parquet(DATA_DIR / "uplift_current.parquet", index=False)

for tag, df in [("ref", ref3), ("cur", cur3)]:
    closed = df[df["outcome_observed"] == 1]
    treat = closed[closed["treatment"] == 1]
    ctrl = closed[closed["treatment"] == 0]

    obs_rate = closed["outcome"].mean() if len(closed) else float("nan")
    policy_gap = (
        treat["outcome"].mean() - ctrl["outcome"].mean()
        if len(treat) and len(ctrl)
        else float("nan")
    )

    print(
        f"  {tag} observed_outcome={obs_rate:.4f}  "
        f"policy_gap(closed)={policy_gap:.4f}  "
        f"coverage={df['outcome_observed'].mean():.2%}  "
        f"share_treat={(df['treatment'] == 1).mean():.2%}"
    )

print(f"\n✓ Zapisano 6 plików Parquet w: {DATA_DIR}")
