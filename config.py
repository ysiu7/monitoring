"""
Rejestr modeli — jedyne miejsce, gdzie definiujesz co monitorujesz.

Nowy podział monitoringu:
1. input-time  — metryki znane w chwili scoringu,
2. outcome-time — metryki liczone tylko dla rekordów z domkniętym oknem obserwacji.

Aby dodać nowy model, dopisz wpis do MODEL_REGISTRY:

  "NazwaModelu": {
      "task":             "binary" | "uplift",
      "reference_path":   "data/xxx_reference.parquet",   # lub .csv
      "current_path":     "data/xxx_current.parquet",
      "features":         ["col1", "col2", ...],

      # --- binary ---
      "target":           "nazwa_kolumny_celu",
      "prediction_col":   "prediction",
      "score_col":        "score",

      # --- uplift ---
      "treatment_col":    "treatment",
      "outcome_col":      "outcome",
      "uplift_score_col": "uplift_score",

      # --- wspólne / opcjonalne ---
      "decision_threshold": 0.5,
      "outcome_observed_col": "outcome_observed",
      "description":      "Krótki opis modelu",
      "owner":            "Zespół / właściciel",
      "thresholds": {
          # binary outcome-time
          "accuracy": 0.80,
          "f1":       0.75,
          "roc_auc":  0.85,

          # uplift outcome-time
          "observed_outcome_min": 0.10,
      },
  },
"""

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

MODEL_REGISTRY = {
    "Churn Prediction": {
        "task": "binary",
        "reference_path": DATA_DIR / "churn_reference.parquet",
        "current_path": DATA_DIR / "churn_current.parquet",
        "features": [
            "tenure_months",
            "monthly_charges",
            "num_products",
            "support_calls",
            "satisfaction",
        ],
        "target": "target",
        "prediction_col": "prediction",
        "score_col": "score",
        "decision_threshold": 0.50,
        "outcome_observed_col": "outcome_observed",
        "description": "Przewiduje rezygnację klienta w ciągu 30 dni",
        "owner": "Zespół CRM",
        "thresholds": {
            "accuracy": 0.80,
            "f1": 0.72,
            "roc_auc": 0.82,
        },
    },
    "Fraud Detection": {
        "task": "binary",
        "reference_path": DATA_DIR / "fraud_reference.parquet",
        "current_path": DATA_DIR / "fraud_current.parquet",
        "features": [
            "amount",
            "hour_of_day",
            "merchant_cat",
            "distance_km",
            "prev_txn_gap",
        ],
        "target": "target",
        "prediction_col": "prediction",
        "score_col": "score",
        "decision_threshold": 0.50,
        "outcome_observed_col": "outcome_observed",
        "description": "Wykrywanie fraudulentnych transakcji w czasie rzeczywistym",
        "owner": "Zespół Risk",
        "thresholds": {
            "accuracy": 0.90,
            "f1": 0.60,
            "roc_auc": 0.90,
        },
    },
    "Promo Uplift": {
        "task": "uplift",
        "reference_path": DATA_DIR / "uplift_reference.parquet",
        "current_path": DATA_DIR / "uplift_current.parquet",
        "features": ["age", "tenure", "spend_30d", "logins_7d", "segment"],
        "treatment_col": "treatment",
        "outcome_col": "outcome",
        "uplift_score_col": "uplift_score",
        "decision_threshold": 0.50,
        "outcome_observed_col": "outcome_observed",
        "description": "Targetowanie kampanii promocyjnej — ranking upliftowy",
        "owner": "Zespół Marketing",
        "thresholds": {
            "observed_outcome_min": 0.10,
        },
    },
}
