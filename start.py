#!/usr/bin/env python3
"""Skrypt startowy dla ML Fleet Monitor."""

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parent
print("📦 Sprawdzam zależności...")
subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "dash",
        "plotly",
        "evidently",
        "pandas",
        "numpy",
        "scikit-learn",
        "scipy",
        "pyarrow",
    ]
)

data_dir = ROOT / "data"
files_needed = [
    "churn_reference.parquet",
    "churn_current.parquet",
    "fraud_reference.parquet",
    "fraud_current.parquet",
    "uplift_reference.parquet",
    "uplift_current.parquet",
]
if not all((data_dir / f).exists() for f in files_needed):
    print("🗂 Generuję przykładowe dane...")
    subprocess.check_call([sys.executable, str(ROOT / "generate_sample_data.py")])
else:
    print("🗂 Dane już istnieją — pomijam generowanie.")

print("\n" + "═" * 56)
print(" ML Fleet Monitor · http://127.0.0.1:8050")
print("═" * 56 + "\n")
subprocess.check_call([sys.executable, str(ROOT / "app.py")])
