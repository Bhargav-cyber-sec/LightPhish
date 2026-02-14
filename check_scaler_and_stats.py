# check_scaler_and_stats.py
import joblib
import pandas as pd
import numpy as np
from fast_features import FEATURE_ORDER

scaler = joblib.load("models/url_scaler.joblib")
print("SCALER mean_ (per feature):")
for name, m in zip(FEATURE_ORDER, scaler.mean_):
    print(f"{name:25s}: mean={m}")

print("\nSCALER scale_ (per feature):")
for name, s in zip(FEATURE_ORDER, scaler.scale_):
    print(f"{name:25s}: scale={s}")

# Print training stats from dataset_with_features.csv if present
try:
    df = pd.read_csv("dataset_with_features.csv")
    print("\nTraining data feature summary (mean / std / min / max):")
    for name in FEATURE_ORDER:
        if name in df.columns:
            col = df[name].fillna(0).astype(float)
            print(f"{name:25s}: mean={col.mean():.4f}, std={col.std():.4f}, min={col.min()}, max={col.max()}")
        else:
            print(f"{name:25s}: (not in dataset_with_features.csv)")
except FileNotFoundError:
    print("\nNo dataset_with_features.csv found in project root.")
