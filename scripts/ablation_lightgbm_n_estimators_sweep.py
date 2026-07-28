#!/usr/bin/env python3
"""
LightGBM — n_estimators Taraması (tek parametre)
====================================================
    python ablation_lightgbm_n_estimators_sweep.py

process_3'te LightGBM en iyi model çıktıktan sonra, en basit soru soruldu:
n_estimators'ı artırmak/azaltmak tek başına ne değiştirir? (Daha geniş
4-grup taraması için ablation_lightgbm_tuning.py'ye bakın.)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

METADATA_DIR = "data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
]

frames = []
for f in METADATA_FILES:
    d = pd.read_excel(f"{METADATA_DIR}/{f}")
    d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
           "Sample date", "Sample no"]].copy()
    d.columns = ["material", "power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"]
    frames.append(d)
raw_all = pd.concat(frames, ignore_index=True)
raw_all = raw_all.drop_duplicates(
    subset=["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"], keep="first")
raw = raw_all[raw_all["material"] == "Silicon Wafer"].drop(columns="material")
df = (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False).agg(depth_um=("depth_um", "mean")))

X = np.column_stack([np.log(df["scan_speed"].values), df["pass_count"].values, df["power"].values])
y = df["depth_um"].values
power_labels = df["power"].astype(str).values
strat_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

n_ests = [50, 100, 150, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000]
means, stds, rmses = [], [], []
for n_est in n_ests:
    r2s, rms = [], []
    for tr, val in strat_cv.split(X, power_labels):
        m = LGBMRegressor(n_estimators=n_est, learning_rate=0.05, max_depth=4,
                           random_state=42, verbosity=-1, min_child_samples=5)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[val])
        r2s.append(r2_score(y[val], pred))
        rms.append(np.sqrt(mean_squared_error(y[val], pred)))
    means.append(np.mean(r2s)); stds.append(np.std(r2s)); rmses.append(np.mean(rms))
    print(f"n_estimators={n_est:5d} -> CV R²={np.mean(r2s):.4f} ±{np.std(r2s):.4f}  RMSE={np.mean(rms):.3f}")

pd.DataFrame({"n_estimators": n_ests, "CV R² ort": means, "CV R² std": stds, "CV RMSE": rmses}).to_csv(
    "results/lightgbm_n_estimators_sweep.csv", index=False, float_format="%.4f")

best_idx = int(np.argmax(means))
fig, ax = plt.subplots(figsize=(9, 5))
ax.errorbar(n_ests, means, yerr=stds, marker="o", color="#e08a2b", ecolor="#e08a2b", capsize=3, lw=1.8)
ax.axvline(300, color="gray", ls="--", lw=1, alpha=0.7, label="mevcut ayar (n_estimators=300)")
ax.scatter([n_ests[best_idx]], [means[best_idx]], color="#2e7d32", s=90, zorder=5,
           label=f"en iyi (n={n_ests[best_idx]}, R²={means[best_idx]:.4f})")
ax.set_xscale("log")
ax.set_xlabel("n_estimators (log ölçek)")
ax.set_ylabel("Stratified CV R²")
ax.set_title("LightGBM — n_estimators Taraması")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("process_3/figures/fig15_lightgbm_n_estimators_sweep.png", dpi=150, bbox_inches="tight")

print(f"\nEn iyi n_estimators: {n_ests[best_idx]}  (R²={means[best_idx]:.4f})")
print(f"Mevcut ayar (300):   R²={means[n_ests.index(300)]:.4f}")
print("\nKaydedildi: results/lightgbm_n_estimators_sweep.csv, process_3/figures/fig15_lightgbm_n_estimators_sweep.png")
print("\nTamamlandı.")
