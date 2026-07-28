#!/usr/bin/env python3
"""
Ablasyon Derinliği — Genişletilmiş Model Karşılaştırması (13 model)
=======================================================================
    python ablation_ml_compare_extended.py

process_3'teki 6 modele (Linear, Poly d=3, SVR, RF, Gradient Boosting,
Gaussian Process) ek olarak 7 yeni model deneniyor:
  • XGBoost, LightGBM, CatBoost      — modern gradient boosting varyantları
  • Extra Trees                       — RF'nin daha rastgele varyantı
  • KNN Regressor                     — basit, parametrik olmayan
  • Huber Regressor                   — outlier'lara karşı sağlam (robust)
    regresyon — 28.07.2026 EDA'sında bulunan 14 outlier göz önüne
    alındığında özellikle ilgili
  • MLP Regressor                     — küçük bir sinir ağı

Veri ve metodoloji process_3 ile birebir aynı: data/metadata/*.xlsx,
"eski veri kazanır" dedup kuralı, aynı 3 özellik (log(hız), pass, güç),
güce göre stratified split + 5-fold CV.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, HuberRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings("ignore")

METADATA_DIR = "data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
]

# ──────────────────────────────────────────────────────────────────────────────
# VERİ — process_3 ile birebir aynı yükleme + dedup ("eski veri kazanır")
# ──────────────────────────────────────────────────────────────────────────────
frames = []
for f in METADATA_FILES:
    d = pd.read_excel(f"{METADATA_DIR}/{f}")
    d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
           "Sample date", "Sample no"]].copy()
    d.columns = ["material", "power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"]
    frames.append(d)

raw_all = pd.concat(frames, ignore_index=True)
dedup_key = ["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"]
raw_all = raw_all.drop_duplicates(subset=dedup_key, keep="first")
raw = raw_all[raw_all["material"] == "Silicon Wafer"].drop(columns="material")

df = (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
         .agg(depth_um=("depth_um", "mean"), n_samples=("depth_um", "size")))
print(f"Tekil (power, hız, pass) kombinasyonu: {len(df)}")

def make_features(scan_speed_arr, pass_count_arr, power_arr):
    return np.column_stack([np.log(scan_speed_arr), pass_count_arr, power_arr])

X = make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)
y = df["depth_um"].values
power_labels = df["power"].astype(str).values

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index.values, test_size=0.20, random_state=42, stratify=power_labels,
)
print(f"Train: {len(y_train)} nokta  |  Test: {len(y_test)} nokta")

# ──────────────────────────────────────────────────────────────────────────────
# MODELLER — process_3'teki 6 + 7 yeni
# ──────────────────────────────────────────────────────────────────────────────
gpr_kernel = ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0, 1.0], nu=1.5)

models = {
    # --- process_3'ten (referans) ---
    "Linear Regression": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
    "Poly Regression (d=3)": Pipeline([
        ("poly", PolynomialFeatures(degree=3, include_bias=False)),
        ("sc", StandardScaler()), ("m", Ridge(alpha=0.1)),
    ]),
    "SVR (RBF)": Pipeline([("sc", StandardScaler()), ("m", SVR(kernel="rbf", C=100, epsilon=0.5))]),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42),
    "Gaussian Process": Pipeline([
        ("sc", StandardScaler()),
        ("m", GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=10, normalize_y=True, random_state=42)),
    ]),
    # --- yeni modeller ---
    "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42, verbosity=0),
    # Geniş hiperparametre araması (ablation_lightgbm_tuning.py, 200 deneme
    # RandomizedSearchCV) bu ayarları buldu: CV R² 0.7254 -> 0.7410, RMSE 3.52 -> 3.42 µm,
    # CV std de düştü (±0.038 -> ±0.028, daha kararlı). Detay: lightgbm_best_params.csv,
    # lightgbm_tuning_summary.csv, process_3/figures/fig16.
    "LightGBM": LGBMRegressor(
        n_estimators=400, learning_rate=0.0327, num_leaves=31, max_depth=-1,
        min_child_samples=13, reg_alpha=1.7202, reg_lambda=1.5597,
        colsample_bytree=0.8722, subsample=0.6158, subsample_freq=1,
        random_state=42, verbosity=-1,
    ),
    "CatBoost": CatBoostRegressor(iterations=300, learning_rate=0.05, depth=4, random_state=42, verbose=False),
    "Extra Trees": ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "KNN (k=5)": Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=5))]),
    "Huber (robust)": Pipeline([("sc", StandardScaler()), ("m", HuberRegressor(epsilon=1.35, max_iter=500))]),
    # early_stopping=False: early_stopping=True ile 219 epoch'ta duruyordu (CV R²=0.516);
    # tam 2000 epoch'a izin verince 0.660'a çıktı (5000'de iyileşme yok, 2000 yeterli).
    "MLP (küçük sinir ağı)": Pipeline([
        ("sc", StandardScaler()),
        ("m", MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", alpha=0.01,
                            early_stopping=False, max_iter=2000, random_state=42)),
    ]),
}

# ──────────────────────────────────────────────────────────────────────────────
# EĞİTİM + DEĞERLENDİRME
# ──────────────────────────────────────────────────────────────────────────────
results = []
strat_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_hat = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_hat))
    mae = mean_absolute_error(y_test, y_hat)
    r2 = r2_score(y_test, y_hat)

    cv_r2_scores, cv_rmse_scores = [], []
    for tr_idx, val_idx in strat_cv.split(X, power_labels):
        model.fit(X[tr_idx], y[tr_idx])
        y_val = model.predict(X[val_idx])
        cv_r2_scores.append(r2_score(y[val_idx], y_val))
        cv_rmse_scores.append(np.sqrt(mean_squared_error(y[val_idx], y_val)))
    model.fit(X_train, y_train)

    cv_r2, cv_rmse = np.mean(cv_r2_scores), np.mean(cv_rmse_scores)
    is_new = name not in ["Linear Regression", "Poly Regression (d=3)", "SVR (RBF)",
                           "Random Forest", "Gradient Boosting", "Gaussian Process"]
    results.append({
        "Model": name, "Yeni mi?": "Evet" if is_new else "Hayır (process_3)",
        "Test RMSE (µm)": round(rmse, 3), "Test R²": round(r2, 4),
        "Stratified CV R²": round(cv_r2, 4), "Stratified CV RMSE (µm)": round(cv_rmse, 3),
        "CV R² std": round(np.std(cv_r2_scores), 4),
    })
    print(f"  {name:<24} {'[YENİ]' if is_new else '        '}  Test R²={r2:.4f}  StratCV R²={cv_r2:.4f} ±{np.std(cv_r2_scores):.4f}")

results_df = pd.DataFrame(results).sort_values("Stratified CV R²", ascending=False)
results_df.to_csv("results/ml_comparison_results_extended.csv", index=False)
print("\nKaydedildi: ml_comparison_results_extended.csv\n")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["Model"]
print(f"\nEn iyi model (13 model arasında): {best_name}")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL: 13 modelin CV R² karşılaştırması, yeni/eski renk kodlu
# ──────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 9))
order = results_df["Model"].tolist()
cv_r2s = results_df["Stratified CV R²"].tolist()
cv_stds = results_df["CV R² std"].tolist()
colors = ["#e08a2b" if n == "Evet" else "#3b7dd8" for n in results_df["Yeni mi?"]]

bars = ax.barh(order, cv_r2s, color=colors, height=0.62,
                xerr=cv_stds, error_kw=dict(lw=1.2, capsize=3))
ax.set_xlabel("Stratified CV R²")
ax.set_xlim(0, 0.95)
ax.set_title("Genişletilmiş Model Karşılaştırması (13 model)\nturuncu = yeni denenen, mavi = process_3'ten mevcut",
              fontsize=11, fontweight="bold")
ax.axvline(0.7020, color="gray", ls="--", lw=1, alpha=0.7, label="process_3 en iyisi (Gradient Boosting=0.702)")
for bar, val, std in zip(bars, cv_r2s, cv_stds):
    ax.text(val + std + 0.02, bar.get_y() + bar.get_height()/2, f"{val:.3f}",
            va="center", ha="left", fontsize=8.5)
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig("process_3/figures/fig14_extended_model_comparison.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig14_extended_model_comparison.png")

print("\nTamamlandı.")
