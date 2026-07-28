#!/usr/bin/env python3
"""
LightGBM — Geniş Hiperparametre Araması
==========================================
    python ablation_lightgbm_tuning.py

process_3'te yalnızca n_estimators tarandı (mevcut ayarın zaten
neredeyse optimal olduğu görüldü). Bu script kullanıcının önerdiği 4
grubu tarıyor:
  1. Yapısal: n_estimators, learning_rate, num_leaves, max_depth
  2. Overfitting kontrolü: min_child_samples, reg_alpha (L1), reg_lambda (L2)
  3. Örnekleme: colsample_bytree (feature_fraction), subsample (bagging_fraction)

RandomizedSearchCV, 200 rastgele kombinasyon, aynı güce-göre-stratified
5-fold CV (process_3 ile birebir aynı split mantığı).

UYARI: 597 noktalık küçük bir veri setinde 7-boyutlu bir hiperparametre
uzayını taramak, CV skoruna kendi başına aşırı uyum riski taşır — en iyi
kombinasyonun gerçek bir genelleme kazancı mı yoksa CV gürültüsüne uyum mu
olduğu ayrıca test setiyle kontrol ediliyor.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import loguniform, randint, uniform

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
df = (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
         .agg(depth_um=("depth_um", "mean")))

X = np.column_stack([np.log(df["scan_speed"].values), df["pass_count"].values, df["power"].values])
y = df["depth_um"].values
power_labels = df["power"].astype(str).values

X_train, X_test, y_train, y_test, pl_train, pl_test = train_test_split(
    X, y, power_labels, test_size=0.20, random_state=42, stratify=power_labels)
print(f"Train: {len(y_train)}  Test: {len(y_test)}")

# ──────────────────────────────────────────────────────────────────────────────
# BASELINE — process_3'teki ayar (n_estimators=300, geri kalanı varsayılan)
# ──────────────────────────────────────────────────────────────────────────────
strat_cv_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_train, pl_train))

baseline = LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                          random_state=42, verbosity=-1, min_child_samples=5)
base_cv_r2 = []
for tr, val in strat_cv_splits:
    baseline.fit(X_train[tr], y_train[tr])
    base_cv_r2.append(r2_score(y_train[val], baseline.predict(X_train[val])))
baseline.fit(X_train, y_train)
base_test_r2 = r2_score(y_test, baseline.predict(X_test))
print(f"\nBASELINE (process_3 ayarı)  CV R²={np.mean(base_cv_r2):.4f} ±{np.std(base_cv_r2):.4f}  Test R²={base_test_r2:.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# RANDOMIZED SEARCH — 4 parametre grubu
# ──────────────────────────────────────────────────────────────────────────────
param_dist = {
    # 1) Yapısal
    "n_estimators": randint(100, 600),
    "learning_rate": loguniform(0.01, 0.2),
    "num_leaves": randint(7, 63),
    "max_depth": [3, 4, 5, 6, 8, -1],
    # 2) Overfitting kontrolü
    "min_child_samples": randint(3, 30),
    "reg_alpha": uniform(0, 2),
    "reg_lambda": uniform(0, 2),
    # 3) Örnekleme
    "colsample_bytree": uniform(0.6, 0.4),   # 0.6-1.0
    "subsample": uniform(0.6, 0.4),          # 0.6-1.0
    "subsample_freq": [1],
}

search = RandomizedSearchCV(
    estimator=LGBMRegressor(random_state=42, verbosity=-1),
    param_distributions=param_dist,
    n_iter=200,
    scoring="r2",
    cv=strat_cv_splits,
    random_state=42,
    n_jobs=-1,
    refit=True,
)
search.fit(X_train, y_train)

print(f"\nEN İYİ (RandomizedSearchCV, 200 deneme):")
print(f"  CV R² = {search.best_score_:.4f}")
print(f"  Parametreler: {search.best_params_}")

best_model = search.best_estimator_
test_r2 = r2_score(y_test, best_model.predict(X_test))
test_rmse = np.sqrt(mean_squared_error(y_test, best_model.predict(X_test)))
print(f"  Test R² = {test_r2:.4f}  Test RMSE = {test_rmse:.3f} µm")

# Baseline'ı da aynı test setinde tekrar değerlendir (adil kıyas)
print(f"\nKIYAS (aynı test seti):")
print(f"  Baseline  Test R²={base_test_r2:.4f}")
print(f"  Tuned     Test R²={test_r2:.4f}")
delta = test_r2 - base_test_r2
print(f"  Fark: {delta:+.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# Sonuçları kaydet
# ──────────────────────────────────────────────────────────────────────────────
results_summary = pd.DataFrame([
    {"Model": "Baseline (process_3)", "CV R²": round(np.mean(base_cv_r2), 4),
     "CV R² std": round(np.std(base_cv_r2), 4), "Test R²": round(base_test_r2, 4)},
    {"Model": "Tuned (RandomizedSearchCV)", "CV R²": round(search.best_score_, 4),
     "CV R² std": round(search.cv_results_["std_test_score"][search.best_index_], 4),
     "Test R²": round(test_r2, 4)},
])
results_summary.to_csv("results/lightgbm_tuning_summary.csv", index=False)

best_params_df = pd.DataFrame([search.best_params_]).T.reset_index()
best_params_df.columns = ["Parametre", "En iyi değer"]
best_params_df.to_csv("results/lightgbm_best_params.csv", index=False)

# top-10 denemeyi de kaydet (parametre hassasiyeti için)
cv_results_df = pd.DataFrame(search.cv_results_)
cv_results_df = cv_results_df.sort_values("mean_test_score", ascending=False).head(15)
cols = ["mean_test_score", "std_test_score"] + [c for c in cv_results_df.columns if c.startswith("param_")]
cv_results_df[cols].to_csv("results/lightgbm_top15_trials.csv", index=False)

print("\nKaydedildi: lightgbm_tuning_summary.csv, lightgbm_best_params.csv, lightgbm_top15_trials.csv")
print("\nTamamlandı.")
