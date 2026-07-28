#!/usr/bin/env python3
"""
Ablasyon Derinliği — Gürültü/Outlier EDA + Log-Dönüşümlü Hedef Testi
=======================================================================
    python ablation_eda_noise_analysis.py

İki bağımsız analiz:
  1. Z-score / boxplot tabanlı outlier tespiti — hangi ölçümler kendi
     (güç, geçiş sayısı) grubunun içinde istatistiksel olarak aykırı,
     bunlar düşük hız bölgesinde mi kümeleniyor?
  2. Log-dönüşümlü hedef testi — depth_um yerine log(depth_um) ile
     eğitilen modellerin (orijinal µm ölçeğine geri dönüştürülmüş)
     CV R²'si, mevcut (dönüşümsüz) sonuçlarla karşılaştırılıyor.

Veri: data/metadata/*.xlsx (Silicon Wafer), process_3'teki "eski veri
kazanır" dedup kuralı aynen uygulanıyor (aynı 697 ham ölçüm / 597 tekil
kombinasyon seti).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

METADATA_DIR = "data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx",
    "26082025_metadata.xlsx",
    "01072026_metadata.xlsx",
    "13072026_metadata.xlsx",
    "14072026_metadata.xlsx",
    "16072026_metadata.xlsx",
    "21072026_metadata.xlsx",
    "06082025_metadata.xlsx",
]

# ──────────────────────────────────────────────────────────────────────────────
# VERİ — process_3 ile birebir aynı yükleme + dedup ("eski veri kazanır")
# ──────────────────────────────────────────────────────────────────────────────
frames = []
for f in METADATA_FILES:
    d = pd.read_excel(f"{METADATA_DIR}/{f}")
    d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
           "Sample date", "Sample no"]].copy()
    d.columns = ["material", "power", "scan_speed", "pass_count", "depth_um",
                 "sample_date", "sample_no"]
    frames.append(d)

raw_all = pd.concat(frames, ignore_index=True)
dedup_key = ["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"]
raw_all = raw_all.drop_duplicates(subset=dedup_key, keep="first")
raw = raw_all[raw_all["material"] == "Silicon Wafer"].drop(columns="material")
print(f"Ham ölçüm (dedup sonrası, Silicon Wafer): {len(raw)}")

df = (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
         .agg(depth_um=("depth_um", "mean"), n_samples=("depth_um", "size")))
print(f"Tekil (power, hız, pass) kombinasyonu: {len(df)}")

# ──────────────────────────────────────────────────────────────────────────────
# 1) Z-SCORE / BOXPLOT OUTLIER TESPİTİ
#    Her (power, pass) grubunun kendi içinde z-score hesaplanıyor —
#    çünkü derinlik seviyesi zaten pass ve güce göre çok farklı skalalarda.
# ──────────────────────────────────────────────────────────────────────────────
df["z_score"] = (df.groupby(["power", "pass_count"])["depth_um"]
                    .transform(lambda x: (x - x.mean()) / x.std(ddof=0) if x.std(ddof=0) > 0 else 0))
Z_THRESH = 2.5
df["is_outlier"] = df["z_score"].abs() > Z_THRESH

outliers = df[df["is_outlier"]].sort_values("z_score", key=lambda s: s.abs(), ascending=False)
print(f"\n|z| > {Z_THRESH} olan outlier sayısı: {len(outliers)} / {len(df)} ({100*len(outliers)/len(df):.1f}%)")
low_speed_outliers = outliers[outliers["scan_speed"] <= 500]
print(f"Bunların ≤500 mm/s'de olanı: {len(low_speed_outliers)} / {len(outliers)} "
      f"({100*len(low_speed_outliers)/max(len(outliers),1):.0f}%)")
outliers.to_csv("results/outliers_zscore.csv", index=False, float_format="%.3f")
print("Kaydedildi: outliers_zscore.csv")
print(outliers[["power", "scan_speed", "pass_count", "depth_um", "z_score"]].head(15).to_string(index=False))

# Boxplot: güç başına derinlik dağılımı, outlier'lar ayrı işaretli
fig1, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=False)
powers_sorted = sorted(df["power"].unique())
for ax, p in zip(axes, powers_sorted):
    sub = df[df["power"] == p]
    box_data = [sub[sub["pass_count"] == pc]["depth_um"].values for pc in sorted(sub["pass_count"].unique())]
    labels = [str(pc) for pc in sorted(sub["pass_count"].unique())]
    bp = ax.boxplot(box_data, labels=labels, showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#cfe3ff")
        patch.set_alpha(0.7)
    # tüm noktalar (jitter ile) + outlier'lar kırmızı
    for i, pc in enumerate(sorted(sub["pass_count"].unique()), start=1):
        pts = sub[sub["pass_count"] == pc]
        jitter = np.random.uniform(-0.12, 0.12, len(pts))
        colors = np.where(pts["is_outlier"], "#e74c3c", "#3b7dd8")
        sizes = np.where(pts["is_outlier"], 40, 14)
        ax.scatter(i + jitter, pts["depth_um"], c=colors, s=sizes, zorder=5,
                   edgecolors="white", lw=0.4, alpha=0.85)
    ax.set_title(f"{p} W", fontsize=11)
    ax.set_xlabel("Pass", fontsize=9)
    ax.grid(alpha=0.25, axis="y")
axes[0].set_ylabel("Ablasyon Derinliği (µm)", fontsize=10)
fig1.suptitle(f"Derinlik Dağılımı ve Outlier'lar (|z| > {Z_THRESH}, kırmızı = outlier)",
              fontsize=12, fontweight="bold")
fig1.tight_layout()
fig1.savefig("process_3/figures/fig12_outlier_boxplot.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig12_outlier_boxplot.png")

# ──────────────────────────────────────────────────────────────────────────────
# 2) LOG-DÖNÜŞÜMLÜ HEDEF TESTİ
#    y = log(depth_um) ile eğit, tahminleri expm1 ile geri al, orijinal
#    µm ölçeğinde RMSE/R² hesapla — böylece mevcut sonuçlarla adil kıyaslanır.
# ──────────────────────────────────────────────────────────────────────────────
def make_features(scan_speed_arr, pass_count_arr, power_arr):
    return np.column_stack([np.log(scan_speed_arr), pass_count_arr, power_arr])

X = make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)
y = df["depth_um"].values
y_log = np.log(y)
power_labels = df["power"].astype(str).values

gpr_kernel = ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0, 1.0], nu=1.5)
models = {
    "Linear Regression": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
    "Poly Regression (d=3)": Pipeline([
        ("poly", PolynomialFeatures(degree=3, include_bias=False)),
        ("sc", StandardScaler()),
        ("m", Ridge(alpha=0.1)),
    ]),
    "SVR (RBF)": Pipeline([("sc", StandardScaler()), ("m", SVR(kernel="rbf", C=100, epsilon=0.5))]),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42),
    "Gaussian Process": Pipeline([
        ("sc", StandardScaler()),
        ("m", GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=10, normalize_y=True, random_state=42)),
    ]),
}

strat_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_score(target):
    """target='raw' -> doğrudan y; target='log' -> log(y) ile eğit, expm1 ile geri dönüştür."""
    results = {}
    for name, model in models.items():
        r2s, rmses = [], []
        for tr_idx, val_idx in strat_cv.split(X, power_labels):
            y_fit = y_log[tr_idx] if target == "log" else y[tr_idx]
            model.fit(X[tr_idx], y_fit)
            y_pred = model.predict(X[val_idx])
            if target == "log":
                y_pred = np.exp(y_pred)
            r2s.append(r2_score(y[val_idx], y_pred))
            rmses.append(np.sqrt(mean_squared_error(y[val_idx], y_pred)))
        results[name] = (np.mean(r2s), np.std(r2s), np.mean(rmses))
    return results

raw_results = cv_score("raw")
log_results = cv_score("log")

rows = []
for name in models:
    r2_raw, std_raw, rmse_raw = raw_results[name]
    r2_log, std_log, rmse_log = log_results[name]
    rows.append({
        "Model": name,
        "CV R² (ham)": round(r2_raw, 4),
        "CV R² (log-dönüşüm)": round(r2_log, 4),
        "Fark": round(r2_log - r2_raw, 4),
        "CV RMSE (ham, µm)": round(rmse_raw, 3),
        "CV RMSE (log-dönüşüm, µm)": round(rmse_log, 3),
    })
comparison_df = pd.DataFrame(rows).sort_values("CV R² (log-dönüşüm)", ascending=False)
comparison_df.to_csv("results/log_target_comparison.csv", index=False)
print("\n=== Ham vs Log-dönüşümlü hedef karşılaştırması (Stratified 5-fold CV) ===")
print(comparison_df.to_string(index=False))
print("\nKaydedildi: log_target_comparison.csv")

best_raw = max(raw_results.items(), key=lambda kv: kv[1][0])
best_log = max(log_results.items(), key=lambda kv: kv[1][0])
print(f"\nEn iyi (ham hedef):        {best_raw[0]}  CV R²={best_raw[1][0]:.4f}")
print(f"En iyi (log-dönüşüm hedef): {best_log[0]}  CV R²={best_log[1][0]:.4f}")
verdict = "LOG-DÖNÜŞÜM DAHA İYİ" if best_log[1][0] > best_raw[1][0] else "HAM HEDEF DAHA İYİ / FARK YOK"
print(f"Sonuç: {verdict} (fark: {best_log[1][0]-best_raw[1][0]:+.4f})")

# Görsel: model başına ham vs log CV R² yan yana
fig2, ax = plt.subplots(figsize=(9, 5))
order = comparison_df["Model"].tolist()
x = np.arange(len(order))
w = 0.35
ax.bar(x - w/2, comparison_df["CV R² (ham)"], w, label="Ham hedef (depth_um)", color="#3b7dd8")
ax.bar(x + w/2, comparison_df["CV R² (log-dönüşüm)"], w, label="Log-dönüşüm hedef", color="#e08a2b")
ax.set_xticks(x); ax.set_xticklabels(order, rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Stratified CV R²")
ax.set_title("Ham vs Log-Dönüşümlü Hedef — Model Karşılaştırması")
ax.legend(); ax.grid(alpha=0.3, axis="y")
fig2.tight_layout()
fig2.savefig("process_3/figures/fig13_log_target_comparison.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig13_log_target_comparison.png")

print("\nTamamlandı.")
