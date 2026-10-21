#!/usr/bin/env python3
"""
Nihai Üretim Modeli — Tuned LightGBM
=======================================
    python ablation_final_model.py

process_3'te bulunan en iyi model + hiperparametreler (ablation_lightgbm_tuning.py)
ile:
  1. Out-of-fold (5-fold CV) tahminlerden derinlik-kategorisi confusion matrix'i
     üretiliyor (önceki bölümlerdeki metodolojiyle birebir aynı, ama tuned model).
  2. Tüm veriyle eğitilen nihai model, tam parametre ızgarası (hız × pass × güç)
     için derinlik tahmini üretiyor — üretim kararları için kullanılabilir.

Veri: process_3 ile birebir aynı ("eski veri kazanır" dedup, Silicon Wafer).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

METADATA_DIR = "data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
]

TUNED_PARAMS = dict(
    n_estimators=400, learning_rate=0.0327, num_leaves=31, max_depth=-1,
    min_child_samples=13, reg_alpha=1.7202, reg_lambda=1.5597,
    colsample_bytree=0.8722, subsample=0.6158, subsample_freq=1,
    random_state=42, verbosity=-1,
)

# Ölçüm toleransı: profilometre ölçümünde ~0.8 µm'lik bir hata payı olduğu
# bilgisi geldi (ör. gerçek 2 µm'lik derinliğin 2.4 µm ölçülmesi normal/doğru
# kabul ediliyor). Bu, çeyreklik-dilim confusion matrix'inden bağımsız, daha
# fiziksel bir "doğruluk" ölçüsü: |tahmin - ölçüm| ≤ tolerans ise tahmin
# pratikte doğru sayılır (ölçümün kendisi zaten bu kadar belirsiz).
MEASUREMENT_TOLERANCE_UM = 0.8

# ──────────────────────────────────────────────────────────────────────────────
# VERİ — process_3 ile birebir aynı yükleme + dedup
# ──────────────────────────────────────────────────────────────────────────────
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
         .agg(depth_um=("depth_um", "mean"), n_samples=("depth_um", "size")))
print(f"Tekil (power, hız, pass) kombinasyonu: {len(df)}")

def make_features(scan_speed_arr, pass_count_arr, power_arr):
    return np.column_stack([np.log(scan_speed_arr), pass_count_arr, power_arr])

X = make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)
y = df["depth_um"].values
power_labels = df["power"].astype(str).values

# ──────────────────────────────────────────────────────────────────────────────
# 1) OUT-OF-FOLD CV TAHMİNLERİ + CONFUSION MATRIX
# ──────────────────────────────────────────────────────────────────────────────
strat_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_pred = np.zeros(len(y))
cv_r2, cv_rmse = [], []
for tr_idx, val_idx in strat_cv.split(X, power_labels):
    m = LGBMRegressor(**TUNED_PARAMS)
    m.fit(X[tr_idx], y[tr_idx])
    y_val = m.predict(X[val_idx])
    oof_pred[val_idx] = y_val
    cv_r2.append(r2_score(y[val_idx], y_val))
    cv_rmse.append(np.sqrt(mean_squared_error(y[val_idx], y_val)))
print(f"Tuned LightGBM  CV R²={np.mean(cv_r2):.4f} ±{np.std(cv_r2):.4f}  CV RMSE={np.mean(cv_rmse):.3f} µm")

bin_labels = ["Sığ (Q1)", "Orta-düşük (Q2)", "Orta-yüksek (Q3)", "Derin (Q4)"]
_, edges = pd.qcut(y, q=4, labels=False, retbins=True)
edges[0], edges[-1] = -np.inf, np.inf
true_bins = pd.cut(y, bins=edges, labels=bin_labels)
pred_bins = pd.cut(oof_pred, bins=edges, labels=bin_labels)
cm = confusion_matrix(true_bins, pred_bins, labels=bin_labels)
acc = np.trace(cm) / cm.sum()
true_idx = np.array([bin_labels.index(b) for b in true_bins])
pred_idx = np.array([bin_labels.index(b) for b in pred_bins])
tol_acc = (np.abs(true_idx - pred_idx) <= 1).mean()
print(f"Confusion matrix — tam isabet: {acc:.3f}  ±1 dilim: {tol_acc:.3f}")

pd.DataFrame(cm, index=bin_labels, columns=bin_labels).to_csv("results/confusion_matrix_final.csv")
print("Kaydedildi: results/confusion_matrix_final.csv")

fig1, ax1 = plt.subplots(figsize=(6.5, 5.5))
im = ax1.imshow(cm, cmap="Greens")
ax1.set_xticks(range(4)); ax1.set_xticklabels(bin_labels, rotation=30, ha="right", fontsize=9)
ax1.set_yticks(range(4)); ax1.set_yticklabels(bin_labels, fontsize=9)
ax1.set_xlabel("Tahmin edilen kategori"); ax1.set_ylabel("Gerçek kategori")
ax1.set_title(f"Confusion Matrix — Nihai Model (Tuned LightGBM)\nOOF CV tahmini  |  "
              f"İsabet={acc:.1%}, ±1 dilim={tol_acc:.1%}", fontsize=10)
for i in range(4):
    for j in range(4):
        v = cm[i, j]
        ax1.text(j, i, str(v), ha="center", va="center", fontsize=12,
                  color="white" if v > cm.max()/2 else "black", fontweight="bold")
fig1.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Örnek sayısı")
fig1.tight_layout()
fig1.savefig("process_3/figures/fig17_confusion_matrix_final.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig17_confusion_matrix_final.png")

# ──────────────────────────────────────────────────────────────────────────────
# 1b) ÖLÇÜM TOLERANSI DAHİLİNDE DOĞRULUK — |tahmin - ölçüm| ≤ 0.8 µm
#     Çeyreklik-dilim confusion matrix'inden bağımsız, ölçümün kendi
#     belirsizliğini referans alan bir doğruluk metriği.
# ──────────────────────────────────────────────────────────────────────────────
abs_err = np.abs(oof_pred - y)
tol_hit = abs_err <= MEASUREMENT_TOLERANCE_UM
tol_accuracy = tol_hit.mean()
print(f"\nÖlçüm toleransı (±{MEASUREMENT_TOLERANCE_UM} µm) dahilinde doğruluk: "
      f"{tol_accuracy:.3f} ({tol_hit.sum()}/{len(y)})")
print(f"Ortalama mutlak hata: {abs_err.mean():.3f} µm  |  Medyan mutlak hata: {np.median(abs_err):.3f} µm")

# Tolerans-düzeltilmiş RMSE/R²: toleransın içindeki fark 0 hata sayılır
# (ölçümün kendi belirsizliği kadar bir sapma "aynı sonuç" kabul edilir),
# yalnızca toleransı AŞAN kısım gerçek hata olarak RMSE/R²'ye girer.
adj_err = np.maximum(0.0, abs_err - MEASUREMENT_TOLERANCE_UM)
adj_rmse = np.sqrt(np.mean(adj_err ** 2))
ss_res_adj = np.sum(adj_err ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
adj_r2 = 1 - ss_res_adj / ss_tot
print(f"Tolerans-düzeltilmiş RMSE: {adj_rmse:.3f} µm  (ham RMSE: {np.sqrt(np.mean(abs_err**2)):.3f} µm)")
print(f"Tolerans-düzeltilmiş R²:   {adj_r2:.4f}  (ham CV R²: {np.mean(cv_r2):.4f})")

tol_summary = pd.DataFrame([{
    "Tolerans (µm)": MEASUREMENT_TOLERANCE_UM,
    "Tolerans içinde isabet oranı": round(tol_accuracy, 4),
    "İsabet sayısı": int(tol_hit.sum()),
    "Toplam nokta": len(y),
    "Ortalama mutlak hata (µm)": round(abs_err.mean(), 3),
    "Medyan mutlak hata (µm)": round(float(np.median(abs_err)), 3),
    "CV RMSE (µm)": round(np.mean(cv_rmse), 3),
    "CV R² (ham)": round(np.mean(cv_r2), 4),
    "Tolerans-düzeltilmiş RMSE (µm)": round(adj_rmse, 3),
    "Tolerans-düzeltilmiş R²": round(adj_r2, 4),
}])
tol_summary.to_csv("results/tolerance_accuracy_final.csv", index=False)
print("Kaydedildi: results/tolerance_accuracy_final.csv")

fig1b, (ax1b, ax2b) = plt.subplots(1, 2, figsize=(12, 4.8))

ax1b.hist(abs_err, bins=30, color="#3b7dd8", alpha=0.85, edgecolor="white")
ax1b.axvline(MEASUREMENT_TOLERANCE_UM, color="#c53b3b", ls="--", lw=1.5,
             label=f"ölçüm toleransı = {MEASUREMENT_TOLERANCE_UM} µm")
ax1b.set_xlabel("|Tahmin − Ölçüm| (µm)"); ax1b.set_ylabel("Nokta sayısı")
ax1b.set_title(f"Mutlak Hata Dağılımı\nTolerans içinde: {tol_accuracy:.1%} ({tol_hit.sum()}/{len(y)})")
ax1b.legend(fontsize=8); ax1b.grid(alpha=0.3)

order = np.argsort(y)
colors = np.where(tol_hit[order], "#1f8f7f", "#c53b3b")
ax2b.scatter(y[order], oof_pred[order], c=colors, s=22, alpha=0.8, edgecolors="white", lw=0.3)
lim = [0, max(y.max(), oof_pred.max()) * 1.05]
ax2b.plot(lim, lim, "k--", lw=1, alpha=0.5)
ax2b.fill_between(lim, [l - MEASUREMENT_TOLERANCE_UM for l in lim], [l + MEASUREMENT_TOLERANCE_UM for l in lim],
                   color="#1f8f7f", alpha=0.12, label=f"±{MEASUREMENT_TOLERANCE_UM} µm tolerans bandı")
ax2b.set_xlim(lim); ax2b.set_ylim(lim)
ax2b.set_xlabel("Ölçülen derinlik (µm)"); ax2b.set_ylabel("OOF tahmini (µm)")
ax2b.set_title("Tahmin vs Ölçüm — Tolerans Bandı\nyeşil=tolerans içinde, kırmızı=dışında")
ax2b.legend(fontsize=8, loc="upper left"); ax2b.grid(alpha=0.3)

fig1b.tight_layout()
fig1b.savefig("process_3/figures/fig19_tolerance_accuracy.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig19_tolerance_accuracy.png")

# ──────────────────────────────────────────────────────────────────────────────
# 1c) fig19 — İngilizce, iki ayrı görsel olarak
# ──────────────────────────────────────────────────────────────────────────────
fig_a, ax_a = plt.subplots(figsize=(6.5, 5.2))
ax_a.hist(abs_err, bins=30, color="#3b7dd8", alpha=0.85, edgecolor="white")
ax_a.axvline(MEASUREMENT_TOLERANCE_UM, color="#c53b3b", ls="--", lw=1.5,
             label=f"measurement tolerance = {MEASUREMENT_TOLERANCE_UM} µm")
ax_a.set_xlabel("|Prediction − Measurement| (µm)"); ax_a.set_ylabel("Number of points")
ax_a.set_title(f"Absolute Error Distribution\nWithin tolerance: {tol_accuracy:.1%} ({tol_hit.sum()}/{len(y)})")
ax_a.legend(fontsize=8); ax_a.grid(alpha=0.3)
fig_a.tight_layout()
fig_a.savefig("process_3/figures/fig19a_error_distribution_en.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig19a_error_distribution_en.png")

fig_b, ax_b = plt.subplots(figsize=(6.5, 5.2))
ax_b.scatter(y[order], oof_pred[order], c=colors, s=22, alpha=0.8, edgecolors="white", lw=0.3)
ax_b.plot(lim, lim, "k--", lw=1, alpha=0.5)
ax_b.fill_between(lim, [l - MEASUREMENT_TOLERANCE_UM for l in lim], [l + MEASUREMENT_TOLERANCE_UM for l in lim],
                   color="#1f8f7f", alpha=0.12, label=f"±{MEASUREMENT_TOLERANCE_UM} µm tolerance band")
ax_b.set_xlim(lim); ax_b.set_ylim(lim)
ax_b.set_xlabel("Measured depth (µm)"); ax_b.set_ylabel("OOF prediction (µm)")
ax_b.set_title("Prediction vs Measurement — Tolerance Band\ngreen=within tolerance, red=outside")
ax_b.legend(fontsize=8, loc="upper left"); ax_b.grid(alpha=0.3)
fig_b.tight_layout()
fig_b.savefig("process_3/figures/fig19b_prediction_vs_measurement_en.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig19b_prediction_vs_measurement_en.png")

# ──────────────────────────────────────────────────────────────────────────────
# 2) NİHAİ MODEL — tüm veriyle eğit, tam ızgara tahmini üret
# ──────────────────────────────────────────────────────────────────────────────
final_model = LGBMRegressor(**TUNED_PARAMS)
final_model.fit(X, y)

all_speeds = sorted(set([10] + list(range(100, 3100, 100))))
powers_sorted = sorted(df["power"].unique())
passes_by_power = {p: sorted(df[df["power"] == p]["pass_count"].unique()) for p in powers_sorted}
all_passes = sorted({p for plist in passes_by_power.values() for p in plist})

grid_rows = []
for p in powers_sorted:
    for pc in all_passes:
        for s in all_speeds:
            grid_rows.append({"power": p, "pass_count": pc, "scan_speed": s})
df_grid = pd.DataFrame(grid_rows)
X_grid = make_features(df_grid["scan_speed"].values, df_grid["pass_count"].values, df_grid["power"].values)
df_grid["depth_um_pred"] = final_model.predict(X_grid)

measured_map = {(r.power, r.scan_speed, r.pass_count): r.depth_um for r in df.itertuples()}
df_grid["depth_um_measured"] = df_grid.apply(
    lambda r: measured_map.get((r.power, r.scan_speed, r.pass_count), np.nan), axis=1)
df_grid["is_predicted"] = df_grid["depth_um_measured"].isna()

df_grid.to_csv("results/final_grid_predictions.csv", index=False, float_format="%.4f")
print(f"Kaydedildi: results/final_grid_predictions.csv ({len(df_grid)} satır, "
      f"{df_grid['is_predicted'].sum()} tahmin, {(~df_grid['is_predicted']).sum()} gerçek ölçüm)")

# Görsel: güç başına panel, pass'e göre eğri
fig2, axes = plt.subplots(1, len(powers_sorted), figsize=(5.2*len(powers_sorted), 4.6), sharey=True)
if len(powers_sorted) == 1:
    axes = [axes]
pass_colors = {1: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c", 15: "#d62728", 20: "#9467bd",
               25: "#8c564b", 30: "#e377c2", 40: "#7f7f7f", 50: "#bcbd22"}
for ax, p in zip(axes, powers_sorted):
    sub_grid = df_grid[df_grid["power"] == p]
    for pc in passes_by_power[p]:
        c = pass_colors.get(pc, "#333")
        line = sub_grid[sub_grid["pass_count"] == pc].sort_values("scan_speed")
        ax.plot(line["scan_speed"], line["depth_um_pred"], color=c, lw=1.8, label=f"pass={pc}")
        meas = line.dropna(subset=["depth_um_measured"])
        ax.scatter(meas["scan_speed"], meas["depth_um_measured"], color=c, s=35, zorder=5,
                   edgecolors="white", lw=0.5)
    ax.set_title(f"{p} W", fontsize=10)
    ax.set_xlabel("Tarama Hızı (mm/s)", fontsize=9)
    ax.legend(fontsize=6.5, ncol=2)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Ablasyon Derinliği (µm)", fontsize=9)
fig2.suptitle("Nihai Model (Tuned LightGBM) — Tam Ízgara Tahmini", fontsize=12, fontweight="bold")
fig2.tight_layout()
fig2.savefig("process_3/figures/fig18_final_grid_curves.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig18_final_grid_curves.png")

print("\nTamamlandı.")
