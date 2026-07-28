#!/usr/bin/env python3
"""
Ablasyon Derinliği — Çoklu Güç Seviyesi ML Model Karşılaştırması
===================================================================
    python ablation_ml_compare_multipower.py

Fark (v1'e göre):
  • Tek güç seviyesi (1.65 W) yerine metadata dosyalarındaki TÜM güç
    seviyeleri (1.45 / 1.60 / 1.65 / 1.85 W) kullanılıyor.
  • Derinlik ölçümü olarak metadata'daki "Range(micron)" sütunu kullanılıyor.
  • Özellikler: log(tarama hızı), geçiş sayısı, GÜÇ (yeni).
  • Train/test ayrımı ve stratified CV artık güç seviyesine göre yapılıyor.

Fark (v2 — processdiary_2, 23.07.2026):
  • Veri data/metadata/ altından okunuyor; 4 yeni metadata dosyası eklendi
    (13072026, 14072026, 16072026, 21072026), 1.45 W Silicon Wafer verisi
    45 → 171 satıra çıktı.
  • 21072026_metadata.xlsx yeni bir malzeme getirdi: Stainless Steel.
    Bu script yalnızca Silicon Wafer'ı modelliyor (Stainless Steel için
    henüz tek güç/tek pass — ayrı model kurmaya yetecek veri yok); Stainless
    Steel verisi ayrıca özetleniyor.
  • En iyi modelin out-of-fold (CV) tahminlerinden derinlik-kategorisi
    confusion matrix'i üretiliyor (regresyon problemi olduğu için
    "confusion matrix" derinliği çeyreklik dilimlere bölerek elde ediliyor).

Fark (v3 — processdiary_3, 28.07.2026):
  • 06082025_metadata.xlsx eklendi: 1.85 W için düşük hız (10–500 mm/s)
    boşluğunu dolduruyor (87 tamamen yeni nokta) + 36 satırı 11.06.2025
    tarihli örneklerin (sample_date=21052025) TEKRAR ölçümü — aynı
    (hız, pass, örnek no) için farklı Range(micron) değeri veriyor.
    Bu replike çiftlerde ortalama fark ~6.6 µm (~%31) — ciddi bir
    ölçüm tekrarlanabilirlik sorununa işaret ediyor, ayrıca değerlendirilmeli.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix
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
# VERİ — tüm metadata dosyalarını birleştir
#   Range(micron) = ölçülen ablasyon derinliği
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
print(f"Toplam ham satır (tüm malzemeler, dedup öncesi): {len(raw_all)}  |  Malzemeler: {sorted(raw_all['material'].unique())}")

# ──────────────────────────────────────────────────────────────────────────────
# ÇAKIŞAN TEKRAR ÖLÇÜMLER — aynı fiziksel örneğin (aynı material, power, hız,
# pass, sample_date, sample_no) birden fazla dosyada farklı değerle ölçülmesi.
# Karar: ESKİ veri (METADATA_FILES'ta önce gelen dosya) korunur, yeni atılır.
# (processdiary_3'te tespit edilen 36 satırlık uyuşmazlık — bkz. rapor Bölüm 11.)
# ──────────────────────────────────────────────────────────────────────────────
dedup_key = ["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"]
n_before = len(raw_all)
raw_all = raw_all.drop_duplicates(subset=dedup_key, keep="first")
n_dropped = n_before - len(raw_all)
print(f"Çakışan tekrar ölçüm (yeni dosyadan atılan): {n_dropped} satır")
print(f"Toplam ham satır (dedup sonrası): {len(raw_all)}")

# Stainless Steel'i ayrı özetle — tek güç/tek pass, henüz ayrı model için yetersiz
steel = raw_all[raw_all["material"] == "Stainless Steel"]
if len(steel):
    print(f"\nStainless Steel (henüz modellenmiyor): {len(steel)} ölçüm, "
          f"güç={sorted(steel['power'].unique())}, pass={sorted(steel['pass_count'].unique())}, "
          f"hız={steel['scan_speed'].min()}-{steel['scan_speed'].max()} mm/s, "
          f"derinlik={steel['depth_um'].min()}-{steel['depth_um'].max()} µm")

raw = raw_all[raw_all["material"] == "Silicon Wafer"].drop(columns="material")
print(f"\nModellenen (Silicon Wafer) ham satır: {len(raw)}  |  Güç seviyeleri: {sorted(raw['power'].unique())}")

# Tekrarlı (power, scan_speed, pass) kombinasyonlarını ortalayarak birleştir
df = (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
         .agg(depth_um=("depth_um", "mean"), n_samples=("depth_um", "size")))
print(f"Tekil (power, hız, pass) kombinasyonu: {len(df)}  "
      f"(tekrarlı: {(df['n_samples'] > 1).sum()})")
print(df.groupby("power")["depth_um"].describe().round(2))

# ──────────────────────────────────────────────────────────────────────────────
# ÖZELLİK MÜHENDİSLİĞİ
#   X1 = log(scan_speed)   X2 = pass_count   X3 = power  (YENİ)
# ──────────────────────────────────────────────────────────────────────────────
def make_features(scan_speed_arr, pass_count_arr, power_arr):
    return np.column_stack([
        np.log(scan_speed_arr),
        pass_count_arr,
        power_arr,
    ])

X = make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)
y = df["depth_um"].values
power_labels = df["power"].astype(str).values  # stratify anahtarı artık GÜÇ (kategorik)

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN / TEST SPLIT — güç seviyesine göre stratify
# ──────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index.values,
    test_size=0.20, random_state=42,
    stratify=power_labels,
)
print(f"\nTrain: {len(y_train)} nokta  |  Test: {len(y_test)} nokta")
print(f"Test setindeki güç dağılımı: "
      f"{dict(zip(*np.unique(df.loc[idx_test,'power'], return_counts=True)))}")

# ──────────────────────────────────────────────────────────────────────────────
# MODELLER — v1 ile birebir aynı (yalnızca girdi boyutu 2→3)
# ──────────────────────────────────────────────────────────────────────────────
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

# ──────────────────────────────────────────────────────────────────────────────
# EĞİTİM + DEĞERLENDİRME
# ──────────────────────────────────────────────────────────────────────────────
results = []
predictions = {}
oof_pred = {name: np.zeros(len(y)) for name in models}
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
        oof_pred[name][val_idx] = y_val
    model.fit(X_train, y_train)

    cv_r2, cv_rmse = np.mean(cv_r2_scores), np.mean(cv_rmse_scores)
    results.append({
        "Model": name,
        "Test RMSE (µm)": round(rmse, 3),
        "Test MAE (µm)": round(mae, 3),
        "Test R²": round(r2, 4),
        "Stratified CV R²": round(cv_r2, 4),
        "Stratified CV RMSE (µm)": round(cv_rmse, 3),
        "CV R² std": round(np.std(cv_r2_scores), 4),
    })
    predictions[name] = y_hat
    print(f"  {name:<25}  Test RMSE={rmse:.3f}  Test R²={r2:.4f}  "
          f"StratCV R²={cv_r2:.4f} ±{np.std(cv_r2_scores):.4f}")

results_df = pd.DataFrame(results).sort_values("Stratified CV R²", ascending=False)
results_df.to_csv("results/ml_comparison_results_multipower.csv", index=False)
print("\nKaydedildi: ml_comparison_results_multipower.csv")
print("\n", results_df.to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
print(f"\nEn iyi model: {best_name}")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 1: Veri genel bakış — derinlik vs hız, renk=güç, şekil=pass
# ──────────────────────────────────────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(11, 6))
power_colors = {1.45: "#3b82f6", 1.60: "#22c55e", 1.65: "#f59e0b", 1.85: "#ef4444"}
pass_markers = {1: "o", 5: "s", 10: "^", 15: "D", 20: "P", 25: "X", 30: "v", 40: "*", 50: "h"}
for p, sub in df.groupby("power"):
    for pc, sub2 in sub.groupby("pass_count"):
        ax1.scatter(sub2["scan_speed"], sub2["depth_um"],
                    color=power_colors.get(p, "#999"), marker=pass_markers.get(pc, "o"),
                    s=45, alpha=0.85, edgecolors="white", lw=0.4)
ax1.set_xlabel("Tarama Hızı (mm/s)")
ax1.set_ylabel("Ablasyon Derinliği (µm)")
ax1.set_title(f"Tüm Güç Seviyeleri — Ölçülen Derinlik  (n={len(df)} kombinasyon, {len(raw)} ham ölçüm)")
ax1.grid(alpha=0.3)
power_handles = [mpatches.Patch(color=c, label=f"{p} W") for p, c in power_colors.items() if p in df["power"].unique()]
leg1 = ax1.legend(handles=power_handles, title="Güç", loc="upper right", fontsize=8)
ax1.add_artist(leg1)
fig1.tight_layout()
fig1.savefig("process_3/figures/fig7_data_overview_multipower.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig7_data_overview_multipower.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 2: Model karşılaştırma özet (CV R², CV RMSE, Test vs CV)
# ──────────────────────────────────────────────────────────────────────────────
fig2, axes_bar = plt.subplots(1, 3, figsize=(16, 4))
fig2.suptitle("Model Performans Özeti — Çoklu Güç Seviyesi  |  Stratified 5-Fold CV (güce göre dengeli)",
              fontsize=12, fontweight="bold")

order = results_df["Model"].tolist()
cv_r2s = results_df["Stratified CV R²"].tolist()
cv_rmses = results_df["Stratified CV RMSE (µm)"].tolist()
cv_stds = results_df["CV R² std"].tolist()
test_r2s = results_df["Test R²"].tolist()
bar_c = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(order)))

ax_r = axes_bar[0]
bars = ax_r.barh(order, cv_r2s, color=bar_c, xerr=cv_stds, error_kw=dict(lw=1.5, capsize=3, capthick=1.5))
ax_r.set_xlabel("Stratified CV R²"); ax_r.set_title("CV R²  (yüksek = iyi)", fontsize=9)
ax_r.set_xlim(min(0, min(cv_r2s) - 0.1), 1.08)
ax_r.axvline(0.9, color="gray", ls="--", lw=0.8, alpha=0.6)
for bar, val in zip(bars, cv_r2s):
    ax_r.text(max(val, 0) + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)

ax_rmse = axes_bar[1]
bars2 = ax_rmse.barh(order, cv_rmses, color=bar_c[::-1])
ax_rmse.set_xlabel("Stratified CV RMSE (µm)"); ax_rmse.set_title("CV RMSE  (düşük = iyi)", fontsize=9)
for bar, val in zip(bars2, cv_rmses):
    ax_rmse.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)

ax_cmp = axes_bar[2]
colors_dot = plt.cm.tab10(np.linspace(0, 0.6, len(order)))
for i, (name, tr2, cvr2) in enumerate(zip(order, test_r2s, cv_r2s)):
    ax_cmp.scatter(tr2, cvr2, color=colors_dot[i], s=80, zorder=3, label=name)
lim_lo = min(min(test_r2s), min(cv_r2s)) - 0.05
lim_hi = max(max(test_r2s), max(cv_r2s)) + 0.05
ax_cmp.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1, alpha=0.4, label="Test = CV")
ax_cmp.set_xlabel("Test R²"); ax_cmp.set_ylabel("Stratified CV R²")
ax_cmp.set_title("Test vs CV Karşılaştırma", fontsize=9)
ax_cmp.legend(fontsize=6.5, loc="lower right"); ax_cmp.grid(alpha=0.3)

fig2.tight_layout()
fig2.savefig("process_3/figures/fig8_model_metrics_multipower.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig8_model_metrics_multipower.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 3: Her güç seviyesi için ayrı panel — derinlik vs hız eğrisi
# ──────────────────────────────────────────────────────────────────────────────
powers_sorted = sorted(df["power"].unique())
fig3, axes3 = plt.subplots(1, len(powers_sorted), figsize=(5.2 * len(powers_sorted), 4.6), sharey=True)
if len(powers_sorted) == 1:
    axes3 = [axes3]
pass_colors = {1: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c", 15: "#d62728", 20: "#9467bd",
               25: "#8c564b", 30: "#e377c2", 40: "#7f7f7f", 50: "#bcbd22"}

for ax, p in zip(axes3, powers_sorted):
    sub = df[df["power"] == p]
    speed_min, speed_max = sub["scan_speed"].min(), sub["scan_speed"].max()
    speed_grid = np.linspace(speed_min, speed_max, 60)
    for pc in sorted(sub["pass_count"].unique()):
        c = pass_colors.get(pc, "#333")
        meas = sub[sub["pass_count"] == pc].sort_values("scan_speed")
        ax.scatter(meas["scan_speed"], meas["depth_um"], color=c, s=40, zorder=5,
                   edgecolors="white", lw=0.6, label=f"pass={pc}")
        X_line = make_features(speed_grid, np.full_like(speed_grid, pc), np.full_like(speed_grid, p))
        y_line = best_model.predict(X_line)
        ax.plot(speed_grid, y_line, color=c, lw=1.6, alpha=0.8)
    ax.set_title(f"Power = {p} W  (n={len(sub)})", fontsize=10)
    ax.set_xlabel("Tarama Hızı (mm/s)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, ncol=2)
axes3[0].set_ylabel("Ablasyon Derinliği (µm)", fontsize=9)
fig3.suptitle(f"Derinlik vs Tarama Hızı — Güç Seviyesine Göre  |  Model: {best_name}", fontsize=12, fontweight="bold")
fig3.tight_layout()
fig3.savefig("process_3/figures/fig9_power_depth_curves.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig9_power_depth_curves.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 4: Confusion Matrix — derinlik kategorisi (regresyon → 4 sınıf)
#   Bu bir sınıflandırma problemi değil; "confusion matrix" isteği üzerine
#   ölçülen derinlik çeyreklik dilimlere (Q1..Q4) bölünüp en iyi modelin
#   out-of-fold (CV) tahmini aynı sınıra göre sınıflandırılıyor.
# ──────────────────────────────────────────────────────────────────────────────
y_true_all = y
y_pred_all = oof_pred[best_name]

bin_labels = ["Sığ (Q1)", "Orta-düşük (Q2)", "Orta-yüksek (Q3)", "Derin (Q4)"]
_, edges = pd.qcut(y_true_all, q=4, labels=False, retbins=True)
edges = edges.copy()
edges[0], edges[-1] = -np.inf, np.inf

true_bins = pd.cut(y_true_all, bins=edges, labels=bin_labels)
pred_bins = pd.cut(y_pred_all, bins=edges, labels=bin_labels)

cm = confusion_matrix(true_bins, pred_bins, labels=bin_labels)
acc = np.trace(cm) / cm.sum()
true_idx = np.array([bin_labels.index(b) for b in true_bins])
pred_idx = np.array([bin_labels.index(b) for b in pred_bins])
tol_acc = (np.abs(true_idx - pred_idx) <= 1).mean()

print(f"\nConfusion matrix ({best_name}, OOF tahmin, derinlik çeyreklikleri):")
print(f"  Sınır değerleri (µm): {[round(e, 2) for e in edges[1:-1]]}")
print(f"  Tam isabet oranı: {acc:.3f}  |  ±1 dilim tolerans: {tol_acc:.3f}")
print(pd.DataFrame(cm, index=bin_labels, columns=bin_labels))

pd.DataFrame(cm, index=bin_labels, columns=bin_labels).to_csv("results/confusion_matrix_multipower.csv")
print("Kaydedildi: confusion_matrix_multipower.csv")

fig4, ax4 = plt.subplots(figsize=(6.5, 5.5))
im = ax4.imshow(cm, cmap="Blues")
ax4.set_xticks(range(4)); ax4.set_xticklabels(bin_labels, rotation=30, ha="right", fontsize=9)
ax4.set_yticks(range(4)); ax4.set_yticklabels(bin_labels, fontsize=9)
ax4.set_xlabel("Tahmin edilen kategori"); ax4.set_ylabel("Gerçek kategori")
ax4.set_title(f"Confusion Matrix — Derinlik Kategorisi\n{best_name}, OOF CV tahmini  |  "
              f"İsabet={acc:.1%}, ±1 dilim={tol_acc:.1%}", fontsize=10)
for i in range(4):
    for j in range(4):
        v = cm[i, j]
        ax4.text(j, i, str(v), ha="center", va="center", fontsize=12,
                 color="white" if v > cm.max() / 2 else "black", fontweight="bold")
fig4.colorbar(im, ax=ax4, fraction=0.046, pad=0.04, label="Örnek sayısı")
fig4.tight_layout()
fig4.savefig("process_3/figures/fig10_confusion_matrix_multipower.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig10_confusion_matrix_multipower.png")

print("\nTamamlandı.")
