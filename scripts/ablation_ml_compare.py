#!/usr/bin/env python3
"""
Ablasyon Derinliği — ML Model Karşılaştırması
==============================================
  python ablation_ml_compare.py

• Yalnızca gerçek ölçümler kullanılır (ML ile doldurulmuş veri test'e girmez)
• 80/20 train-test split (seed=42, pass bazında stratify)
• 6 farklı model: Lin.Reg, Poly, SVR, RF, GBR, GPR
• Metrikler: RMSE, MAE, R² (test seti + stratified 5-fold CV)
• En iyi model ile tam ızgara tahmini
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# VERİ  —  ablation_matrix.py ile aynı kaynak
#           (scan_speed, pass): (depth_µm, n_samples)
# ──────────────────────────────────────────────────────────────────────────────
DATA = {
    (10,   1): (8.1,  1), (100,  1): (5.2,  1), (200,  1): (4.8,  1),
    (300,  1): (6.1,  1), (400,  1): (7.0,  1), (500,  1): (None, 0),
    (600,  1): (5.9,  1), (700,  1): (5.8,  1), (800,  1): (6.2,  1),
    (900,  1): (6.0,  1), (1000, 1): (None, 0), (1100, 1): (4.5,  1),
    (1200, 1): (5.0,  1), (1300, 1): (3.8,  1), (1400, 1): (6.5,  1),
    (1500, 1): (None, 0), (1600, 1): (4.2,  1), (1700, 1): (5.8,  1),
    (1800, 1): (5.5,  1), (1900, 1): (4.0,  1), (2000, 1): (5.8,  1),
    (2100, 1): (4.3,  1), (2200, 1): (None, 0), (2300, 1): (5.1,  1),
    (2400, 1): (5.3,  1), (2500, 1): (5.5,  1), (2600, 1): (5.8,  1),
    (2700, 1): (4.8,  1), (2800, 1): (5.5,  1), (2900, 1): (5.7,  1),
    (3000, 1): (None, 0),

    (10,   5): (22.0, 1), (100,  5): (15.0, 1), (200,  5): (12.0, 1),
    (300,  5): (18.0, 1), (400,  5): (8.5,  1), (500,  5): (None, 0),
    (600,  5): (14.0, 1), (700,  5): (17.0, 1), (800,  5): (16.0, 1),
    (900,  5): (18.0, 1), (1000, 5): (None, 0), (1100, 5): (12.0, 1),
    (1200, 5): (9.0,  1), (1300, 5): (14.0, 1), (1400, 5): (13.0, 1),
    (1500, 5): (None, 0), (1600, 5): (11.0, 1), (1700, 5): (17.0, 1),
    (1800, 5): (16.0, 1), (1900, 5): (15.0, 1), (2000, 5): (16.0, 1),
    (2100, 5): (10.0, 1), (2200, 5): (19.0, 2), (2300, 5): (16.0, 1),
    (2400, 5): (12.0, 1), (2500, 5): (15.0, 1), (2600, 5): (13.0, 1),
    (2700, 5): (14.0, 1), (2800, 5): (11.0, 1), (2900, 5): (16.0, 1),
    (3000, 5): (None, 0),

    (10,   10): (35.0, 1), (100,  10): (28.0, 1), (200,  10): (25.0, 1),
    (300,  10): (30.0, 1), (400,  10): (27.0, 1), (500,  10): (None, 0),
    (600,  10): (24.0, 1), (700,  10): (26.0, 1), (800,  10): (23.0, 1),
    (900,  10): (25.0, 1), (1000, 10): (None, 0), (1100, 10): (18.0, 1),
    (1200, 10): (22.0, 1), (1300, 10): (21.0, 1), (1400, 10): (24.0, 1),
    (1500, 10): (None, 0), (1600, 10): (16.0, 1), (1700, 10): (22.0, 1),
    (1800, 10): (20.0, 1), (1900, 10): (21.0, 1), (2000, 10): (21.0, 1),
    (2100, 10): (18.0, 1), (2200, 10): (None, 0), (2300, 10): (17.0, 1),
    (2400, 10): (18.0, 1), (2500, 10): (16.0, 1), (2600, 10): (19.0, 1),
    (2700, 10): (22.0, 1), (2800, 10): (20.0, 1), (2900, 10): (21.0, 1),
    (3000, 10): (None, 0),
}

POWER_W     = 1.65
SCAN_SPEEDS = list(range(10, 3100, 100))
SCAN_SPEEDS[0] = 10  # ilk eleman 10
SCAN_SPEEDS = sorted(set([10] + list(range(100, 3100, 100))))
PASSES      = [1, 5, 10]

# ──────────────────────────────────────────────────────────────────────────────
# ÖLÇÜLEN VERİYİ DATAFRAME'E AKTAR
# ──────────────────────────────────────────────────────────────────────────────
records = []
for (s, p), (d, n) in DATA.items():
    if d is not None and n > 0:
        records.append({"scan_speed": s, "pass_count": p, "depth_um": d, "n_samples": n})

df = pd.DataFrame(records)
print(f"Toplam ölçülen nokta: {len(df)}")
print(df.groupby("pass_count")["depth_um"].describe().round(2))

# ──────────────────────────────────────────────────────────────────────────────
# FEATURE MÜHENDİSLİĞİ
#   X1 = log(scan_speed)   — fiziksel sezgi: derinlik ∝ 1/hız
#   X2 = pass_count
# ──────────────────────────────────────────────────────────────────────────────
def make_features(scan_speed_arr, pass_count_arr):
    return np.column_stack([
        np.log(scan_speed_arr),
        pass_count_arr,
    ])

X = make_features(df["scan_speed"].values, df["pass_count"].values)
y = df["depth_um"].values

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN / TEST SPLIT  —  stratify by pass_count
# ──────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index.values,
    test_size=0.20, random_state=42,
    stratify=df["pass_count"].values
)

print(f"\nTrain: {len(y_train)} nokta  |  Test: {len(y_test)} nokta")
print(f"Test setindeki pass dağılımı: {dict(zip(*np.unique(df.loc[idx_test,'pass_count'], return_counts=True)))}")

# ──────────────────────────────────────────────────────────────────────────────
# MODELLER
# ──────────────────────────────────────────────────────────────────────────────
gpr_kernel = ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0], nu=1.5)

models = {
    "Linear Regression": Pipeline([
        ("sc", StandardScaler()),
        ("m",  LinearRegression()),
    ]),
    "Poly Regression (d=3)": Pipeline([
        ("poly", PolynomialFeatures(degree=3, include_bias=False)),
        ("sc",   StandardScaler()),
        ("m",    Ridge(alpha=0.1)),
    ]),
    "SVR (RBF)": Pipeline([
        ("sc", StandardScaler()),
        ("m",  SVR(kernel="rbf", C=100, epsilon=0.5)),
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=None, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42),
    "Gaussian Process": Pipeline([
        ("sc", StandardScaler()),
        ("m",  GaussianProcessRegressor(
            kernel=gpr_kernel, n_restarts_optimizer=10,
            normalize_y=True, random_state=42)),
    ]),
}

# ──────────────────────────────────────────────────────────────────────────────
# EĞİTİM + DEĞERLENDİRME
# ──────────────────────────────────────────────────────────────────────────────
results = []
predictions = {}

# Stratified K-Fold: her fold'da pass=1,5,10 dengeli dağılsın
strat_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pass_labels_all = df["pass_count"].values  # stratify için

for name, model in models.items():
    model.fit(X_train, y_train)
    y_hat = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_hat))
    mae  = mean_absolute_error(y_test, y_hat)
    r2   = r2_score(y_test, y_hat)

    # Stratified CV — her fold'da tüm pass seviyeleri temsil ediliyor
    cv_r2_scores   = []
    cv_rmse_scores = []
    for tr_idx, val_idx in strat_cv.split(X, pass_labels_all):
        model.fit(X[tr_idx], y[tr_idx])
        y_val = model.predict(X[val_idx])
        cv_r2_scores.append(r2_score(y[val_idx], y_val))
        cv_rmse_scores.append(np.sqrt(mean_squared_error(y[val_idx], y_val)))
    # Son fit = full X_train (model.predict(X_test) üstte zaten yapıldı)
    model.fit(X_train, y_train)

    cv_r2   = np.mean(cv_r2_scores)
    cv_rmse = np.mean(cv_rmse_scores)

    results.append({
        "Model":                  name,
        "Test RMSE (µm)":         round(rmse, 3),
        "Test MAE (µm)":          round(mae, 3),
        "Test R²":                round(r2, 4),
        "Stratified CV R²":       round(cv_r2, 4),
        "Stratified CV RMSE (µm)":round(cv_rmse, 3),
        "CV R² std":              round(np.std(cv_r2_scores), 4),
    })
    predictions[name] = y_hat
    print(f"  {name:<25}  Test RMSE={rmse:.3f}  Test R²={r2:.4f}  "
          f"StratCV R²={cv_r2:.4f} ±{np.std(cv_r2_scores):.4f}")

results_df = pd.DataFrame(results).sort_values("Stratified CV R²", ascending=False)
results_df.to_csv("results/ml_comparison_results.csv", index=False)
print("\nKaydedildi: ml_comparison_results.csv")
print("\n", results_df.to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 1: Model Karşılaştırma Tablosu + Scatter
# ──────────────────────────────────────────────────────────────────────────────
n_models = len(models)
fig1, axes = plt.subplots(2, 3, figsize=(16, 9))
fig1.suptitle("Model Karşılaştırması — Test Seti (yalnızca gerçek ölçümler)",
              fontsize=13, fontweight="bold")
axes = axes.flatten()

colors = plt.cm.tab10(np.linspace(0, 0.6, n_models))

res_lookup = {r["Model"]: r for r in results}
for ax, (name, y_hat), c in zip(axes, predictions.items(), colors):
    r2   = r2_score(y_test, y_hat)
    rmse = np.sqrt(mean_squared_error(y_test, y_hat))
    cv_r2 = res_lookup[name]["Stratified CV R²"]
    cv_std = res_lookup[name]["CV R² std"]

    # pass_count'a göre nokta rengi
    pass_vals = df.loc[idx_test, "pass_count"].values
    cmap_p    = {1: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c"}
    pc        = [cmap_p[p] for p in pass_vals]

    ax.scatter(y_test, y_hat, c=pc, s=60, zorder=3, edgecolors="white", lw=0.5)

    lim = [min(y_test.min(), y_hat.min()) - 1,
           max(y_test.max(), y_hat.max()) + 1]
    ax.plot(lim, lim, "k--", lw=1, alpha=0.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Gerçek (µm)", fontsize=8)
    ax.set_ylabel("Tahmin (µm)", fontsize=8)
    ax.set_title(
        f"{name}\nTest: RMSE={rmse:.2f}µm R²={r2:.3f}\n"
        f"StratCV: R²={cv_r2:.3f} ±{cv_std:.3f}",
        fontsize=7.5)

    legend_p = [mpatches.Patch(color=v, label=f"Pass={k}") for k, v in cmap_p.items()]
    ax.legend(handles=legend_p, fontsize=6, loc="upper left")
    ax.grid(alpha=0.3)

fig1.tight_layout()
fig1.savefig("process_1/figures/fig3_model_scatter.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig3_model_scatter.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 2: RMSE / R² Barchart
# ──────────────────────────────────────────────────────────────────────────────
fig2, axes_bar = plt.subplots(1, 3, figsize=(16, 4))
fig2.suptitle(
    "Model Performans Özeti  |  Stratified 5-Fold CV (pass bazında dengeli)",
    fontsize=12, fontweight="bold")

order    = results_df["Model"].tolist()
cv_r2s   = results_df["Stratified CV R²"].tolist()
cv_rmses = results_df["Stratified CV RMSE (µm)"].tolist()
cv_stds  = results_df["CV R² std"].tolist()
test_r2s = results_df["Test R²"].tolist()

# Renk: en iyi → yeşil, en kötü → kırmızı
bar_c = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(order)))

# --- Panel 1: Stratified CV R² ---
ax_r = axes_bar[0]
bars = ax_r.barh(order, cv_r2s, color=bar_c, xerr=cv_stds,
                 error_kw=dict(lw=1.5, capsize=3, capthick=1.5))
ax_r.set_xlabel("Stratified CV R²", fontsize=9)
ax_r.set_title("CV R²  (yüksek = iyi)\nerror bar = ±1 std fold", fontsize=9)
xlim_lo = min(0, min(cv_r2s) - 0.1)
ax_r.set_xlim(xlim_lo, 1.08)
ax_r.axvline(0.9, color="gray", ls="--", lw=0.8, alpha=0.6)
ax_r.axvline(0,   color="black", ls="-",  lw=0.5, alpha=0.4)
for bar, val in zip(bars, cv_r2s):
    ax_r.text(max(val, 0) + 0.02, bar.get_y() + bar.get_height() / 2,
              f"{val:.3f}", va="center", fontsize=8)

# --- Panel 2: Stratified CV RMSE ---
ax_rmse = axes_bar[1]
bar_c2 = bar_c[::-1]
bars2 = ax_rmse.barh(order, cv_rmses, color=bar_c2)
ax_rmse.set_xlabel("Stratified CV RMSE (µm)", fontsize=9)
ax_rmse.set_title("CV RMSE  (düşük = iyi)", fontsize=9)
for bar, val in zip(bars2, cv_rmses):
    ax_rmse.text(val + 0.05, bar.get_y() + bar.get_height() / 2,
                 f"{val:.2f}", va="center", fontsize=8)

# --- Panel 3: Test R² vs CV R² scatter ---
ax_cmp = axes_bar[2]
colors_dot = plt.cm.tab10(np.linspace(0, 0.6, len(order)))
for i, (name, tr2, cvr2) in enumerate(zip(order, test_r2s, cv_r2s)):
    ax_cmp.scatter(tr2, cvr2, color=colors_dot[i], s=80, zorder=3, label=name)
lim_lo = min(min(test_r2s), min(cv_r2s)) - 0.05
lim_hi = max(max(test_r2s), max(cv_r2s)) + 0.05
ax_cmp.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1, alpha=0.4,
            label="Test = CV")
ax_cmp.set_xlabel("Test R²", fontsize=9)
ax_cmp.set_ylabel("Stratified CV R²", fontsize=9)
ax_cmp.set_title("Test vs CV Karşılaştırma\n(köşegen = mükemmel uyum)", fontsize=9)
ax_cmp.legend(fontsize=6.5, loc="lower right")
ax_cmp.grid(alpha=0.3)

fig2.tight_layout()
fig2.savefig("process_1/figures/fig4_model_metrics.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig4_model_metrics.png")

# ──────────────────────────────────────────────────────────────────────────────
# EN İYİ MODEL İLE TAM IZGARA TAHMİNİ
# ──────────────────────────────────────────────────────────────────────────────
best_name  = results_df.iloc[0]["Model"]
best_model = models[best_name]
print(f"\nEn iyi model: {best_name}")

# Tüm (scan_speed × pass) kombinasyonları
all_speeds = sorted(set([10] + list(range(100, 3100, 100))))
grid_rows  = []
for p in PASSES:
    for s in all_speeds:
        grid_rows.append({"scan_speed": s, "pass_count": p})

df_grid = pd.DataFrame(grid_rows)
X_grid  = make_features(df_grid["scan_speed"].values, df_grid["pass_count"].values)

# GPR ise std da al
if "Gaussian Process" in best_name:
    sc      = best_model.named_steps["sc"]
    gpr_m   = best_model.named_steps["m"]
    X_sc    = sc.transform(X_grid)
    y_grid, y_grid_std = gpr_m.predict(X_sc, return_std=True)
else:
    y_grid     = best_model.predict(X_grid)
    y_grid_std = np.zeros(len(y_grid))

df_grid["depth_um_pred"] = y_grid
df_grid["depth_um_std"]  = y_grid_std

# Gerçek ölçümleri ekle
measured_map = {(row.scan_speed, row.pass_count): row.depth_um
                for row in df.itertuples()}
df_grid["depth_um_measured"] = df_grid.apply(
    lambda r: measured_map.get((r.scan_speed, r.pass_count), np.nan), axis=1)
df_grid["is_predicted"] = df_grid["depth_um_measured"].isna()
df_grid["power_W"]      = POWER_W

df_grid.to_csv("results/ablation_grid_predictions.csv", index=False, float_format="%.4f")
print("Kaydedildi: ablation_grid_predictions.csv")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 3: Tam Matris — Tamamlanmış Derinlik Haritası
# ──────────────────────────────────────────────────────────────────────────────
n_speed = len(all_speeds)
n_pass  = len(PASSES)

grid_depth = df_grid.pivot(index="pass_count", columns="scan_speed",
                            values="depth_um_pred").reindex(index=PASSES, columns=all_speeds)
grid_std   = df_grid.pivot(index="pass_count", columns="scan_speed",
                            values="depth_um_std").reindex(index=PASSES, columns=all_speeds)
grid_meas  = df_grid.pivot(index="pass_count", columns="scan_speed",
                            values="depth_um_measured").reindex(index=PASSES, columns=all_speeds)

norm_d = Normalize(vmin=df_grid["depth_um_pred"].min(),
                   vmax=df_grid["depth_um_pred"].max())
cmap_d = "plasma"

fig3, axes3 = plt.subplots(2, 1, figsize=(24, 8),
                            gridspec_kw={"hspace": 0.6})
fig3.suptitle(
    f"Ablasyon Derinliği — {best_name} ile Tamamlanmış Matris  "
    f"|  Power = {POWER_W} W  |  (µm)",
    fontsize=12, fontweight="bold", y=1.01)

speed_labels_all = [str(s) for s in all_speeds]
pass_labels      = [f"Pass={p}" for p in PASSES]

for ax, (title, show_std) in zip(axes3, [
    ("Ölçülen (tam renk) + Tahmin (★)", True),
    ("Sadece Tahmin Değerleri — Tam Matris", False),
]):
    ax.set_title(title, fontsize=10)
    for pi, p in enumerate(PASSES):
        for si, s in enumerate(all_speeds):
            d    = grid_depth.loc[p, s]
            std  = grid_std.loc[p, s]
            meas = grid_meas.loc[p, s]
            is_p = np.isnan(meas)

            c       = plt.cm.get_cmap(cmap_d)(norm_d(d))
            bright  = 0.299*c[0] + 0.587*c[1] + 0.114*c[2]
            tc      = "white" if bright < 0.55 else "black"

            # predicted hücreler hafif soluk
            alpha = 1.0 if not is_p else 0.75
            rect  = plt.Rectangle([si - 0.5, pi - 0.5], 1, 1,
                                   color=(*c[:3], alpha),
                                   ec="white", lw=0.5)
            ax.add_patch(rect)

            if show_std and is_p:
                label = f"★{d:.1f}\n±{std:.1f}"
            else:
                label = f"{d:.1f}"
            ax.text(si, pi, label, ha="center", va="center",
                    fontsize=5.0, color=tc, fontweight="bold")

    ax.set_xlim(-0.5, n_speed - 0.5)
    ax.set_ylim(-0.5, n_pass - 0.5)
    ax.set_xticks(range(n_speed))
    ax.set_xticklabels(speed_labels_all, rotation=90, fontsize=6.5)
    ax.set_yticks(range(n_pass))
    ax.set_yticklabels(pass_labels, fontsize=9)
    ax.set_xlabel("Tarama Hızı (mm/s)", fontsize=9)

sm = plt.cm.ScalarMappable(cmap=cmap_d, norm=norm_d)
sm.set_array([])
cb = fig3.colorbar(sm, ax=axes3.ravel().tolist(), fraction=0.012, pad=0.01)
cb.set_label("Ablasyon Derinliği (µm)", fontsize=9)

fig3.savefig("process_1/figures/fig5_best_model_matrix.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig5_best_model_matrix.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 4: Her pass için derinlik eğrisi (ölçülen + tahmin)
# ──────────────────────────────────────────────────────────────────────────────
fig4, ax4 = plt.subplots(figsize=(14, 5))
ax4.set_title(
    f"Ablasyon Derinliği vs Tarama Hızı  |  {best_name}  |  Power={POWER_W} W",
    fontsize=11)

colors_p = {1: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c"}

for p in PASSES:
    sub   = df_grid[df_grid["pass_count"] == p].sort_values("scan_speed")
    meas  = df[df["pass_count"] == p].sort_values("scan_speed")
    c     = colors_p[p]

    ax4.plot(sub["scan_speed"], sub["depth_um_pred"],
             color=c, lw=2, label=f"Pass={p} (tahmin)")
    if "depth_um_std" in sub.columns and sub["depth_um_std"].sum() > 0:
        ax4.fill_between(sub["scan_speed"],
                         sub["depth_um_pred"] - sub["depth_um_std"],
                         sub["depth_um_pred"] + sub["depth_um_std"],
                         color=c, alpha=0.15)
    ax4.scatter(meas["scan_speed"], meas["depth_um"],
                color=c, s=55, zorder=5, marker="o",
                edgecolors="white", lw=0.8, label=f"Pass={p} (ölçüm)")

ax4.set_xlabel("Tarama Hızı (mm/s)", fontsize=10)
ax4.set_ylabel("Ablasyon Derinliği (µm)", fontsize=10)
ax4.legend(fontsize=8, ncol=3)
ax4.grid(alpha=0.3)
fig4.tight_layout()
fig4.savefig("process_1/figures/fig6_depth_curves.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig6_depth_curves.png")

print("\nTamamlandı.")
