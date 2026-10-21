#!/usr/bin/env python3
"""
Ablasyon Derinliği — Matris Görselleştirme & ML Boşluk Doldurma
=================================================================
Kullanım:
    python ablation_matrix.py

Veri yapısı (DATA dict):
    (scan_speed, pass_count) : (depth_um, n_samples)
    n_samples = 0  →  EKSİK, ML ile tahmin edilecek
    n_samples = 1  →  tek ölçüm (replika yok)
    n_samples ≥ 2  →  replikalı ölçüm
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, Normalize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# PARAMETRELER
# ──────────────────────────────────────────────────────────────────────────────
POWER_W = 1.65

SCAN_SPEEDS = [
    10, 100, 200, 300, 400, 500, 600, 700, 800, 900,
    1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800,
    1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700,
    2800, 2900, 3000,
]

PASSES = [1, 5, 10]

# ──────────────────────────────────────────────────────────────────────────────
# VERİ  —  kendi ölçümlerinizi buraya girin
#           (scan_speed, pass): (depth_µm, n_samples)
#   depth_µm  = None  →  EKSİK
#   n_samples = 0     →  EKSİK (ML ile doldurulacak)
#   n_samples ≥ 2     →  replikalı (ortalama değer girin)
# ──────────────────────────────────────────────────────────────────────────────
DATA = {
    # ── Pass = 1 ──────────────────────────────────────────────────────────────
    (10,   1): (8.1,  1),
    (100,  1): (5.2,  1),
    (200,  1): (4.8,  1),
    (300,  1): (6.1,  1),
    (400,  1): (7.0,  1),
    (500,  1): (None, 0),   # EKSİK
    (600,  1): (5.9,  1),
    (700,  1): (5.8,  1),
    (800,  1): (6.2,  1),
    (900,  1): (6.0,  1),
    (1000, 1): (None, 0),   # EKSİK
    (1100, 1): (4.5,  1),
    (1200, 1): (5.0,  1),
    (1300, 1): (3.8,  1),
    (1400, 1): (6.5,  1),
    (1500, 1): (None, 0),   # EKSİK
    (1600, 1): (4.2,  1),
    (1700, 1): (5.8,  1),
    (1800, 1): (5.5,  1),
    (1900, 1): (4.0,  1),
    (2000, 1): (5.8,  1),
    (2100, 1): (4.3,  1),
    (2200, 1): (None, 0),   # EKSİK
    (2300, 1): (5.1,  1),
    (2400, 1): (5.3,  1),
    (2500, 1): (5.5,  1),
    (2600, 1): (5.8,  1),
    (2700, 1): (4.8,  1),
    (2800, 1): (5.5,  1),
    (2900, 1): (5.7,  1),
    (3000, 1): (None, 0),   # EKSİK

    # ── Pass = 5 ──────────────────────────────────────────────────────────────
    (10,   5): (22.0, 1),
    (100,  5): (15.0, 1),
    (200,  5): (12.0, 1),
    (300,  5): (18.0, 1),
    (400,  5): (8.5,  1),
    (500,  5): (None, 0),   # EKSİK
    (600,  5): (14.0, 1),
    (700,  5): (17.0, 1),
    (800,  5): (16.0, 1),
    (900,  5): (18.0, 1),
    (1000, 5): (None, 0),   # EKSİK
    (1100, 5): (12.0, 1),
    (1200, 5): (9.0,  1),
    (1300, 5): (14.0, 1),
    (1400, 5): (13.0, 1),
    (1500, 5): (None, 0),   # EKSİK
    (1600, 5): (11.0, 1),
    (1700, 5): (17.0, 1),
    (1800, 5): (16.0, 1),
    (1900, 5): (15.0, 1),
    (2000, 5): (16.0, 1),
    (2100, 5): (10.0, 1),
    (2200, 5): (19.0, 2),   # replikalı — ortalama değer
    (2300, 5): (16.0, 1),
    (2400, 5): (12.0, 1),
    (2500, 5): (15.0, 1),
    (2600, 5): (13.0, 1),
    (2700, 5): (14.0, 1),
    (2800, 5): (11.0, 1),
    (2900, 5): (16.0, 1),
    (3000, 5): (None, 0),   # EKSİK

    # ── Pass = 10 ─────────────────────────────────────────────────────────────
    (10,   10): (35.0, 1),
    (100,  10): (28.0, 1),
    (200,  10): (25.0, 1),
    (300,  10): (30.0, 1),
    (400,  10): (27.0, 1),
    (500,  10): (None, 0),  # EKSİK
    (600,  10): (24.0, 1),
    (700,  10): (26.0, 1),
    (800,  10): (23.0, 1),
    (900,  10): (25.0, 1),
    (1000, 10): (None, 0),  # EKSİK
    (1100, 10): (18.0, 1),
    (1200, 10): (22.0, 1),
    (1300, 10): (21.0, 1),
    (1400, 10): (24.0, 1),
    (1500, 10): (None, 0),  # EKSİK
    (1600, 10): (16.0, 1),
    (1700, 10): (22.0, 1),
    (1800, 10): (20.0, 1),
    (1900, 10): (21.0, 1),
    (2000, 10): (21.0, 1),
    (2100, 10): (18.0, 1),
    (2200, 10): (None, 0),  # EKSİK
    (2300, 10): (17.0, 1),
    (2400, 10): (18.0, 1),
    (2500, 10): (16.0, 1),
    (2600, 10): (19.0, 1),
    (2700, 10): (22.0, 1),
    (2800, 10): (20.0, 1),
    (2900, 10): (21.0, 1),
    (3000, 10): (None, 0),  # EKSİK
}

# ──────────────────────────────────────────────────────────────────────────────
# MATRİS OLUŞTURMA
# ──────────────────────────────────────────────────────────────────────────────
n_pass  = len(PASSES)
n_speed = len(SCAN_SPEEDS)

depth_mat  = np.full((n_pass, n_speed), np.nan)
nsamp_mat  = np.zeros((n_pass, n_speed), dtype=int)

for pi, p in enumerate(PASSES):
    for si, s in enumerate(SCAN_SPEEDS):
        key = (s, p)
        if key in DATA:
            d, n = DATA[key]
            nsamp_mat[pi, si] = n
            if d is not None:
                depth_mat[pi, si] = d

# ──────────────────────────────────────────────────────────────────────────────
# ML — Gaussian Process Regression
#      Özellikler: [log(scan_speed), pass_count]
#      Hedef:      depth_µm
# ──────────────────────────────────────────────────────────────────────────────
train_X, train_y = [], []
for pi, p in enumerate(PASSES):
    for si, s in enumerate(SCAN_SPEEDS):
        if nsamp_mat[pi, si] > 0 and not np.isnan(depth_mat[pi, si]):
            train_X.append([np.log(s), p])
            train_y.append(depth_mat[pi, si])

X_train = np.array(train_X)
y_train = np.array(train_y)

all_X = np.array([[np.log(s), p]
                  for p in PASSES
                  for s in SCAN_SPEEDS])

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_train)
X_all_sc = scaler.transform(all_X)

kernel = ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0], nu=1.5)
gpr    = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10,
                                   normalize_y=True, random_state=42)
gpr.fit(X_tr_sc, y_train)
y_pred, y_std = gpr.predict(X_all_sc, return_std=True)

depth_filled = depth_mat.copy()
std_mat      = np.zeros((n_pass, n_speed))
idx = 0
for pi in range(n_pass):
    for si in range(n_speed):
        if nsamp_mat[pi, si] == 0:
            depth_filled[pi, si] = y_pred[idx]
        std_mat[pi, si] = y_std[idx]
        idx += 1

print(f"Eğitim R²          : {gpr.score(X_tr_sc, y_train):.4f}")
print(f"Tahmin edilen hücre: {(nsamp_mat == 0).sum()}")

# ──────────────────────────────────────────────────────────────────────────────
# RENK HARİTASI
# ──────────────────────────────────────────────────────────────────────────────
DEPTH_CMAP = "plasma"
d_min = np.nanmin(depth_filled)
d_max = np.nanmax(depth_filled)
norm_d = Normalize(vmin=d_min, vmax=d_max)


def depth_color(d):
    return plt.cm.get_cmap(DEPTH_CMAP)(norm_d(d))


def text_color(rgba):
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.55 else "black"


# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 1: Veri Durumu Matrisi  (ölçülen derinlikler + EKSİK)
# ──────────────────────────────────────────────────────────────────────────────
speed_labels = [str(s) for s in SCAN_SPEEDS]
pass_labels  = [f"Pass = {p}" for p in PASSES]

fig1, ax1 = plt.subplots(figsize=(22, 3.5))
fig1.suptitle(
    f"Veri Durumu Matrisi  |  Power = {POWER_W} W  |  Hücre = Ablasyon Derinliği (µm)",
    fontsize=12, fontweight="bold")

for pi in range(n_pass):
    for si in range(n_speed):
        n = nsamp_mat[pi, si]
        d = depth_mat[pi, si]
        if n == 0:
            color  = "#e74c3c"
            label  = "EKSİK"
            tc     = "white"
        elif n >= 2:
            c      = depth_color(d)
            color  = c
            label  = f"{d:.1f}\nn={n}"
            tc     = text_color(c)
        else:
            c      = depth_color(d)
            color  = c
            label  = f"{d:.1f}"
            tc     = text_color(c)

        rect = plt.Rectangle([si - 0.5, pi - 0.5], 1, 1,
                              color=color, ec="white", lw=0.8)
        ax1.add_patch(rect)
        ax1.text(si, pi, label, ha="center", va="center",
                 fontsize=5.5, color=tc, fontweight="bold")

ax1.set_xlim(-0.5, n_speed - 0.5)
ax1.set_ylim(-0.5, n_pass - 0.5)
ax1.set_xticks(range(n_speed))
ax1.set_xticklabels(speed_labels, rotation=90, fontsize=7)
ax1.set_yticks(range(n_pass))
ax1.set_yticklabels(pass_labels, fontsize=9)
ax1.set_xlabel("Tarama Hızı (mm/s)", fontsize=9)

legend_handles = [
    mpatches.Patch(color="#e74c3c", label="EKSİK — deney gerekli"),
    mpatches.Patch(color="#6a0dad", label="MEVCUT (1 ölçüm)"),
    mpatches.Patch(color="#2e004f", label="MEVCUT (≥2 replika)"),
]
ax1.legend(handles=legend_handles, loc="upper right",
           bbox_to_anchor=(1.13, 1.0), fontsize=8, framealpha=0.9)

sm = plt.cm.ScalarMappable(cmap=DEPTH_CMAP, norm=norm_d)
sm.set_array([])
cb = fig1.colorbar(sm, ax=ax1, fraction=0.012, pad=0.01)
cb.set_label("Ablasyon Derinliği (µm)", fontsize=8)

fig1.tight_layout()
fig1.savefig("process_1/figures/fig1_data_status.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig1_data_status.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 1 (EN) — İngilizce versiyon, aynı veri/renk kodlaması
# ──────────────────────────────────────────────────────────────────────────────
fig1_en, ax1_en = plt.subplots(figsize=(22, 3.5))
fig1_en.suptitle(
    f"Data Status Matrix  |  Power = {POWER_W} W  |  Cell = Ablation Depth (µm)",
    fontsize=12, fontweight="bold")

for pi in range(n_pass):
    for si in range(n_speed):
        n = nsamp_mat[pi, si]
        d = depth_mat[pi, si]
        if n == 0:
            color  = "#e74c3c"
            label  = "MISSING"
            tc     = "white"
        elif n >= 2:
            c      = depth_color(d)
            color  = c
            label  = f"{d:.1f}\nn={n}"
            tc     = text_color(c)
        else:
            c      = depth_color(d)
            color  = c
            label  = f"{d:.1f}"
            tc     = text_color(c)

        rect = plt.Rectangle([si - 0.5, pi - 0.5], 1, 1,
                              color=color, ec="white", lw=0.8)
        ax1_en.add_patch(rect)
        ax1_en.text(si, pi, label, ha="center", va="center",
                     fontsize=5.5, color=tc, fontweight="bold")

ax1_en.set_xlim(-0.5, n_speed - 0.5)
ax1_en.set_ylim(-0.5, n_pass - 0.5)
ax1_en.set_xticks(range(n_speed))
ax1_en.set_xticklabels(speed_labels, rotation=90, fontsize=7)
ax1_en.set_yticks(range(n_pass))
ax1_en.set_yticklabels(pass_labels, fontsize=9)
ax1_en.set_xlabel("Scan Speed (mm/s)", fontsize=9)

legend_handles_en = [
    mpatches.Patch(color="#e74c3c", label="MISSING — experiment needed"),
    mpatches.Patch(color="#6a0dad", label="AVAILABLE (1 measurement)"),
    mpatches.Patch(color="#2e004f", label="AVAILABLE (≥2 replicates)"),
]
ax1_en.legend(handles=legend_handles_en, loc="upper center",
              bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=9, framealpha=0.9)

sm_en = plt.cm.ScalarMappable(cmap=DEPTH_CMAP, norm=norm_d)
sm_en.set_array([])
cb_en = fig1_en.colorbar(sm_en, ax=ax1_en, fraction=0.012, pad=0.01)
cb_en.set_label("Ablation Depth (µm)", fontsize=8)

fig1_en.tight_layout()
fig1_en.savefig("process_1/figures/fig1_data_status_en.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig1_data_status_en.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 2: Ölçülen  vs  ML ile Tamamlanmış Ablasyon Derinliği
# ──────────────────────────────────────────────────────────────────────────────
fig2, axes2 = plt.subplots(2, 1, figsize=(22, 7),
                            gridspec_kw={"hspace": 0.55})
fig2.suptitle(
    f"Ablasyon Derinliği Matrisi  |  Power = {POWER_W} W  |  (µm)",
    fontsize=13, fontweight="bold", y=0.98)

panels = [
    ("Ölçülen Değerler  (?=Eksik)",              depth_mat,    False),
    ("ML Tahmini ile Tamamlanmış  (★=Tahmin)",   depth_filled, True),
]

for ax, (title, mat, show_pred_mark) in zip(axes2, panels):
    ax.set_title(title, fontsize=10)

    for pi in range(n_pass):
        for si in range(n_speed):
            d = mat[pi, si]
            is_pred = (nsamp_mat[pi, si] == 0)

            if np.isnan(d):
                color = "#f5f5f5"
                label = "?"
                tc    = "#999999"
            else:
                c     = depth_color(d)
                color = c
                tc    = text_color(c)
                if show_pred_mark and is_pred:
                    label = f"★{d:.1f}\n±{std_mat[pi,si]:.1f}"
                else:
                    label = f"{d:.1f}"

            rect = plt.Rectangle([si - 0.5, pi - 0.5], 1, 1,
                                  color=color, ec="white", lw=0.5)
            ax.add_patch(rect)
            ax.text(si, pi, label, ha="center", va="center",
                    fontsize=5.2, color=tc, fontweight="bold")

    ax.set_xlim(-0.5, n_speed - 0.5)
    ax.set_ylim(-0.5, n_pass - 0.5)
    ax.set_xticks(range(n_speed))
    ax.set_xticklabels(speed_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n_pass))
    ax.set_yticklabels(pass_labels, fontsize=9)
    ax.set_xlabel("Tarama Hızı (mm/s)", fontsize=9)

sm2 = plt.cm.ScalarMappable(cmap=DEPTH_CMAP, norm=norm_d)
sm2.set_array([])
cb2 = fig2.colorbar(sm2, ax=axes2.ravel().tolist(),
                     fraction=0.012, pad=0.01)
cb2.set_label("Ablasyon Derinliği (µm)", fontsize=9)

fig2.savefig("process_1/figures/fig2_ablation_depth.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig2_ablation_depth.png")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSEL 2 (EN) — İngilizce versiyon, aynı veri/renk kodlaması
# ──────────────────────────────────────────────────────────────────────────────
fig2_en, axes2_en = plt.subplots(2, 1, figsize=(22, 7),
                                  gridspec_kw={"hspace": 0.55})
fig2_en.suptitle(
    f"Ablation Depth Matrix  |  Power = {POWER_W} W  |  (µm)",
    fontsize=13, fontweight="bold", y=0.98)

panels_en = [
    ("Measured Values  (?=Missing)",              depth_mat,    False),
    ("Completed with ML Prediction  (★=Prediction)",   depth_filled, True),
]

for ax, (title, mat, show_pred_mark) in zip(axes2_en, panels_en):
    ax.set_title(title, fontsize=10)

    for pi in range(n_pass):
        for si in range(n_speed):
            d = mat[pi, si]
            is_pred = (nsamp_mat[pi, si] == 0)

            if np.isnan(d):
                color = "#f5f5f5"
                label = "?"
                tc    = "#999999"
            else:
                c     = depth_color(d)
                color = c
                tc    = text_color(c)
                if show_pred_mark and is_pred:
                    label = f"★{d:.1f}\n±{std_mat[pi,si]:.1f}"
                else:
                    label = f"{d:.1f}"

            rect = plt.Rectangle([si - 0.5, pi - 0.5], 1, 1,
                                  color=color, ec="white", lw=0.5)
            ax.add_patch(rect)
            ax.text(si, pi, label, ha="center", va="center",
                    fontsize=5.2, color=tc, fontweight="bold")

    ax.set_xlim(-0.5, n_speed - 0.5)
    ax.set_ylim(-0.5, n_pass - 0.5)
    ax.set_xticks(range(n_speed))
    ax.set_xticklabels(speed_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n_pass))
    ax.set_yticklabels(pass_labels, fontsize=9)
    ax.set_xlabel("Scan Speed (mm/s)", fontsize=9)

sm2_en = plt.cm.ScalarMappable(cmap=DEPTH_CMAP, norm=norm_d)
sm2_en.set_array([])
cb2_en = fig2_en.colorbar(sm2_en, ax=axes2_en.ravel().tolist(),
                           fraction=0.012, pad=0.01)
cb2_en.set_label("Ablation Depth (µm)", fontsize=9)

fig2_en.savefig("process_1/figures/fig2_ablation_depth_en.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: fig2_ablation_depth_en.png")

# ──────────────────────────────────────────────────────────────────────────────
# TAHMİN TABLOSU — CSV kaydet
# ──────────────────────────────────────────────────────────────────────────────
rows = []
for pi, p in enumerate(PASSES):
    for si, s in enumerate(SCAN_SPEEDS):
        rows.append({
            "power_W":            POWER_W,
            "scan_speed_mms":     s,
            "pass_count":         p,
            "depth_um_measured":  depth_mat[pi, si] if nsamp_mat[pi, si] > 0 else np.nan,
            "depth_um_predicted": depth_filled[pi, si],
            "depth_um_std":       std_mat[pi, si],
            "n_samples":          nsamp_mat[pi, si],
            "is_predicted":       nsamp_mat[pi, si] == 0,
        })

pd.DataFrame(rows).to_csv("results/ablation_predictions.csv", index=False, float_format="%.4f")
print("Kaydedildi: ablation_predictions.csv")

plt.show()
