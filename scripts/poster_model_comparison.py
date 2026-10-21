#!/usr/bin/env python3
"""
Poster figürü — Genişletilmiş Model Karşılaştırması (13 model)
================================================================
    python scripts/poster_model_comparison.py

fig14_extended_model_comparison.png'nin verisini (results/ml_comparison_results_extended.csv)
DEĞİŞTİRMEDEN, posterde büyük boyutta net okunacak şekilde yeniden çizer.
Model sırası ve R² değerleri aynıdır (hata çubukları ve yeni/mevcut model renk
ayrımı posterde sadeleştirme için kaldırıldı — ham veriler hâlâ CSV'de mevcut).
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ──────────────────────────────────────────────────────────────────────────────
# VERİ — mevcut sonuç dosyasından, yeniden hesaplamadan
# ──────────────────────────────────────────────────────────────────────────────
results_df = pd.read_csv("results/ml_comparison_results_extended.csv")
results_df = results_df.sort_values("Stratified CV R²", ascending=False)

order = results_df["Model"].tolist()
cv_r2s = results_df["Stratified CV R²"].tolist()

# Poster İngilizce — sadece görüntülenen etiket metni çevrilir, veriler/sıra aynı
EN_LABELS = {"MLP (küçük sinir ağı)": "MLP (small neural net)"}
display_order = [EN_LABELS.get(m, m) for m in order]

# ──────────────────────────────────────────────────────────────────────────────
# STİL — validated kategorik palet (dataviz skill), poster için büyük tipografi
# ──────────────────────────────────────────────────────────────────────────────
# Tek hue, sıralı (sequential) mavi rampa — en iyi model en koyu, en zayıf en açık.
# Kategori ayrımı yerine performansı (R²'nin kendisini) kodluyor.
BLUE_RAMP = [
    "#0d366b", "#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5",
    "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb",
]
BLUE_EDGE = "#0d366b"
INK = "#0b0b0b"
SECONDARY_INK = "#43423f"
GRID = "#d8d7d0"
BASELINE = "#9b9a94"
ZEBRA = "#f2f1ec"
BEST_TAG_BG = "#eaf1fb"

plt.rcParams["font.family"] = "Arial"
plt.rcParams["text.color"] = INK
plt.rcParams["axes.edgecolor"] = BASELINE

n = len(order)
colors = [BLUE_RAMP[i] for i in range(n)]

fig, ax = plt.subplots(figsize=(15, 10.5), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

y_pos = list(range(len(order)))

# Zebra şeridi — okunabilirliği ve poster üzerindeki "dolgunluğu" artırır
for i in y_pos:
    if i % 2 == 0:
        ax.axhspan(i - 0.5, i + 0.5, color=ZEBRA, zorder=0)

bars = ax.barh(
    y_pos, cv_r2s, color=colors, edgecolor=BLUE_EDGE, linewidth=1.1,
    height=0.68, zorder=3,
)

# Sıralama: en iyi model en üstte görünsün
ax.invert_yaxis()
ax.set_yticks(y_pos)
ax.set_yticklabels(display_order, fontsize=19, color=INK, fontweight="bold")

ax.set_xlim(0, 0.85)
ax.set_xlabel("Stratified CV R²", fontsize=19, color=INK, labelpad=16, fontweight="bold")
ax.tick_params(axis="x", labelsize=15.5, colors=SECONDARY_INK)
plt.setp(ax.get_xticklabels(), fontweight="bold")
ax.tick_params(axis="y", length=0)

ax.set_title(
    "Model Comparison",
    fontsize=32, fontweight="bold", color=INK, pad=46, loc="left",
)
ax.text(
    0, 1.045, "Silicon wafer etch depth prediction  •  13 models, 5-fold stratified CV",
    transform=ax.transAxes, fontsize=17, color=SECONDARY_INK, ha="left", fontweight="bold",
)

# En iyi modele rozet
best_bar = bars[0]
ax.text(
    0.012, best_bar.get_y() + best_bar.get_height() / 2, "BEST",
    va="center", ha="left", fontsize=12.5, color=BLUE_EDGE, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.32", fc=BEST_TAG_BG, ec=BLUE_EDGE, lw=1.1), zorder=5,
)

# Değer etiketleri
for bar, val in zip(bars, cv_r2s):
    ax.text(
        val + 0.014, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
        va="center", ha="left", fontsize=16.5, color=INK, fontweight="bold",
    )

# Izgara — sadece x ekseni, ince ve geri planda
ax.grid(axis="x", color=GRID, lw=0.9, zorder=1)
ax.set_axisbelow(True)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color(BASELINE)
ax.spines["bottom"].set_linewidth(1.3)

fig.tight_layout(rect=[0, 0, 1, 0.95])
out_path = "process_3/figures/fig14_poster_model_comparison_en.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Kaydedildi: {out_path}")
