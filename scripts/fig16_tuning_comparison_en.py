#!/usr/bin/env python3
"""
İngilizce versiyon — fig16_lightgbm_tuning_comparison.png
=============================================================
    python scripts/fig16_tuning_comparison_en.py

Kaynak değerler process_3/processdiary_3.md (Bölüm 18 tablosu) ve mevcut
fig16_lightgbm_tuning_comparison.png'nin kendisinden alındı: CV R²=0.7254
(baseline) / 0.7410 (tuned), CV std=±0.038 / ±0.028. Bu script tekrar
eğitim yapmaz; yalnızca aynı sayılarla İngilizce etiketli görseli çizer.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

labels = ["Baseline\n(process_3)", "Tuned\n(RandomizedSearchCV)"]
cv_r2 = [0.7254, 0.7410]
cv_std = [0.038, 0.028]
colors = ["#3b7dd8", "#2e8b3d"]

fig, ax = plt.subplots(figsize=(6.4, 5.4))
bars = ax.bar(labels, cv_r2, yerr=cv_std, color=colors, width=0.6,
              capsize=6, error_kw=dict(lw=1.3, capthick=1.3))

for bar, val, std in zip(bars, cv_r2, cv_std):
    ax.text(bar.get_x() + bar.get_width()/2, val + std + 0.012,
            f"{val:.4f}", ha="center", va="bottom", fontsize=13, fontweight="bold")

ax.set_ylim(0.50, 0.85)
ax.set_ylabel("Stratified CV R²", fontsize=11)
ax.set_title("LightGBM — Effect of Extensive Hyperparameter Search\n(597 points, 5-fold CV)",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()
out_path = "process_3/figures/fig16_lightgbm_tuning_comparison_en.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Kaydedildi: {out_path}")
