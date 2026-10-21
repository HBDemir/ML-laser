#!/usr/bin/env python3
"""
İngilizce versiyon — fig24_steel_transfer_learning_curve.png, iki ayrı görsel
================================================================================
    python scripts/fig24_learning_curve_en.py

Yeniden eğitim yapmaz: scripts/ablation_steel_transfer_sample_size.py'nin
ürettiği results/steel_transfer_learning_curve.csv'yi (deterministik,
random_state sabit) okuyup aynı veriyle İngilizce, iki ayrı panel çizer.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FULL_DATA_CEILING_R2 = 0.802  # process_3/processdiary_3.md Bölüm 17 referans tavan

curve = pd.read_csv("results/steel_transfer_learning_curve.csv")

thresholds = [0.7, 0.8, 0.9]
first_n = {}
for th in thresholds:
    hit = curve[curve["pct_of_ceiling"] >= th]
    first_n[th] = int(hit["n"].min()) if len(hit) else None

fig_a, ax_a = plt.subplots(figsize=(6.5, 5.2))
ax_a.plot(curve["n"], curve["r2_transfer"], "o-", color="#1f8f7f", lw=2, label="Transfer R² (random avg.)")
ax_a.fill_between(curve["n"], curve["r2_transfer"] - curve["r2_transfer_std"],
                   curve["r2_transfer"] + curve["r2_transfer_std"], color="#1f8f7f", alpha=0.12)
ax_a.axhline(FULL_DATA_CEILING_R2, color="black", ls="--", lw=1, label=f"Full-data ceiling (R²={FULL_DATA_CEILING_R2})")
for th, c in zip(thresholds, ["#e07326", "#6a3fb5", "#1f8f7f"]):
    ax_a.axhline(FULL_DATA_CEILING_R2 * th, color=c, ls=":", lw=0.8, alpha=0.7)
    if first_n[th]:
        ax_a.annotate(f"{int(th*100)}% @ n={first_n[th]}", (first_n[th], FULL_DATA_CEILING_R2 * th),
                       textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=c)
ax_a.invert_xaxis()
ax_a.set_xlabel("Training sample count n"); ax_a.set_ylabel("Transfer R² (test)")
ax_a.set_title("Transfer's learning curve")
ax_a.legend(fontsize=8); ax_a.grid(alpha=0.3)
fig_a.tight_layout()
fig_a.savefig("process_3/figures/fig24a_learning_curve_en.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig24a_learning_curve_en.png")

fig_b, ax_b = plt.subplots(figsize=(6.5, 5.2))
ax_b.bar(curve["n"].astype(str), curve["marginal_gain_per_point"], color="#3b7dd8")
ax_b.axhline(0, color="black", lw=0.8)
ax_b.set_xlabel("Training sample count n"); ax_b.set_ylabel("Marginal R² gain per extra sample")
ax_b.set_title("Marginal return")
ax_b.grid(alpha=0.3, axis="y")
fig_b.tight_layout()
fig_b.savefig("process_3/figures/fig24b_marginal_gain_en.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig24b_marginal_gain_en.png")
