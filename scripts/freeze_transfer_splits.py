#!/usr/bin/env python3
"""
Transfer Learning Split Dondurma — process_4, Aşama 0.4
===========================================================
    python3 scripts/freeze_transfer_splits.py

Aşama A (TabPFN) ve Aşama B (multi-task NN), LightGBM kıyaslamasıyla ADİL
şekilde karşılaştırılabilsin diye, bu script mevcut LightGBM analizlerinde
(scripts/ablation_final_model.py, scripts/ablation_steel_transfer.py,
scripts/ablation_steel_transfer_sample_size.py) kullanılan split mantığını
BİREBİR AYNI rastgelelik tohumlarıyla yeniden üretip CSV olarak dondurur.
Hiçbir model eğitmez, hiçbir mevcut dosyayı değiştirmez — yalnızca
results/transfer_splits_*.csv (3 yeni dosya) üretir.

Üretilen dosyalar:
  - results/transfer_splits_silicon.csv
      Silicon'daki her (power, scan_speed, pass_count) satırına,
      ablation_final_model.py'deki StratifiedKFold(n_splits=5, shuffle=True,
      random_state=42) (power'a göre stratified) mantığıyla aynı fold no.
  - results/transfer_splits_steel_full.csv
      Steel'in tüm noktalarına, ablation_steel_transfer.py'deki 5-fold CV
      mantığıyla (StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
      pass_count'a göre stratified — 4-katmanlı DEĞİL) aynı fold no.
  - results/transfer_splits_steel_fewshot.csv
      ablation_steel_transfer_sample_size.py'deki N_LIST / N_RANDOM_REPEATS=50
      ile birebir aynı train_test_split(..., stratify=pass_labels_st [4-katmanlı],
      random_state=rep) mantığını kullanarak her (n, rep) için train/test
      indeksleri (uzun format).
"""

import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, "scripts")
from transfer_common import (  # noqa: E402
    load_raw_all, build_df, pass_labels_steel_fewshot, pass_labels_steel_plain,
    N_LIST, N_RANDOM_REPEATS,
)

raw_all = load_raw_all()
df_si = build_df(raw_all, "Silicon Wafer")
df_st = build_df(raw_all, "Stainless Steel")
print(f"Silicon: {len(df_si)} nokta  |  Steel: {len(df_st)} nokta")

# ──────────────────────────────────────────────────────────────────────────────
# 1) SILICON — ablation_final_model.py ile birebir aynı: StratifiedKFold(5,
#    shuffle=True, random_state=42), power'a göre stratified.
# ──────────────────────────────────────────────────────────────────────────────
power_labels_si = df_si["power"].astype(str).values
X_dummy_si = np.zeros(len(df_si))  # split sadece etikete bakıyor, X içeriği önemsiz

fold_si = np.full(len(df_si), -1, dtype=int)
cv_si = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold_no, (_, val_idx) in enumerate(cv_si.split(X_dummy_si, power_labels_si)):
    fold_si[val_idx] = fold_no
assert (fold_si >= 0).all(), "Silicon: her noktaya fold atanmalı"

out_si = df_si.copy()
out_si.insert(0, "point_index", np.arange(len(df_si)))
out_si["fold"] = fold_si
out_si.to_csv("results/transfer_splits_silicon.csv", index=False)
print(f"Kaydedildi: results/transfer_splits_silicon.csv ({len(out_si)} satır)")

# ──────────────────────────────────────────────────────────────────────────────
# 2) STEEL FULL — ablation_steel_transfer.py ile birebir aynı: StratifiedKFold(5,
#    shuffle=True, random_state=42), salt pass_count'a göre stratified (4-katmanlı
#    ayrım YOK — bu script'in kendi pass_labels_st tanımı farklı).
# ──────────────────────────────────────────────────────────────────────────────
pass_labels_plain = pass_labels_steel_plain(df_st)
X_dummy_st = np.zeros(len(df_st))

fold_st_full = np.full(len(df_st), -1, dtype=int)
cv_st = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold_no, (_, val_idx) in enumerate(cv_st.split(X_dummy_st, pass_labels_plain)):
    fold_st_full[val_idx] = fold_no
assert (fold_st_full >= 0).all(), "Steel full: her noktaya fold atanmalı"

out_st_full = df_st.copy()
out_st_full.insert(0, "point_index", np.arange(len(df_st)))
out_st_full["fold"] = fold_st_full
out_st_full.to_csv("results/transfer_splits_steel_full.csv", index=False)
print(f"Kaydedildi: results/transfer_splits_steel_full.csv ({len(out_st_full)} satır)")

# ──────────────────────────────────────────────────────────────────────────────
# 3) STEEL FEWSHOT — ablation_steel_transfer_sample_size.py ile birebir aynı:
#    N_LIST x N_RANDOM_REPEATS=50 için train_test_split(..., train_size=n,
#    stratify=pass_labels_st [4-katmanlı: "1"/"5"/"10"/"10_hi"], random_state=rep).
# ──────────────────────────────────────────────────────────────────────────────
pass_labels_fewshot = pass_labels_steel_fewshot(df_st)
n_st = len(df_st)

rows = []
for n in N_LIST:
    for rep in range(N_RANDOM_REPEATS):
        tr_idx, te_idx = train_test_split(
            np.arange(n_st), train_size=n, stratify=pass_labels_fewshot, random_state=rep)
        for idx in tr_idx:
            rows.append((n, rep, int(idx), "train"))
        for idx in te_idx:
            rows.append((n, rep, int(idx), "test"))

out_fewshot = pd.DataFrame(rows, columns=["n", "rep", "point_index", "split"])
# Okunabilirlik/kolay-join için nokta kimlik bilgilerini de ekle (ek sütunlar,
# spesifikasyondaki n/rep/point_index/split'e dokunulmadan).
meta_cols = df_st[["power", "scan_speed", "pass_count", "depth_um"]].reset_index(drop=True)
out_fewshot = out_fewshot.merge(
    meta_cols.reset_index().rename(columns={"index": "point_index"}),
    on="point_index", how="left")
out_fewshot = out_fewshot[["n", "rep", "point_index", "power", "scan_speed", "pass_count", "depth_um", "split"]]
out_fewshot.to_csv("results/transfer_splits_steel_fewshot.csv", index=False)
print(f"Kaydedildi: results/transfer_splits_steel_fewshot.csv ({len(out_fewshot)} satır)")

print("\nTamamlandı.")
