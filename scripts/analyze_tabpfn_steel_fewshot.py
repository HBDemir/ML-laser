#!/usr/bin/env python3
"""
Aşama A2.3 — Analiz: TabPFN-joint vs LightGBM-transfer (eşleştirilmiş anlamlılık testi)
================================================================================
    python3 scripts/analyze_tabpfn_steel_fewshot.py

Girdi:
  - results/tabpfn_predictions.csv      (transfer_tabpfn_steel.py --phase fewshot
    çıktısı: n, rep, point_index, measured_um, pred_steelonly_um, pred_joint_um)
  - results/lightgbm_fewshot_raw.csv    (replay_lightgbm_fewshot.py çıktısı:
    n, rep, r2_steel, r2_transfer, rmse_steel, rmse_transfer — HAM, rep-bazlı)
  - results/lightgbm_fewshot_raw_predictions.csv (replay_lightgbm_fewshot.py
    çıktısı: n, rep, point_index, measured_um, pred_steel_um, pred_transfer_um
    — nokta-bazlı ham tahmin, tolerans-düzeltilmiş metrik için gerekli)

Her (n, rep) için TabPFN'in steel-only/joint R²/RMSE'si, aynı dondurulmuş
split kaynağından (results/transfer_splits_steel_fewshot.csv) geldiği için
LightGBM'in aynı (n, rep)'iyle DOĞAL OLARAK eşleşir (aynı train/test
noktaları) — ayrı bir join anahtarına ihtiyaç yok, (n, rep) zaten birebir
aynı split'i temsil ediyor.

İKİ anlamlılık testi hesaplanıyor (reviewer düzeltmesi — ilk sürüm sadece
R²-Wilcoxon kullanıyordu, kaynak metodolojiyle tutarsızdı):

  1) **BİRİNCİL** — RMSE üzerinde eşleştirilmiş t-testi (`scipy.stats.
     ttest_rel`). Kaynak script `ablation_steel_transfer_sample_size.py`
     (satır ~179, `sstats.ttest_rel(rmse_s, rmse_t)`) steel-only/transfer
     anlamlılığını TAM OLARAK bu şekilde (RMSE + paired t-test) hesaplıyordu;
     burada aynı test TabPFN-joint ile LightGBM-transfer'i kıyaslamak için
     kullanılıyor — metodolojik tutarlılık için BİRİNCİL/resmi sonuç budur.
  2) **İKİNCİL (ek bilgi)** — R² üzerinde Wilcoxon signed-rank testi. İlk
     analiz turunda kullanılan test; dağılım-bağımsız/rank-tabanlı olduğu
     için RMSE-t-testine ek bir çapraz kontrol olarak tutuluyor, ama resmi
     K2 kararı BUNA DAYANMIYOR.

Her iki test için "TabPFN daha iyi mi" yön bayrağı, ORTALAMA farka göre
DEĞİL, eşleştirilmiş farkların MEDYANINA göre belirleniyor (reviewer notu —
Wilcoxon/t-testi sıra ve dağılım istatistikleri ortalamadan etkilenen
outlier'lara karşı hassas olabilir; medyan, testin kendi rank-tabanlı
mantığıyla daha tutarlı).

ÜÇÜNCÜ bir katman: TOLERANS-DÜZELTİLMİŞ (±0.8µm, `transfer_common.
MEASUREMENT_TOLERANCE_UM`) RMSE üzerinde de eşleştirilmiş t-testi (A1/A2.1'de
zaten kullanılan tolerans-düzeltilmiş metrikle TUTARLI olması için — ilk A2.3
turu bunu atlamıştı, ham R²/RMSE'ye dayanıyordu; kullanıcı bu eksikliği fark
etti). `transfer_common.metrics()` (tolerance=0.8) ile her (n,rep) için
TabPFN-joint ve LightGBM-transfer'in `adj_rmse`/`adj_r2`'si hesaplanıp aynı
şekilde eşleştirilmiş t-testine giriyor. Bu HAM-RMSE testinin YERİNE değil,
EK bir karşılaştırma katmanı olarak ekleniyor (birincil/resmi sonuç hâlâ
ham-RMSE-ttest'tir — ama K2'nin tolerans-düzeltilmiş halinde değişip
değişmediği de ayrıca raporlanıyor).

Çıktı: results/tabpfn_steel_fewshot.csv (n-bazlı özet — ham-RMSE-ttest
[birincil], R²-Wilcoxon [ikincil], tolerans-düzeltilmiş-RMSE-ttest [üçüncül]
ayrı kolonlarda).
Hiçbir mevcut dosyayı değiştirmez.
"""

import sys

import numpy as np
import pandas as pd
from scipy import stats as sstats

sys.path.insert(0, "scripts")
from transfer_common import N_LIST, metrics as tol_metrics  # noqa: E402 — tekrar tanımlamak yerine ortak modülden içe aktar

PRED_PATH = "results/tabpfn_predictions.csv"
LGBM_RAW_PATH = "results/lightgbm_fewshot_raw.csv"
LGBM_PRED_PATH = "results/lightgbm_fewshot_raw_predictions.csv"
OUT_PATH = "results/tabpfn_steel_fewshot.csv"

K2_CHECK_NS = (8, 16)
TOLERANCE_UM = 0.8  # transfer_common.MEASUREMENT_TOLERANCE_UM ile aynı, A1/A2.1 ile tutarlı


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    ss_res = np.sum((y_pred - y_true) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def main():
    pred = pd.read_csv(PRED_PATH)
    lgbm = pd.read_csv(LGBM_RAW_PATH)
    lgbm_pred = pd.read_csv(LGBM_PRED_PATH)

    assert set(pred["n"].unique()) == set(N_LIST), "tabpfn_predictions.csv n listesi N_LIST ile uyuşmuyor"
    assert set(lgbm["n"].unique()) == set(N_LIST), "lightgbm_fewshot_raw.csv n listesi N_LIST ile uyuşmuyor"
    assert set(lgbm_pred["n"].unique()) == set(N_LIST), \
        "lightgbm_fewshot_raw_predictions.csv n listesi N_LIST ile uyuşmuyor"

    # Her (n, rep) için TabPFN per-rep r2/rmse (steel-only ve joint) + tolerans-düzeltilmiş (joint)
    tabpfn_rows = []
    for (n, rep), grp in pred.groupby(["n", "rep"]):
        jt_tol = tol_metrics(grp["measured_um"], grp["pred_joint_um"], tolerance=TOLERANCE_UM)
        tabpfn_rows.append(dict(
            n=n, rep=rep,
            tabpfn_steelonly_r2=r2(grp["measured_um"], grp["pred_steelonly_um"]),
            tabpfn_joint_r2=r2(grp["measured_um"], grp["pred_joint_um"]),
            tabpfn_steelonly_rmse=rmse(grp["measured_um"], grp["pred_steelonly_um"]),
            tabpfn_joint_rmse=rmse(grp["measured_um"], grp["pred_joint_um"]),
            tabpfn_joint_adj_rmse=jt_tol["adj_rmse"], tabpfn_joint_adj_r2=jt_tol["adj_r2"],
        ))
    tabpfn_df = pd.DataFrame(tabpfn_rows)

    # Her (n, rep) için LightGBM-transfer'in tolerans-düzeltilmiş metriği
    lgbm_tol_rows = []
    for (n, rep), grp in lgbm_pred.groupby(["n", "rep"]):
        trans_tol = tol_metrics(grp["measured_um"], grp["pred_transfer_um"], tolerance=TOLERANCE_UM)
        lgbm_tol_rows.append(dict(
            n=n, rep=rep, lgbm_transfer_adj_rmse=trans_tol["adj_rmse"], lgbm_transfer_adj_r2=trans_tol["adj_r2"],
        ))
    lgbm_tol_df = pd.DataFrame(lgbm_tol_rows)

    merged = tabpfn_df.merge(lgbm, on=["n", "rep"], how="inner", validate="one_to_one")
    merged = merged.merge(lgbm_tol_df, on=["n", "rep"], how="inner", validate="one_to_one")
    assert len(merged) == len(tabpfn_df) == len(lgbm) == len(lgbm_tol_df), \
        f"Eşleştirme eksik: tabpfn={len(tabpfn_df)} lgbm={len(lgbm)} lgbm_tol={len(lgbm_tol_df)} merged={len(merged)}"

    summary_rows = []
    for n in N_LIST:
        sub = merged[merged["n"] == n]
        tabpfn_jt_r2 = sub["tabpfn_joint_r2"].values
        tabpfn_so_r2 = sub["tabpfn_steelonly_r2"].values
        lgbm_trans_r2 = sub["r2_transfer"].values
        lgbm_steel_r2 = sub["r2_steel"].values
        tabpfn_jt_rmse = sub["tabpfn_joint_rmse"].values
        lgbm_trans_rmse = sub["rmse_transfer"].values

        # ── BİRİNCİL: RMSE + eşleştirilmiş t-testi (kaynak metodolojiyle tutarlı) ──
        rmse_diff = tabpfn_jt_rmse - lgbm_trans_rmse  # negatif = TabPFN daha iyi (düşük RMSE)
        if np.allclose(rmse_diff, 0.0):
            rmse_ttest_p = 1.0
        else:
            _, rmse_ttest_p = sstats.ttest_rel(tabpfn_jt_rmse, lgbm_trans_rmse)
        rmse_median_diff = float(np.median(rmse_diff))
        rmse_win_rate = float(np.mean(tabpfn_jt_rmse < lgbm_trans_rmse))  # düşük RMSE = kazanma
        primary_significant = bool(rmse_ttest_p < 0.05 and rmse_median_diff < 0)

        # ── İKİNCİL (ek bilgi): R² + Wilcoxon signed-rank ──
        r2_diff = tabpfn_jt_r2 - lgbm_trans_r2
        if np.allclose(r2_diff, 0.0):
            r2_wilcoxon_p = 1.0
        else:
            try:
                _, r2_wilcoxon_p = sstats.wilcoxon(tabpfn_jt_r2, lgbm_trans_r2)
            except ValueError:
                r2_wilcoxon_p = float("nan")
        r2_median_diff = float(np.median(r2_diff))
        r2_win_rate = float(np.mean(tabpfn_jt_r2 > lgbm_trans_r2))
        secondary_significant = bool(r2_wilcoxon_p < 0.05 and r2_median_diff > 0)

        # ── ÜÇÜNCÜL (ek karşılaştırma katmanı): tolerans-düzeltilmiş RMSE + eşleştirilmiş t-testi ──
        tabpfn_jt_adj_rmse = sub["tabpfn_joint_adj_rmse"].values
        lgbm_trans_adj_rmse = sub["lgbm_transfer_adj_rmse"].values
        adj_rmse_diff = tabpfn_jt_adj_rmse - lgbm_trans_adj_rmse  # negatif = TabPFN daha iyi
        if np.allclose(adj_rmse_diff, 0.0):
            adj_rmse_ttest_p = 1.0
        else:
            _, adj_rmse_ttest_p = sstats.ttest_rel(tabpfn_jt_adj_rmse, lgbm_trans_adj_rmse)
        adj_rmse_median_diff = float(np.median(adj_rmse_diff))
        adj_rmse_win_rate = float(np.mean(tabpfn_jt_adj_rmse < lgbm_trans_adj_rmse))
        tolerance_significant = bool(adj_rmse_ttest_p < 0.05 and adj_rmse_median_diff < 0)

        summary_rows.append(dict(
            n=n,
            tabpfn_steelonly_r2_mean=tabpfn_so_r2.mean(), tabpfn_steelonly_r2_std=tabpfn_so_r2.std(),
            tabpfn_joint_r2_mean=tabpfn_jt_r2.mean(), tabpfn_joint_r2_std=tabpfn_jt_r2.std(),
            lightgbm_steel_r2_mean=lgbm_steel_r2.mean(), lightgbm_transfer_r2_mean=lgbm_trans_r2.mean(),
            tabpfn_joint_rmse_mean=tabpfn_jt_rmse.mean(), lightgbm_transfer_rmse_mean=lgbm_trans_rmse.mean(),
            # BİRİNCİL/resmi sonuç (HAM RMSE + paired t-test — kaynak metodolojiyle tutarlı)
            rmse_ttest_p=rmse_ttest_p, rmse_median_diff=rmse_median_diff, rmse_win_rate=rmse_win_rate,
            tabpfn_joint_significantly_better_PRIMARY=primary_significant,
            # İKİNCİL/ek bilgi (R² + Wilcoxon — K2 kararına dayanak DEĞİL)
            r2_wilcoxon_p=r2_wilcoxon_p, r2_median_diff=r2_median_diff, r2_win_rate=r2_win_rate,
            tabpfn_joint_significantly_better_secondary_r2=secondary_significant,
            # ÜÇÜNCÜL/ek katman (tolerans-düzeltilmiş ±0.8µm RMSE + paired t-test — A1/A2.1 ile
            # tutarlı metrik tanımı, K2'nin tolerans-düzeltilmiş halinde değişip değişmediğini test eder)
            tabpfn_joint_adj_rmse_mean=tabpfn_jt_adj_rmse.mean(), lightgbm_transfer_adj_rmse_mean=lgbm_trans_adj_rmse.mean(),
            adj_rmse_ttest_p=adj_rmse_ttest_p, adj_rmse_median_diff=adj_rmse_median_diff,
            adj_rmse_win_rate=adj_rmse_win_rate,
            tabpfn_joint_significantly_better_TOLERANCE=tolerance_significant,
        ))

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_PATH, index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print(f"\nKaydedildi: {OUT_PATH}")

    print("\n=== K2 kontrolü (n=8 / n=16'da LightGBM-transfer'i p<0.05 ile anlamlı geçme) ===")
    print("(BİRİNCİL test: ham RMSE + eşleştirilmiş t-testi — kaynak metodolojiyle tutarlı; "
          "R²-Wilcoxon ikincil/çapraz-kontrol; tolerans-düzeltilmiş (±0.8µm) RMSE-ttest üçüncül/ek katman)")
    for n in K2_CHECK_NS:
        row = summary[summary["n"] == n].iloc[0]
        print(f"n={n}: TabPFN-joint RMSE={row['tabpfn_joint_rmse_mean']:.3f}  "
              f"LightGBM-transfer RMSE={row['lightgbm_transfer_rmse_mean']:.3f}  "
              f"BİRİNCİL (ham RMSE-ttest) p={row['rmse_ttest_p']:.4f}  "
              f"anlamlı_üstün={row['tabpfn_joint_significantly_better_PRIMARY']}  |  "
              f"ikincil (R²-Wilcoxon) p={row['r2_wilcoxon_p']:.4f}  "
              f"anlamlı_üstün={row['tabpfn_joint_significantly_better_secondary_r2']}  |  "
              f"ÜÇÜNCÜL (tolerans-düzeltilmiş RMSE-ttest) p={row['adj_rmse_ttest_p']:.4f}  "
              f"TabPFN-joint adj_RMSE={row['tabpfn_joint_adj_rmse_mean']:.3f}  "
              f"LightGBM-transfer adj_RMSE={row['lightgbm_transfer_adj_rmse_mean']:.3f}  "
              f"anlamlı_üstün={row['tabpfn_joint_significantly_better_TOLERANCE']}")


if __name__ == "__main__":
    main()
