#!/usr/bin/env python3
"""
LightGBM Az-Örnek Taraması — HAM (rep-bazlı) Değerlerin Yeniden Üretilmesi
================================================================================
    python3 scripts/replay_lightgbm_fewshot.py

Aşama A2.3'te TabPFN-joint'in her (n, rep) için LightGBM-transfer'le
EŞLEŞTİRİLMİŞ (paired) bir anlamlılık testiyle (Wilcoxon) kıyaslanabilmesi
için, HER (n, rep)'in HAM r2_steel/r2_transfer/rmse_steel/rmse_transfer
değerine ihtiyaç var. `results/steel_transfer_sample_size_random.csv` bunları
içermiyor — sadece n başına ORTALAMA/STD (50 tekrar üzerinden) içeriyor; ham
rep-bazlı diziler orijinal `ablation_steel_transfer_sample_size.py`'de
bellekte hesaplanıp hiç diske yazılmadan ortalanıyor.

Bu script, `ablation_steel_transfer_sample_size.py`'deki "RASTGELE" bölümünün
(satır ~167-188) mantığını -- AYNI hiperparametreler (`transfer_common.
SILICON_PARAMS`/`SILICON_NUM_ROUNDS`/`FIXED_PARAMS`/`FIXED_ROUNDS`) ve AYNI
train/test index'leri (kendi `train_test_split` çağrısıyla DEĞİL, dondurulmuş
`results/transfer_splits_steel_fewshot.csv`'den okunan point_index'lerle) --
birebir tekrar oynatıp HER (n, rep) için ham değerleri
`results/lightgbm_fewshot_raw.csv`'ye yazar.

Doğrulama: script sonunda, bu ham değerlerin n-bazlı ortalaması
`results/steel_transfer_sample_size_random.csv`'deki (yuvarlanmamış) referans
değerlerle <1e-6 farkla örtüşüyor mu diye kontrol eder ve sonucu konsola basar
(örtüşmezse mantığın orijinal script'ten saptığı anlamına gelir).

Yalnızca LightGBM kullanır, TabPFN'e/`.venv-tabpfn`'e gerek YOK — ana python3
ortamında çalıştırılmalı. Hiçbir mevcut dosyayı değiştirmez.

GÜNCELLEME (tolerans-düzeltilmiş K2 analizi için): nokta-bazlı ham tahminler
de artık `results/lightgbm_fewshot_raw_predictions.csv`'ye yazılıyor (n, rep,
point_index, measured_um, pred_steel_um, pred_transfer_um) — böylece
`scripts/analyze_tabpfn_steel_fewshot.py`, `transfer_common.metrics()` ile
tolerans-düzeltilmiş (±0.8µm) RMSE/R² hesaplayabiliyor. Mevcut agregat çıktı
(`results/lightgbm_fewshot_raw.csv`) ve içeriği DEĞİŞMEDİ, sadece ek bir
dosya/aşama eklendi.
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from transfer_common import (  # noqa: E402
    FIXED_PARAMS, FIXED_ROUNDS, N_LIST, N_RANDOM_REPEATS, SILICON_NUM_ROUNDS, SILICON_PARAMS,
    build_df, load_raw_all, make_features,
)

FEWSHOT_SPLITS_PATH = "results/transfer_splits_steel_fewshot.csv"
REFERENCE_PATH = "results/steel_transfer_sample_size_random.csv"
OUT_PATH = "results/lightgbm_fewshot_raw.csv"
PRED_OUT_PATH = "results/lightgbm_fewshot_raw_predictions.csv"
TOL_EXACT = 1e-6  # steel_transfer_sample_size_random.csv yuvarlanmamış (bkz. verify_transfer_splits.py)


def main():
    raw_all = load_raw_all()
    df_si = build_df(raw_all, "Silicon Wafer")
    df_st = build_df(raw_all, "Stainless Steel")

    X_si = make_features(df_si["scan_speed"].values, df_si["pass_count"].values, df_si["power"].values)
    y_si = df_si["depth_um"].values
    X_st = make_features(df_st["scan_speed"].values, df_st["pass_count"].values, df_st["power"].values)
    y_st = df_st["depth_um"].values
    print(f"Silicon: {len(y_si)} nokta  |  Steel: {len(y_st)} nokta")

    base_booster = lgb.train(SILICON_PARAMS, lgb.Dataset(X_si, label=y_si), num_boost_round=SILICON_NUM_ROUNDS)

    def fit_predict(train_idx, test_idx, use_init):
        ds = lgb.Dataset(X_st[train_idx], label=y_st[train_idx], free_raw_data=False)
        kwargs = dict(init_model=base_booster) if use_init else {}
        m = lgb.train(FIXED_PARAMS, ds, num_boost_round=FIXED_ROUNDS, **kwargs)
        return m.predict(X_st[test_idx])

    splits = pd.read_csv(FEWSHOT_SPLITS_PATH)
    assert set(splits["n"].unique()) == set(N_LIST), "Dondurulmuş split'lerdeki n listesi N_LIST ile uyuşmuyor"

    rows = []
    pred_rows = []
    for n in N_LIST:
        for rep in range(N_RANDOM_REPEATS):
            sub = splits[(splits["n"] == n) & (splits["rep"] == rep)]
            train_idx = sub.loc[sub["split"] == "train", "point_index"].values
            test_idx = sub.loc[sub["split"] == "test", "point_index"].values
            y_te = y_st[test_idx]

            p_steel = fit_predict(train_idx, test_idx, use_init=False)
            p_trans = fit_predict(train_idx, test_idx, use_init=True)

            rows.append(dict(
                n=n, rep=rep,
                r2_steel=float(1 - np.sum((p_steel - y_te) ** 2) / np.sum((y_te - y_te.mean()) ** 2)),
                r2_transfer=float(1 - np.sum((p_trans - y_te) ** 2) / np.sum((y_te - y_te.mean()) ** 2)),
                rmse_steel=float(np.sqrt(np.mean((p_steel - y_te) ** 2))),
                rmse_transfer=float(np.sqrt(np.mean((p_trans - y_te) ** 2))),
            ))
            for i, pt_idx in enumerate(test_idx):
                pred_rows.append(dict(
                    n=n, rep=rep, point_index=int(pt_idx), measured_um=float(y_te[i]),
                    pred_steel_um=float(p_steel[i]), pred_transfer_um=float(p_trans[i]),
                ))
        print(f"n={n}: {N_RANDOM_REPEATS} tekrar tamamlandı")

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(OUT_PATH, index=False)
    print(f"\nKaydedildi: {OUT_PATH} ({len(df_raw)} satır = {len(N_LIST)} n x {N_RANDOM_REPEATS} rep)")

    df_pred = pd.DataFrame(pred_rows)
    df_pred.to_csv(PRED_OUT_PATH, index=False)
    print(f"Kaydedildi: {PRED_OUT_PATH} ({len(df_pred)} satır, nokta-bazlı ham tahmin)")

    # ──────────────────────────────────────────────────────────────────────
    # DOĞRULAMA — ham değerlerin n-bazlı ortalaması referansla örtüşüyor mu
    # ──────────────────────────────────────────────────────────────────────
    agg = df_raw.groupby("n", as_index=False).agg(
        r2_steel_replay=("r2_steel", "mean"), r2_transfer_replay=("r2_transfer", "mean"),
        rmse_steel_replay=("rmse_steel", "mean"), rmse_transfer_replay=("rmse_transfer", "mean"),
    )
    ref = pd.read_csv(REFERENCE_PATH)[["n", "r2_steel", "r2_transfer", "rmse_steel", "rmse_transfer"]]
    merged = agg.merge(ref, on="n")

    max_diff = 0.0
    for _, row in merged.iterrows():
        diffs = {
            "r2_steel": abs(row["r2_steel_replay"] - row["r2_steel"]),
            "r2_transfer": abs(row["r2_transfer_replay"] - row["r2_transfer"]),
            "rmse_steel": abs(row["rmse_steel_replay"] - row["rmse_steel"]),
            "rmse_transfer": abs(row["rmse_transfer_replay"] - row["rmse_transfer"]),
        }
        max_diff = max(max_diff, *diffs.values())

    print(f"\nDoğrulama — replay ortalaması vs results/steel_transfer_sample_size_random.csv:")
    print(f"Maksimum fark (tüm n, tüm metrik): {max_diff:.2e}  (TOL_EXACT={TOL_EXACT:.0e})")
    if max_diff < TOL_EXACT:
        print("DOĞRULANDI: replay, orijinal LightGBM fewshot sonucuyla bire bir örtüşüyor.")
    else:
        print("UYARI: replay, referanstan TOL_EXACT'tan FAZLA sapıyor — mantık orijinal script'ten "
              "sapmış olabilir, A2.3 Wilcoxon testine güvenilmeden önce bu araştırılmalı.")
        sys.exit(1)


if __name__ == "__main__":
    main()
