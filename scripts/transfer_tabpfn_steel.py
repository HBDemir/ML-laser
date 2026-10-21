#!/usr/bin/env python3
"""
Aşama A2 — TabPFN Silicon→Steel Transfer (process_4)
=================================================================
    .venv-tabpfn/bin/python scripts/transfer_tabpfn_steel.py --phase full
    .venv-tabpfn/bin/python scripts/transfer_tabpfn_steel.py --phase timing
    .venv-tabpfn/bin/python scripts/transfer_tabpfn_steel.py --phase fewshot

Model: `tabpfn` paket sürümü 9.1.0, varsayılan MODEL sürümü V3.5 ("v2" değil
— bkz. `scripts/transfer_tabpfn_silicon.py` docstring'i / `process_4/
processdiary_4.md`'deki "Sürüm netliği" notu). Hiçbir model-sürümü seçimi
yapılmıyor, kütüphane varsayılanı kullanılıyor.

Üç varyant karşılaştırılıyor (LightGBM'in zero-shot/steel-only/transfer
üçlüsüyle ADİL kıyaslanabilsin diye aynı mantık, ama TabPFN'in context'i
ile):
  A) Zero-shot   — context: yalnızca 597 Silicon nokta (3 özellik). Steel'e
                    hiç bakılmaz, Steel test noktalarında tahmin yapılır.
  B) Steel-only  — context: yalnızca o fold/split'in Steel train noktaları
                    (3 özellik, Silicon'a hiç bakılmaz).
  C) Joint       — context: 597 Silicon + o fold/split'in Steel train
                    noktaları, özelliklere `is_steel` (0/1) eklenmiş (4.
                    özellik). Tahmin yalnızca Steel test noktalarında
                    (is_steel=1 ile).

Split kaynakları (BURADA ÜRETİLMEZ, dondurulmuş dosyalardan okunur):
  - results/transfer_splits_silicon.csv   (597 Silicon nokta, context için)
  - results/transfer_splits_steel_full.csv    (44 Steel nokta, 5-fold CV — Aşama A2.1)
  - results/transfer_splits_steel_fewshot.csv (13 n × 50 rep train/test — Aşama A2.3)

Metrik: `transfer_common.metrics()` (POOLED — LightGBM'in Steel
steel-only/transfer referansları 0.807/0.802 bu tanımla üretildi; Silicon'daki
fold-ortalama tanımıyla KARIŞTIRILMAMALI, bkz. `metrics()` docstring'i).

Çıktılar (faza göre):
  --phase full     -> results/tabpfn_steel_transfer.csv
  --phase timing   -> konsola süre tahmini basar, hiçbir dosya yazmaz
  --phase fewshot  -> results/tabpfn_steel_fewshot.csv, results/tabpfn_predictions.csv

Hiçbir mevcut dosyayı değiştirmez.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
from tabpfn import TabPFNRegressor

sys.path.insert(0, "scripts")
from transfer_common import make_features, metrics, N_LIST, N_RANDOM_REPEATS  # noqa: E402

SILICON_SPLITS = "results/transfer_splits_silicon.csv"
STEEL_FULL_SPLITS = "results/transfer_splits_steel_full.csv"
STEEL_FEWSHOT_SPLITS = "results/transfer_splits_steel_fewshot.csv"

FULL_OUT_PATH = "results/tabpfn_steel_transfer.csv"
FEWSHOT_OUT_PATH = "results/tabpfn_steel_fewshot.csv"
FEWSHOT_PRED_PATH = "results/tabpfn_predictions.csv"
LIGHTGBM_COMPARISON_PATH = "results/steel_transfer_comparison.csv"


def load_silicon():
    df = pd.read_csv(SILICON_SPLITS)
    X = make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)
    y = df["depth_um"].values
    return X, y


def load_steel_full():
    df = pd.read_csv(STEEL_FULL_SPLITS)
    X = make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)
    y = df["depth_um"].values
    fold = df["fold"].values
    return df, X, y, fold


def add_is_steel(X, value):
    col = np.full((X.shape[0], 1), float(value), dtype=float)
    return np.hstack([X, col])


def fit_predict_steelonly(X_tr, y_tr, X_te):
    m = TabPFNRegressor(random_state=42)
    m.fit(X_tr, y_tr)
    return m.predict(X_te)


def fit_predict_joint(X_si, y_si, X_st_tr, y_st_tr, X_st_te):
    X_si_j = add_is_steel(X_si, 0.0)
    X_tr_j = add_is_steel(X_st_tr, 1.0)
    X_te_j = add_is_steel(X_st_te, 1.0)
    X_joint = np.vstack([X_si_j, X_tr_j])
    y_joint = np.concatenate([y_si, y_st_tr])
    m = TabPFNRegressor(random_state=42)
    m.fit(X_joint, y_joint)
    return m.predict(X_te_j)


def fit_predict_zeroshot(X_si, y_si, X_te):
    m = TabPFNRegressor(random_state=42)
    m.fit(X_si, y_si)
    return m.predict(X_te)


# ──────────────────────────────────────────────────────────────────────────────
# AŞAMA A2.1 — Tam veri, 3 varyant, 5-fold CV, pooled metrik
# ──────────────────────────────────────────────────────────────────────────────
def run_full():
    X_si, y_si = load_silicon()
    df_st, X_st, y_st, fold = load_steel_full()
    folds = sorted(np.unique(fold))
    print(f"Silicon: {len(y_si)} nokta (context)  |  Steel: {len(y_st)} nokta, {len(folds)} fold")

    pred_zeroshot = np.full(len(y_st), np.nan)
    pred_steelonly = np.full(len(y_st), np.nan)
    pred_joint = np.full(len(y_st), np.nan)

    t_start = time.time()
    for f in folds:
        train_idx = np.where(fold != f)[0]
        test_idx = np.where(fold == f)[0]
        t0 = time.time()

        pred_zeroshot[test_idx] = fit_predict_zeroshot(X_si, y_si, X_st[test_idx])
        pred_steelonly[test_idx] = fit_predict_steelonly(X_st[train_idx], y_st[train_idx], X_st[test_idx])
        pred_joint[test_idx] = fit_predict_joint(X_si, y_si, X_st[train_idx], y_st[train_idx], X_st[test_idx])

        print(f"Fold {f}: n_test={len(test_idx)}  ({time.time() - t0:.1f}s)")
    print(f"Toplam süre: {time.time() - t_start:.1f}s")

    rows = []
    for label, pred in [("A) Zero-shot (yalnız Silicon context)", pred_zeroshot),
                          ("B) Steel-only (yalnız Steel context)", pred_steelonly),
                          ("C) Joint (Silicon+Steel context, is_steel)", pred_joint)]:
        row = metrics(y_st, pred)
        row["Yaklaşım"] = label
        rows.append(row)
    out = pd.DataFrame(rows)[["Yaklaşım", "r2", "rmse", "mae", "median_ae", "adj_r2", "adj_rmse", "tol_accuracy"]]

    lgbm_ref = pd.read_csv(LIGHTGBM_COMPARISON_PATH)
    out["lightgbm_reference_r2"] = lgbm_ref["R²"].values
    out["lightgbm_reference_rmse"] = lgbm_ref["RMSE (µm)"].values

    print("\n" + out.to_string(index=False))
    out.to_csv(FULL_OUT_PATH, index=False)
    print(f"\nKaydedildi: {FULL_OUT_PATH}")

    per_point = pd.DataFrame({
        "power": df_st["power"], "scan_speed": df_st["scan_speed"], "pass_count": df_st["pass_count"],
        "measured_um": y_st, "pred_zeroshot_um": pred_zeroshot, "pred_steelonly_um": pred_steelonly,
        "pred_joint_um": pred_joint,
    })
    per_point.to_csv("results/tabpfn_steel_transfer_predictions.csv", index=False)
    print("Kaydedildi: results/tabpfn_steel_transfer_predictions.csv")


# ──────────────────────────────────────────────────────────────────────────────
# AŞAMA A2.2 — Süre tahmini (n=40 ve n=4, rep=0,1,2, steel-only+joint)
# ──────────────────────────────────────────────────────────────────────────────
def run_timing():
    X_si, y_si = load_silicon()
    fewshot = pd.read_csv(STEEL_FEWSHOT_SPLITS)

    steelonly_times, joint_times = [], []
    for n in (40, 4):
        for rep in (0, 1, 2):
            sub = fewshot[(fewshot["n"] == n) & (fewshot["rep"] == rep)]
            tr = sub[sub["split"] == "train"]
            te = sub[sub["split"] == "test"]
            X_tr = make_features(tr["scan_speed"].values, tr["pass_count"].values, tr["power"].values)
            y_tr = tr["depth_um"].values
            X_te = make_features(te["scan_speed"].values, te["pass_count"].values, te["power"].values)

            t0 = time.time()
            fit_predict_steelonly(X_tr, y_tr, X_te)
            t_steelonly = time.time() - t0
            steelonly_times.append(t_steelonly)

            t0 = time.time()
            fit_predict_joint(X_si, y_si, X_tr, y_tr, X_te)
            t_joint = time.time() - t0
            joint_times.append(t_joint)

            print(f"n={n} rep={rep}: steel-only={t_steelonly:.2f}s  joint={t_joint:.2f}s")

    mean_steelonly = np.mean(steelonly_times)
    mean_joint = np.mean(joint_times)
    total_fits_per_variant = len(N_LIST) * N_RANDOM_REPEATS  # 13 * 50 = 650
    est_total_sec = total_fits_per_variant * (mean_steelonly + mean_joint)

    print(f"\nOrtalama steel-only fit süresi: {mean_steelonly:.2f}s")
    print(f"Ortalama joint fit süresi: {mean_joint:.2f}s")
    print(f"Tam tarama: {total_fits_per_variant} (n,rep) x 2 varyant = {total_fits_per_variant * 2} fit")
    print(f"Tahmini toplam süre: {est_total_sec:.0f}s ({est_total_sec / 60:.1f} dakika)")


# ──────────────────────────────────────────────────────────────────────────────
# AŞAMA A2.3 — Tam az-örnek taraması (13 n x 50 rep, steel-only + joint)
# ──────────────────────────────────────────────────────────────────────────────
def run_fewshot():
    X_si, y_si = load_silicon()
    fewshot = pd.read_csv(STEEL_FEWSHOT_SPLITS)

    pred_rows = []
    per_n_rows = []
    t_start_all = time.time()

    for n in N_LIST:
        r2_steelonly, r2_joint = [], []
        rmse_steelonly, rmse_joint = [], []
        t0_n = time.time()
        for rep in range(N_RANDOM_REPEATS):
            sub = fewshot[(fewshot["n"] == n) & (fewshot["rep"] == rep)]
            tr = sub[sub["split"] == "train"]
            te = sub[sub["split"] == "test"]
            X_tr = make_features(tr["scan_speed"].values, tr["pass_count"].values, tr["power"].values)
            y_tr = tr["depth_um"].values
            X_te = make_features(te["scan_speed"].values, te["pass_count"].values, te["power"].values)
            y_te = te["depth_um"].values

            pred_so = fit_predict_steelonly(X_tr, y_tr, X_te)
            pred_jt = fit_predict_joint(X_si, y_si, X_tr, y_tr, X_te)

            m_so = metrics(y_te, pred_so)
            m_jt = metrics(y_te, pred_jt)
            r2_steelonly.append(m_so["r2"]); rmse_steelonly.append(m_so["rmse"])
            r2_joint.append(m_jt["r2"]); rmse_joint.append(m_jt["rmse"])

            for idx, pt_idx in enumerate(te["point_index"].values):
                pred_rows.append(dict(n=n, rep=rep, point_index=int(pt_idx),
                                        measured_um=y_te[idx],
                                        pred_steelonly_um=pred_so[idx], pred_joint_um=pred_jt[idx]))

        per_n_rows.append(dict(
            n=n,
            tabpfn_steelonly_r2_mean=np.mean(r2_steelonly), tabpfn_steelonly_r2_std=np.std(r2_steelonly),
            tabpfn_joint_r2_mean=np.mean(r2_joint), tabpfn_joint_r2_std=np.std(r2_joint),
            tabpfn_steelonly_rmse_mean=np.mean(rmse_steelonly), tabpfn_joint_rmse_mean=np.mean(rmse_joint),
        ))
        print(f"n={n}: steel-only R²={np.mean(r2_steelonly):.3f}±{np.std(r2_steelonly):.3f}  "
              f"joint R²={np.mean(r2_joint):.3f}±{np.std(r2_joint):.3f}  ({time.time() - t0_n:.0f}s)")

    print(f"\nToplam süre: {time.time() - t_start_all:.0f}s")

    pd.DataFrame(per_n_rows).to_csv(FEWSHOT_OUT_PATH.replace(".csv", "_raw_tabpfn.csv"), index=False)
    pd.DataFrame(pred_rows).to_csv(FEWSHOT_PRED_PATH, index=False)
    print(f"Kaydedildi (ara/raw): {FEWSHOT_OUT_PATH.replace('.csv', '_raw_tabpfn.csv')}")
    print(f"Kaydedildi: {FEWSHOT_PRED_PATH}")
    print("\nNOT: LightGBM-eşleştirilmiş Wilcoxon/kazanma-oranı için AYRICA "
          "scripts/replay_lightgbm_fewshot.py çalıştırılıp iki raw dosya birleştirilmeli "
          "(bu script'in görevi sadece TabPFN tarafı).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["full", "timing", "fewshot"], required=True)
    args = ap.parse_args()
    if args.phase == "full":
        run_full()
    elif args.phase == "timing":
        run_timing()
    elif args.phase == "fewshot":
        run_fewshot()


if __name__ == "__main__":
    main()
