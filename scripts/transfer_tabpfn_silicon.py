#!/usr/bin/env python3
"""
Aşama A1 — TabPFN Silicon 5-fold CV (process_4)
=================================================================
    .venv-tabpfn/bin/python scripts/transfer_tabpfn_silicon.py [--only-fold N]

Model: `.venv-tabpfn` içindeki `tabpfn` PAKETİ sürüm 9.1.0; bu paketin
varsayılan MODEL sürümü "v2" değil **V3.5**'tir (`tabpfn.settings.
TabPFNSettings.model_version` varsayılanı `ModelVersion.V3_5` — HuggingFace
`Prior-Labs/tabpfn_3_5`). Bu script hiçbir model-sürümü seçmiyor, kütüphanenin
varsayılanı kullanılıyor.

Silicon Wafer verisinde, LightGBM referansıyla (ablation_final_model.py,
CV R²=0.7413 fold-ortalama) ADİL kıyaslanabilecek bir TabPFN 5-fold CV
çalıştırır. Split, `results/transfer_splits_silicon.csv`'den okunur (Aşama 0'da
dondurulmuş, LightGBM'in `StratifiedKFold(5, shuffle=True, random_state=42)`
ile birebir aynı fold ataması) — split BURADA ÜRETİLMEZ.

Her fold için: diğer 4 fold'da TabPFNRegressor (varsayılan ayarlar,
random_state=42, hiçbir hiperparametre araması YOK — TabPFN'in tasarım
felsefesi) eğitilir, o fold'un test noktaları tahmin edilir. Özellik seti
LightGBM ile aynı: `make_features()` -> [log(scan_speed), pass_count, power].

Metrik: `transfer_common.metrics_per_fold()` (fold-ortalama — Silicon
referansı bu tanımla üretildi, bkz. `metrics()` docstring'i / K1 kuralı).

Çıktılar:
  - results/tabpfn_silicon_cv.csv          (fold bazlı metrikler + özet satırlar)
  - results/tabpfn_silicon_predictions.csv (OOF tahminler, nokta bazlı)

Hiçbir mevcut dosyayı değiştirmez/yeniden üretmez.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd
from tabpfn import TabPFNRegressor

sys.path.insert(0, "scripts")
from transfer_common import make_features, metrics, metrics_per_fold  # noqa: E402

SPLITS_PATH = "results/transfer_splits_silicon.csv"
CV_OUT_PATH = "results/tabpfn_silicon_cv.csv"
PRED_OUT_PATH = "results/tabpfn_silicon_predictions.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-fold", type=int, default=None,
                     help="Sadece bu fold no'yu çalıştır (hız testi için). Belirtilmezse 5 fold'un hepsi çalışır.")
    args = ap.parse_args()

    splits = pd.read_csv(SPLITS_PATH)
    print(f"Split dosyası okundu: {SPLITS_PATH} ({len(splits)} nokta, "
          f"fold'lar={sorted(splits['fold'].unique())})")

    X = make_features(splits["scan_speed"].values, splits["pass_count"].values, splits["power"].values)
    y = splits["depth_um"].values
    fold_ids = splits["fold"].values

    folds_to_run = [args.only_fold] if args.only_fold is not None else sorted(splits["fold"].unique())

    oof_pred = np.full(len(y), np.nan)
    per_fold_rows = []
    t_start_all = time.time()

    for f in folds_to_run:
        train_idx = np.where(fold_ids != f)[0]
        test_idx = np.where(fold_ids == f)[0]

        t0 = time.time()
        model = TabPFNRegressor(random_state=42)
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        elapsed = time.time() - t0

        oof_pred[test_idx] = pred
        fold_metrics = metrics(y[test_idx], pred)
        fold_metrics["fold"] = f
        fold_metrics["n_test"] = len(test_idx)
        fold_metrics["elapsed_sec"] = round(elapsed, 2)
        per_fold_rows.append(fold_metrics)
        print(f"Fold {f}: n_test={len(test_idx)}  R²={fold_metrics['r2']:.4f}  "
              f"RMSE={fold_metrics['rmse']:.3f} µm  ({elapsed:.1f}s)")

    elapsed_all = time.time() - t_start_all
    print(f"\nToplam çalışma süresi ({len(folds_to_run)} fold): {elapsed_all:.1f}s")

    cols = ["fold", "n_test", "r2", "rmse", "mae", "median_ae", "adj_r2", "adj_rmse",
            "tol_accuracy", "elapsed_sec"]
    cv_df = pd.DataFrame(per_fold_rows)[cols]

    if args.only_fold is None:
        # Tam 5-fold koşusu: fold-ortalama özet (K1 kararı bu tanımla kıyaslanır).
        summary = metrics_per_fold(y, oof_pred, fold_ids)
        mean_row = {"fold": "mean", "n_test": int(np.sum(~np.isnan(oof_pred))),
                     "elapsed_sec": round(elapsed_all, 2)}
        std_row = {"fold": "std", "n_test": "", "elapsed_sec": ""}
        for k in ["r2", "rmse", "mae", "median_ae", "adj_r2", "adj_rmse", "tol_accuracy"]:
            mean_row[k] = summary[k]
            std_row[k] = summary[f"{k}_std"]
        cv_df = pd.concat([cv_df, pd.DataFrame([mean_row, std_row])[cols]], ignore_index=True)

        cv_df.to_csv(CV_OUT_PATH, index=False)
        print(f"Kaydedildi: {CV_OUT_PATH}")

        pred_df = splits[["point_index", "power", "scan_speed", "pass_count", "depth_um", "fold"]].copy()
        pred_df["pred_tabpfn_um"] = oof_pred
        pred_df.to_csv(PRED_OUT_PATH, index=False)
        print(f"Kaydedildi: {PRED_OUT_PATH}")

        print(f"\nTabPFN Silicon CV (fold-ortalama) R²={summary['r2']:.4f} ±{summary['r2_std']:.4f}  "
              f"RMSE={summary['rmse']:.3f} ±{summary['rmse_std']:.3f} µm")
    else:
        print("\n--only-fold belirtildi: CSV çıktıları yazılmadı (bu bir hız testi çalışmasıydı).")
        print(cv_df.to_string(index=False))


if __name__ == "__main__":
    main()
