#!/usr/bin/env python3
"""
G0 regresyon kapısı (process_5): G0a = genişletilmiş `transfer_mtnn_model.py`, eski
sürümle (git OLD_REV) varsayılan argümanlarla bit-bit aynı tahmin üretmeli
(--quick, fold0/seed0 Joint, tolerans 0.0); G0b = process_4 V3 Joint ("3) B2-a
Joint") satırı <=1e-6 R² içinde yeniden üretilmeli (tam mod). Hiçbir results/ dosyasının üzerine YAZMAZ; yalnız okur ve karşılaştırır.

  python3 scripts/mtnn_g0_check.py --quick   # yalnız fold0/seed0 (hızlı)
  python3 scripts/mtnn_g0_check.py           # tam: 5 fold x 10 seed

Karşılaştırma: referans = results/mtnn_steel_transfer_predictions.csv (OOF tahminler)
ve results/mtnn_steel_transfer.csv (Silicon fold-ort. R² / Steel pooled R²).
Çıkış kodu 0 = geçti, 1 = kaldı.
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "scripts")
from transfer_common import metrics, metrics_per_fold  # noqa: E402
from transfer_mtnn_eval import fold_tensors, load_data, mat_ids  # noqa: E402
from transfer_mtnn_model import (  # noqa: E402
    DEVICE, LAMBDA_STEEL, SEEDS, SILICON_ID, STEEL_ID, build_model, predict, train_loop,
)

TOL = 1e-6  # G0b: referans CSV çözünürlüğü (bkz. processdiary_5.md)
OLD_REV = "ad50f4e"  # G0a: process_4 sonrası model modülü
VARIANT = "3) B2-a Joint"


def joint_predict(seed, ft, build_model=build_model, train_loop=train_loop, predict=predict):
    """run_joint'in 'joint' dalı (fine-tune'suz), varsayılan config. Dönüş: µm."""
    model = build_model(seed)
    n_si, n_st = ft["X_si_tr"].shape[0], ft["X_st_tr"].shape[0]
    X = torch.cat([ft["X_si_tr"], ft["X_st_tr"]])
    y = torch.cat([ft["y_si_tr"], ft["y_st_tr"]])
    mat = torch.cat([mat_ids(n_si, SILICON_ID), mat_ids(n_st, STEEL_ID)])
    is_steel = torch.cat([torch.zeros(n_si, dtype=torch.bool, device=DEVICE),
                          torch.ones(n_st, dtype=torch.bool, device=DEVICE)])
    train_loop(model, X, y, mat, is_steel, lam=LAMBDA_STEEL, lam_mode="epoch_normalized")
    p_si = predict(model, ft["X_si_te"], mat_ids(ft["X_si_te"].shape[0], SILICON_ID))
    p_st = predict(model, ft["X_st_te"], mat_ids(ft["X_st_te"].shape[0], STEEL_ID))
    return p_si * ft["sd_y"] + ft["mu_y"], p_st * ft["sd_y"] + ft["mu_y"]


def g0a(si, st):
    """Eski modül (git OLD_REV) vs yeni modül: fold0/seed0 Joint Silicon tahmini bit-bit aynı mı."""
    import importlib.util
    import subprocess
    import tempfile
    src = subprocess.run(["git", "show", f"{OLD_REV}:scripts/transfer_mtnn_model.py"],
                         check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/old_mtnn_model.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("old_mtnn_model", path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
    ft = fold_tensors(si, st, 0)
    new_si, _ = joint_predict(0, ft, build_model, train_loop, predict)
    old_si, _ = joint_predict(0, ft, old.build_model, old.train_loop, old.predict)
    diff = float(np.abs(new_si - old_si).max())
    print(f"G0a: maks |yeni - eski| = {diff:.3e}")
    print(f"G0a {'GECTI' if diff == 0.0 else 'KALDI'} (tol=0.0)")
    return 0 if diff == 0.0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="yalnız fold0/seed0")
    args = ap.parse_args()

    si, st = load_data()
    ref_p = pd.read_csv("results/mtnn_steel_transfer_predictions.csv")
    ref_p = ref_p[ref_p["variant"] == VARIANT]
    ref_si = ref_p[ref_p["material"] == "Silicon"]["pred_um"].values
    ref_st = ref_p[ref_p["material"] == "Steel"]["pred_um"].values
    assert len(ref_si) == len(si) and len(ref_st) == len(st), "referans satır sayısı uyuşmuyor"
    ref_row = pd.read_csv("results/mtnn_steel_transfer.csv").set_index("Varyant").loc[VARIANT]

    seeds = SEEDS[:1] if args.quick else SEEDS
    folds = [0] if args.quick else range(5)
    oof_si, oof_st = np.full(len(si), np.nan), np.full(len(st), np.nan)
    for f in folds:
        ft = fold_tensors(si, st, f)
        acc_si, acc_st = 0.0, 0.0
        for seed in seeds:
            p_si, p_st = joint_predict(seed, ft)
            acc_si = acc_si + p_si / len(seeds)
            acc_st = acc_st + p_st / len(seeds)
            print(f"fold {f} seed {seed} bitti", flush=True)
        oof_si[ft["si_te_mask"]] = acc_si
        oof_st[ft["st_te_mask"]] = acc_st

    ok_si, ok_st = ~np.isnan(oof_si), ~np.isnan(oof_st)
    if args.quick:
        return g0a(si, st)

    d_pred = max(np.abs(oof_si - ref_si).max(), np.abs(oof_st - ref_st).max())
    r2_si = metrics_per_fold(si["depth_um"].values.astype(float), oof_si, si["fold"].values)["r2"]
    r2_st = metrics(st["depth_um"].values.astype(float), oof_st)["r2"]
    d_si = abs(r2_si - ref_row["silicon_cv_r2"])
    d_st = abs(r2_st - ref_row["steel_cv_r2"])
    print(f"Silicon R2: yeni={r2_si:.12f} ref={ref_row['silicon_cv_r2']:.12f} |fark|={d_si:.3e}")
    print(f"Steel   R2: yeni={r2_st:.12f} ref={ref_row['steel_cv_r2']:.12f} |fark|={d_st:.3e}")
    print(f"maks |tahmin farkı| (um) = {d_pred:.3e}")
    passed = d_si < TOL and d_st < TOL
    print(f"G0b {'GECTI' if passed else 'KALDI'} (tol={TOL:g})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
