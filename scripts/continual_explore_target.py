#!/usr/bin/env python3
"""
process_7 KEŞİFSEL: Si ön-eğitiminde hedef/kayıp uyumsuzluğu testi (yalnız dev/valid).
Seçim fazındaki 4 Si config'i (3 rotasyon, K=10 seed, 1500 epoch, aynı seed protokolü) şu
(hedef, kayıp) kombinasyonlarıyla koşar: (log,huber) [referans], (log,mse), (linear,huber),
(linear,mse). Test etiketlerine dokunulmaz; load_data test için depth_um'u NaN bırakır.

Çıktı: results/continual/explore_target.csv (rotasyon başına + 'mean' satırları) + konsol tablosu.
Metrikler µm'de (pooled R2, RMSE, MAE); r2_log = log-uzayı R2 (log(max(tahmin, 1e-3)) vs log(y));
mae_le5 / mae_5_20 / mae_gt20 = derinlik bandına göre valid MAE.
Kullanım: python scripts/continual_explore_target.py [--data-dir results] [--out ...] [--seeds 10]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import continual_train as ct   # noqa: E402

COMBOS = [("log", "huber"), ("log", "mse"), ("linear", "huber"), ("linear", "mse")]
BANDS = [("mae_le5", -np.inf, 5.0), ("mae_5_20", 5.0, 20.0), ("mae_gt20", 20.0, np.inf)]
LOG_FLOOR_UM = 1e-3


def band_mae(y, pred):
    out = {}
    for name, lo, hi in BANDS:
        m = (y > lo) & (y <= hi)
        out[name] = float(np.abs(pred[m] - y[m]).mean()) if m.any() else float("nan")
        out["n_" + name[4:]] = int(m.sum())
    return out


def r2_log(y, pred):
    return ct.metrics(np.log(y), np.log(np.maximum(pred, LOG_FLOOR_UM)))["r2"]


def run_one(df, replay_ids, cfg, rot, target, loss, K, device):
    fold = ct.Fold(df, replay_ids, rot, False, device, target)
    params = ct.fit_pretrain(cfg, fold, ct.seed_for(rot, 0), device, K, loss_kind=loss)
    met = ct.eval_valid(params, fold, 0, False)[0]
    v = fold.valid[0]
    mean, _ = ct.ensemble(ct.predict_std(params, v["X"], v["P"], False), fold)
    return {"r2": met["r2"], "rmse": met["rmse"], "mae": met["mae"], "neg_clipped": met["neg_clipped"],
            "r2_log": r2_log(v["y_um"], mean), "n": met["n"], **band_mae(v["y_um"], mean)}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data-dir", default="results")
    ap.add_argument("--grid", default=os.path.join(here, "continual_grid.json"))
    ap.add_argument("--out", default="results/continual/explore_target.csv")
    ap.add_argument("--ref", default="results/continual/select/valid_metrics.csv",
                    help="seçim fazı valid_metrics.csv (referans karşılaştırması)")
    ap.add_argument("--seeds", type=int, default=ct.N_SEEDS)
    args = ap.parse_args()

    device = ct.pick_device("cpu")
    ct.setup_determinism(0)
    df, replay_ids = ct.load_data(args.data_dir)
    cfgs = ct.pretrain_configs(ct.load_grid(args.grid))
    t0, rows = time.time(), []
    for target, loss in COMBOS:
        for cfg in cfgs:
            cid = ct.cfg_id(cfg)
            per_rot = []
            for rot in range(ct.N_ROT):
                r = run_one(df, replay_ids, cfg, rot, target, loss, args.seeds, device)
                per_rot.append(r)
                rows.append({"target": target, "loss": loss, "config_id": cid, "rot": rot, **r})
                print(f"[{time.time() - t0:7.1f}s] {target}/{loss} {cid} rot{rot} "
                      f"R2={r['r2']:.4f} neg={r['neg_clipped']}", flush=True)
            mean = {k: float(np.mean([p[k] for p in per_rot])) for k in per_rot[0] if not k.startswith("n")}
            mean["neg_clipped"] = int(sum(p["neg_clipped"] for p in per_rot))
            rows.append({"target": target, "loss": loss, "config_id": cid, "rot": "mean", **mean})
    elapsed = time.time() - t0

    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    res.to_csv(args.out, index=False, float_format="%.10g")

    m = res[res["rot"] == "mean"].copy()
    m["cfg"] = m["config_id"].str.replace("_lr0.001_epochs1500", "", regex=False)
    cols = ["r2", "rmse", "mae", "r2_log", "mae_le5", "mae_5_20", "mae_gt20", "neg_clipped"]
    print("\n=== Si valid, 3-rot ortalama (µm) ===")
    print(m[["target", "loss", "cfg"] + cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Kombinasyon en iyisi (config max R2) ===")
    best = m.loc[m.groupby(["target", "loss"])["r2"].idxmax()]
    print(best[["target", "loss", "cfg"] + cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if os.path.exists(args.ref):
        ref = pd.read_csv(args.ref)
        ref = ref[ref["arm"] == "pre"].groupby("config_id")["r2"].mean()
        mine = m[(m["target"] == "log") & (m["loss"] == "huber")].set_index("config_id")["r2"]
        cmp = pd.DataFrame({"select_r2": ref, "bu_kosu_r2": mine}).dropna()
        cmp["fark"] = cmp["bu_kosu_r2"] - cmp["select_r2"]
        print("\n=== (log,huber) referansı vs seçim fazı ===")
        print(cmp.to_string(float_format=lambda x: f"{x:.6f}"))
    print(f"\nSüre: {elapsed:.0f}s ({elapsed / 60:.1f} dk), cihaz={device.type}, seed={args.seeds}")


if __name__ == "__main__":
    main()
