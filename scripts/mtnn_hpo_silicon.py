#!/usr/bin/env python3
"""
MTNN HPO Aşama 4 — Silicon-only arama koşum hattı (process_5)
================================================================================
    python3 scripts/mtnn_hpo_silicon.py --mode timing --threads 2
    python3 scripts/mtnn_hpo_silicon.py --mode noise  --threads 2
    python3 scripts/mtnn_hpo_silicon.py --mode search --configs 0-15 --threads 2 [--seed-block 0]
    python3 scripts/mtnn_hpo_silicon.py --mode predictions     # arama bitince

Ön-kayıt: process_5/processdiary_5.md (eşik/uzay burada DEĞİŞTİRİLMEZ).
Protokol transfer_mtnn_eval.py'den import edilir (fold_tensors: mu/sd yalnız o
fold'un Silicon train'inden). Steel okunmaz: fold_tensors'a boş bir "Steel"
çerçevesi geçirilir (Steel tensörleri kullanılmaz). Malzeme id = SILICON_ID,
lam=1.0. Her config: 5 fold x 10 init; tahminler ÖNCE init'ler üzerinden
ortalanır, SONRA metrik (transfer_common.metrics_per_fold, fold-ortalama).

Yeniden başlatılabilirlik: her config bittiğinde results/mtnn_hpo_silicon_ckpt/
block{B}/ altına atomik yazılır (satır + OOF); yeniden çalıştırınca biten
config_id'ler atlanır. config.json parmak izi farklıysa durur. 4 paralel süreç
aynı ckpt klasörünü güvenle paylaşır (config başına ayrı dosya); her süreç
sonunda tüm ckpt'lerden results/mtnn_hpo_silicon.csv'yi atomik yeniden üretir.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from transfer_common import metrics, metrics_per_fold  # noqa: E402
from transfer_mtnn_eval import SILICON_SPLITS, fold_tensors, mat_ids, unscale  # noqa: E402
from transfer_mtnn_model import SILICON_ID, build_model, predict, train_loop  # noqa: E402

CONFIGS_PATH = os.path.join(ROOT, "results/mtnn_hpo_configs.csv")
SPLITS_PATH = os.path.join(ROOT, SILICON_SPLITS)
OUT_PATH = os.path.join(ROOT, "results/mtnn_hpo_silicon.csv")
NOISE_PATH = os.path.join(ROOT, "results/mtnn_hpo_silicon_noise.csv")
PRED_PATH = os.path.join(ROOT, "results/mtnn_hpo_silicon_predictions.csv")
CKPT_ROOT = os.path.join(ROOT, "results/mtnn_hpo_silicon_ckpt")

HP_COLS = ["hidden", "depth", "dropout", "weight_decay", "lr", "epochs", "batch_size", "activation"]
N_FOLDS = 5
N_SEEDS = 10
BUDGET_LIMIT_H = 4.0


def seeds_for_block(block):
    return list(range(block * N_SEEDS, (block + 1) * N_SEEDS))


def file_md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_inputs():
    si = pd.read_csv(SPLITS_PATH)
    cfgs = pd.read_csv(CONFIGS_PATH)
    if len(cfgs) != 64 or cfgs["config_id"].tolist() != list(range(64)):
        raise ValueError("mtnn_hpo_configs.csv: config_id 0..63 bekleniyordu")
    return si, cfgs


def fold_data(si):
    """Fold başına tensörler; Steel yerine boş çerçeve (bkz. modül docstring'i)."""
    empty_st = si.iloc[:0]
    return [fold_tensors(si, empty_st, f) for f in range(N_FOLDS)]


def train_predict(cfg, seed, ft):
    """Tek (config, seed, fold) eğitimi -> test noktaları için µm tahmini."""
    model = build_model(seed, hidden=int(cfg["hidden"]), depth=int(cfg["depth"]),
                        dropout=float(cfg["dropout"]), activation=str(cfg["activation"]))
    n = ft["X_si_tr"].shape[0]
    train_loop(model, ft["X_si_tr"], ft["y_si_tr"], mat_ids(n, SILICON_ID),
               torch.zeros(n, dtype=torch.bool), epochs=int(cfg["epochs"]), lr=float(cfg["lr"]),
               weight_decay=float(cfg["weight_decay"]), lam=1.0, batch_size=int(cfg["batch_size"]))
    pred = predict(model, ft["X_si_te"], mat_ids(ft["X_si_te"].shape[0], SILICON_ID))
    return unscale(pred, ft["mu_y"], ft["sd_y"])


def evaluate_config(cfg, si, fds, seeds, log=None):
    """Dönüş: (metrik satırı dict, OOF tahmin dizisi). Init'ler üzerinden ortalama -> metrik."""
    y = si["depth_um"].values.astype(float)
    folds = si["fold"].values
    oof = np.full(len(si), np.nan)
    for f, ft in enumerate(fds):
        te_idx = np.where(ft["si_te_mask"])[0]
        acc = np.zeros(len(te_idx))
        for seed in seeds:
            acc += train_predict(cfg, seed, ft) / len(seeds)
        oof[te_idx] = acc
        if log:
            log(f"    fold {f + 1}/{N_FOLDS} bitti")
    if np.isnan(oof).any():
        raise RuntimeError("OOF tahminlerde boşluk var (fold eşleştirme hatası)")
    m = metrics_per_fold(y, oof, folds)
    fold_r2 = [metrics(y[folds == f], oof[folds == f])["r2"] for f in range(N_FOLDS)]
    row = dict(
        silicon_cv_r2=m["r2"], silicon_cv_r2_std=m["r2_std"],
        **{f"fold{f}_r2": fold_r2[f] for f in range(N_FOLDS)},
        silicon_cv_rmse=m["rmse"], silicon_cv_adj_r2=m["adj_r2"],
        silicon_cv_tol_accuracy=m["tol_accuracy"],
        diverged=bool(any((not np.isfinite(r)) or r < 0 for r in fold_r2)),
    )
    return row, oof


# ──────────────────────────────────────────────────────────────────────────────
# Atomik yazım + checkpoint
# ──────────────────────────────────────────────────────────────────────────────
def atomic_csv(df, path):
    tmp = f"{path}.tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def ckpt_dir_for(block):
    d = os.path.join(CKPT_ROOT, f"block{block}")
    os.makedirs(d, exist_ok=True)
    fp = dict(seed_block=block, n_seeds=N_SEEDS, n_folds=N_FOLDS,
              configs_md5=file_md5(CONFIGS_PATH), splits_md5=file_md5(SPLITS_PATH))
    cfg_path = os.path.join(d, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            old = json.load(fh)
        if old != fp:
            raise RuntimeError(f"ckpt farklı konfigürasyonla üretilmiş: {old} != {fp}. "
                               f"Eskisini silmeden devam edilmez.")
    else:
        tmp = f"{cfg_path}.tmp{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump(fp, fh)
        os.replace(tmp, cfg_path)
    return d


def parse_range(spec):
    ids = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        ids.update(range(int(a), int(b or a) + 1))
    bad = [i for i in ids if not 0 <= i < 64]
    if bad:
        raise ValueError(f"config_id aralık dışı: {sorted(bad)}")
    return sorted(ids)


def aggregate():
    """Tüm blokların ckpt satırlarından ana CSV'yi atomik yeniden üretir."""
    rows = []
    if os.path.isdir(CKPT_ROOT):
        for b in sorted(os.listdir(CKPT_ROOT)):
            d = os.path.join(CKPT_ROOT, b)
            rows += [pd.read_csv(os.path.join(d, fn)) for fn in sorted(os.listdir(d))
                     if fn.startswith("cfg") and fn.endswith("_row.csv")]
    if not rows:
        return None
    df = pd.concat(rows, ignore_index=True).sort_values(["seed_block", "config_id"])
    atomic_csv(df, OUT_PATH)
    return df


def run_search(ids, block, threads):
    si, cfgs = load_inputs()
    fds = fold_data(si)
    d = ckpt_dir_for(block)
    seeds = seeds_for_block(block)
    t_all = time.time()
    todo = [i for i in ids if not os.path.exists(os.path.join(d, f"cfg{i}_row.csv"))]
    print(f"[search] blok={block} seeds={seeds[0]}-{seeds[-1]} threads={threads}: "
          f"{len(ids)} config, {len(ids) - len(todo)} atlandı (checkpoint), {len(todo)} koşulacak", flush=True)
    for k, i in enumerate(todo, 1):
        cfg = cfgs.loc[cfgs["config_id"] == i].iloc[0]
        t0 = time.time()
        print(f"[search] config {i} başladı ({k}/{len(todo)}): "
              + " ".join(f"{c}={cfg[c]}" for c in HP_COLS), flush=True)
        row, oof = evaluate_config(cfg, si, fds, seeds, log=lambda m: print(m, flush=True))
        wall = time.time() - t0
        out = {"config_id": i, **{c: cfg[c] for c in HP_COLS}, **row,
               "seed_block": block, "threads": threads, "wall_time_s": wall}
        # OOF önce, satır sonra: satır dosyası "bitti" işaretidir.
        atomic_csv(pd.DataFrame(dict(point_index=si["point_index"].values, fold=si["fold"].values,
                                     measured_um=si["depth_um"].values, pred_um=oof)),
                   os.path.join(d, f"cfg{i}_oof.csv"))
        atomic_csv(pd.DataFrame([out]), os.path.join(d, f"cfg{i}_row.csv"))
        print(f"[search] config {i} BİTTİ: R2={row['silicon_cv_r2']:.4f} "
              f"diverged={row['diverged']} {wall:.0f}s (toplam {time.time() - t_all:.0f}s)", flush=True)
    df = aggregate()
    n_done = 0 if df is None else int(((df["seed_block"] == block)).sum())
    print(f"[search] süreç bitti: {time.time() - t_all:.0f}s; blok {block} toplam tamamlanan: {n_done}/64 "
          f"-> {OUT_PATH}", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# Gürültü tabanı: config #0, 3 bağımsız init bloğu
# ──────────────────────────────────────────────────────────────────────────────
def run_noise(threads):
    si, cfgs = load_inputs()
    fds = fold_data(si)
    cfg = cfgs.loc[cfgs["config_id"] == 0].iloc[0]
    rows = []
    for block in range(3):
        if os.path.exists(NOISE_PATH):
            prev = pd.read_csv(NOISE_PATH)
            if block in prev["seed_block"].tolist():
                rows = prev.to_dict("records")
                print(f"[noise] blok {block} zaten var, atlanıyor", flush=True)
                continue
        seeds = seeds_for_block(block)
        t0 = time.time()
        row, _ = evaluate_config(cfg, si, fds, seeds, log=lambda m: print(m, flush=True))
        rows.append({"config_id": 0, **{c: cfg[c] for c in HP_COLS}, **row, "seed_block": block,
                     "threads": threads, "wall_time_s": time.time() - t0})
        atomic_csv(pd.DataFrame(rows), NOISE_PATH)
        print(f"[noise] blok {block} (seed {seeds[0]}-{seeds[-1]}): R2={row['silicon_cv_r2']:.6f} "
              f"{time.time() - t0:.0f}s", flush=True)
    r2 = np.array([r["silicon_cv_r2"] for r in rows])
    s1, s0 = float(r2.std(ddof=1)), float(r2.std(ddof=0))
    print(f"\nconfig #0 blok R²'ler: {np.round(r2, 6).tolist()}  ortalama={r2.mean():.6f}")
    print(f"sigma_init (ddof=1, örnek std) = {s1:.6f} -> Δ = max(0.03, 4*sigma) = {max(0.03, 4 * s1):.6f}")
    print(f"sigma_init (ddof=0, popülasyon std) = {s0:.6f} -> Δ = {max(0.03, 4 * s0):.6f}")


# ──────────────────────────────────────────────────────────────────────────────
# Süre testi
# ──────────────────────────────────────────────────────────────────────────────
N_TRAIN_APPROX = 478  # ~597*4/5


def n_params(c):
    h, d = c["hidden"], c["depth"]
    return 11 * h + h + (d - 1) * (h * h + h) + h + 1


def n_steps(c):
    return c["epochs"] * math.ceil(N_TRAIN_APPROX / c["batch_size"])


def run_timing(threads):
    si, cfgs = load_inputs()
    fds = fold_data(si)
    tgt = dict(hidden=256, depth=3, epochs=3000, batch_size=32)
    dist = sum(cfgs[k].map(lambda x, v=v: abs(math.log(x / v))) for k, v in tgt.items())
    cfg_exp = cfgs.loc[dist.idxmin()]
    cfg_ref = cfgs.loc[cfgs["config_id"] == 0].iloc[0]
    print(f"[timing] en pahalıya en yakın config: id={int(cfg_exp['config_id'])} "
          + " ".join(f"{c}={cfg_exp[c]}" for c in HP_COLS), flush=True)
    t = {}
    for name, cfg in (("ref(#0)", cfg_ref), ("pahalı", cfg_exp)):
        t0 = time.time()
        train_predict(cfg, 0, fds[0])
        t[name] = time.time() - t0
        print(f"[timing] {name}: 1 fold x 1 init = {t[name]:.1f}s", flush=True)
    # Adım süresi = a + b*parametre (küçük ağlarda sabit overhead baskın): iki ölçümden çöz.
    sp = {k: t[k] / n_steps(c) for k, c in (("ref(#0)", cfg_ref), ("pahalı", cfg_exp))}
    b_ = (sp["pahalı"] - sp["ref(#0)"]) / (n_params(cfg_exp) - n_params(cfg_ref))
    a_ = sp["ref(#0)"] - b_ * n_params(cfg_ref)
    per_cfg = np.array([n_steps(c) * (a_ + b_ * n_params(c)) for _, c in cfgs.iterrows()])
    per_run = N_FOLDS * N_SEEDS
    est_serial = per_cfg.sum() * per_run
    worst_serial = len(cfgs) * t["pahalı"] * per_run
    par = 4.0
    print(f"\nadım süresi modeli: a={a_ * 1e3:.3f} ms, b={b_ * 1e6:.4f} us/param")
    print(f"model tahmini : seri {est_serial / 3600:.2f} sa, 4 paralel {est_serial / par / 3600:.2f} sa")
    print(f"üst sınır (64 config de en pahalı kadar): seri {worst_serial / 3600:.2f} sa, 4 paralel {worst_serial / par / 3600:.2f} sa")
    print("(paralel süre, 4 süreç x 2 thread'in birbirini yavaşlatmadığı varsayımıyla; 8 çekirdek)")
    est = est_serial / par / 3600
    print(f"\nKARAR METRİĞİ (model tahmini, 4 paralel) = {est:.2f} sa; limit {BUDGET_LIMIT_H} sa")
    print("4 saati AŞIYOR -> DUR, raporla." if est > BUDGET_LIMIT_H else "4 saat altında -> arama başlatılabilir.")


# ──────────────────────────────────────────────────────────────────────────────
# Nokta-bazlı OOF: config #0 + en iyi 3 (blok 0, ıraksak olmayan)
# ──────────────────────────────────────────────────────────────────────────────
def run_predictions():
    df = aggregate()
    if df is None:
        raise RuntimeError("tamamlanmış config yok")
    d0 = df[df["seed_block"] == 0]
    if len(d0) != 64:
        raise RuntimeError(f"blok 0 tamamlanmamış: {len(d0)}/64 — arama bitmeden en iyi 3 belirlenmez")
    best3 = d0[~d0["diverged"]].sort_values("silicon_cv_r2", ascending=False).head(3)["config_id"].tolist()
    ids = [0] + [i for i in best3 if i != 0]
    parts = []
    for i in ids:
        o = pd.read_csv(os.path.join(CKPT_ROOT, "block0", f"cfg{i}_oof.csv"))
        o.insert(0, "config_id", i)
        o.insert(1, "role", "baseline" if i == 0 else f"top{best3.index(i) + 1}")
        parts.append(o)
    atomic_csv(pd.concat(parts, ignore_index=True), PRED_PATH)
    print(f"Yazıldı: {PRED_PATH} (config_id: {ids}; en iyi 3 = ıraksak olmayanlar içinde: {best3})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["noise", "timing", "search", "predictions"], required=True)
    ap.add_argument("--configs", help="örn. 0-15 veya 0-3,8")
    ap.add_argument("--seed-block", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.mode == "search":
        if not a.configs:
            ap.error("--mode search için --configs gerekli")
        run_search(parse_range(a.configs), a.seed_block, a.threads)
    elif a.mode == "noise":
        run_noise(a.threads)
    elif a.mode == "timing":
        run_timing(a.threads)
    else:
        run_predictions()


if __name__ == "__main__":
    main()
