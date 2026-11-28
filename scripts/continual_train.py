#!/usr/bin/env python3
"""
Plan adım 5 — Sıralı transfer + continual learning NN eğitimi (Si -> Steel -> Al -> Ti)
================================================================================
TEK BAŞINA çalışır: yalnız numpy / pandas / torch. xlsx, transfer_common ve
material_properties İMPORT EDİLMEZ. Girdi: payload CSV'leri (--data-dir)
  continual_splits.csv        öznitelikler + bölme (dev/test) + valid_rot
  continual_dev_labels.csv    YALNIZ dev etiketleri (point_id, depth_um)
  continual_replay_buffer.csv Si replay tamponu (64 point_id)
TEST ETİKETİ bu script'e ASLA verilmez ve okunacak hiçbir kod yolu yoktur: etiket
dosyası tek bir yerden (`load_data`) okunur ve dev dışı tek bir point_id bile
içeriyorsa script durur. Test noktalarının yalnız ÖZNİTELİKLERİ vardır (final
fazında tahmin için).

TASARIM (process_7 ön-kaydı):
  Girdi gövde [log_zeta, log_fo, log_pass] (ablasyon: [power, log scan_speed,
  pass_count]); standardizasyon o rotasyonun (final'de tüm dev'in) Si-train
  istatistikleriyle, sonraki adımlarda yeniden fit EDİLMEZ. Özellik dalı FiLM:
  p (4; ablasyon rp 7) -> gamma = 1 + Wg p, beta = Wb p, W sıfır init + L2 cezası.
  Hedef log(depth) Si-train standardize, tahmin exp (ablasyon: lineer µm).
  Mimari: Linear(3,64)-SiLU-FiLM-Dropout-Linear(64,64)-SiLU-Dropout-Linear(64,1).
  AdamW + cosine (epoch başı), sabit epoch (early stopping YOK), grad clip 1.0
  (model başına global norm), Huber delta=1, 10 seed ensemble (ortalama log
  tahmin; seed std kaydedilir), ıraksama bayrağı: valid R2 < -1.
  Kollar: A0 sıfırdan (yalnız M_t) | A1 tam fine-tune | A2 gövde donuk, FiLM+head |
  A3 gövde donuk, FiLM + bottleneck adapter (64-8-64, sıfır init) + head |
  A4 tam FT + replay + L2-SP | A5 joint üst sınır (sıfırdan, görülen tüm dev) |
  A6 A1 + EWC.
  K=10 seed TEK SEFERDE `torch.baddbmm` ile eğitilir (transfer_mtnn_vectorized.py
  deseni): her parametrenin başında model ekseni K; modeller birbirini etkilemez
  (toplam kayıp = Σ_k kayıp_k, AdamW elementwise, kırpma model başına).

FAZLAR
  --phase smoke   1 config/kol, 2 seed, 50 epoch, 3 rotasyon, CPU, deterministik.
                  Çıktı smoke/smoke_valid_metrics.csv (CPU/GPU eşdeğerlik referansı).
  --phase select  tüm kollar x config x 3 rotasyon x 10 seed -> select/ altında
                  valid_metrics.csv (+ valid_metrics_seed.csv: seed başına valid R2;
                  valid_metrics.n_seed_diverged = R2 < -1 olan seed sayısı, YALNIZ bilgi),
                  selected_config.json (arms + A_sel), train_log.csv, env.json,
                  OUT_MANIFEST.sha256. ckpt/ ile (arm, adım) bazında devam edilir.
                  --dry-run: 1 config, 1 rotasyon, 2 seed, 20 epoch (uçtan uca kontrol).
  --phase final --selection selected_config.json
                  seçilen config'lerle dev'in TAMAMIYLA yeniden eğitir; her adım
                  sonrası TÜM malzemelerin test noktaları için tahmin ->
                  final/predictions_final.csv (point_id, arm, step, seed_mean_pred,
                  seed_std) + final/predictions_final_seed.csv (uzun format: point_id,
                  arm, step, seed, pred_um; C4 ıraksama seed düzeyinde). METRİK YOK.
                  Tüm kollar koşulur; env.json'a A_sel kaydedilir.

SEÇİM: yeni malzemede 3 rotasyon ortalaması valid R2 maksimum; kısıt: her eski
malzemede (Si dahil) kendi adımındaki valid R2'ye göre düşüş <= 0.05 (A1-A4, A6).
Sıralı zincir: her adımın seçilen modeli (rotasyon başına ayrı) sonraki adımın
başlangıcıdır.
A_sel (TEK KOL ZİNCİRİ): adaylar A1-A4 (A0 taban, A5 tavan, A6 betimleyici: aday değil).
Skor = Steel (adım 1) ve Al (adım 2) valid R2'lerinin ortalaması; yalnız iki adımda da
constraint_ok olanlar arasından maksimum; hiçbiri sağlamıyorsa iki adımdaki maksimum
eski-malzeme düşüşü en küçük olan (A_sel.constraint_ok=false). Steel/Al adımında kol-içi
seçilen kaydı ıraksamış (diverged) kol aday olamaz (kısıt filtresinden önce); hepsi ıraksadıysa
A_sel = {arm: null, reason} ve final fazı SystemExit verir. Eşitlik (|fark| < 1e-12):
sıra A1, A2, A3, A4. Ti (adım 3) seçime katılmaz.

Import yan etkisizdir (dosya okumaz). CLI: `python continual_train.py --help`.
"""

import os

# Determinizm: cuBLAS ayarı torch'tan ÖNCE ortamda olmalı.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# ──────────────────────────────────────────────────────────────────────────────
# Sabitler
# ──────────────────────────────────────────────────────────────────────────────
MATERIALS = ["Silicon Wafer", "Stainless Steel", "Aluminium", "Titanium"]
MAT_SHORT = ["Si", "Steel", "Al", "Ti"]
ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
CONSTRAINED_ARMS = ["A1", "A2", "A3", "A4", "A6"]   # unutma kısıtı uygulanan kollar
HIDDEN = 64
ADAPTER_DIM = 8
BATCH = 64                 # Si (ve A5 havuzu) mini-batch; küçük malzemeler full-batch
HUBER_DELTA = 1.0
CLIP_NORM = 1.0
FILM_L2 = 1e-2             # FiLM W (Wg, Wb) için kayıp ağırlığı: FILM_L2 * Σ W²
N_SEEDS = 10
N_ROT = 3
DIVERGE_R2 = -1.0
MAX_DROP = 0.05            # eski malzemede izin verilen valid R2 düşüşü
MEASUREMENT_TOLERANCE_UM = 0.8
A_SEL_CANDIDATES = ["A1", "A2", "A3", "A4"]
A_SEL_TOL = 1e-12

FEATS_MAIN = ["log_zeta", "log_fo", "log_pass"]
FEATS_ABL = ["power", "log_scan_speed", "pass_count"]
P_MAIN = ["p_A", "p_Hv", "p_alpha", "p_Tm"]
P_ABL = ["rp_A", "rp_k", "rp_Cp", "rp_rho", "rp_Tm_C", "rp_Lf", "rp_alpha"]

SPLITS_FILE = "continual_splits.csv"
DEV_LABELS_FILE = "continual_dev_labels.csv"
REPLAY_FILE = "continual_replay_buffer.csv"

BODY = ("W1", "b1", "W2", "b2")
FILM = ("Wg", "Wb")
HEAD = ("W3", "b3")
ADAPT = ("Wd", "bd", "Wu", "bu")
ALL_TRAIN = BODY + FILM + HEAD
ARM_NAMES = {"A0": ALL_TRAIN, "A1": ALL_TRAIN, "A2": FILM + HEAD, "A3": FILM + ADAPT + HEAD,
             "A4": ALL_TRAIN, "A5": ALL_TRAIN, "A6": ALL_TRAIN}

# Varsayılan ızgara (scripts/continual_grid.json ile aynı; test eşitliği doğrular).
# Si ön-eğitimi: plan 1000-1500 epoch dedi, 1500 seçildi. ewc ızgarası ön-kayıtta
# yok: Fisher ortalaması 1'e normalize olduğundan alpha ile aynı ölçek {1e-3, 1e-2}.
DEFAULT_GRID = {
    "pretrain": {"hidden": 64, "depth": 2, "lr": 1e-3, "epochs": 1500,
                 "dropout": [0.1, 0.2], "wd": [1e-2, 5e-2]},
    "finetune": {"lr": [3e-4, 1e-3], "epochs": [300, 1000],
                 "lam_rep": [0.5, 2.0], "alpha": [1e-3, 1e-2], "ewc": [1e-3, 1e-2]},
}


# ──────────────────────────────────────────────────────────────────────────────
# Genel yardımcılar
# ──────────────────────────────────────────────────────────────────────────────
def setup_determinism(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda istendi ama CUDA yok")
    return torch.device(name)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def seed_for(rot, step):
    """(rotasyon, adım) -> tamsayı tohum. Tüm kollar/config'ler aynı tohumu paylaşır
    (eşleşik karşılaştırma). rot=-1: final."""
    return 10007 * (rot + 2) + 101 * step + 7


def metrics(y_true, y_pred):
    """transfer_common.metrics (r2, rmse, mae) ile AYNI formül: pooled R2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {"r2": float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.abs(err).mean())}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def cfg_id(cfg):
    return "_".join(f"{k}{v:g}" for k, v in cfg.items())


# ──────────────────────────────────────────────────────────────────────────────
# Izgara
# ──────────────────────────────────────────────────────────────────────────────
def load_grid(path):
    """path=None -> DEFAULT_GRID; yol verilmiş ama dosya yoksa FileNotFoundError."""
    if path is None:
        return json.loads(json.dumps(DEFAULT_GRID))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ızgara dosyası yok: {path}")
    with open(path) as f:
        g = json.load(f)
    assert g["pretrain"]["hidden"] == HIDDEN and g["pretrain"]["depth"] == 2, \
        "mimari sabit: hidden 64, depth 2"
    return g


def pretrain_configs(grid):
    p = grid["pretrain"]
    return [{"dropout": d, "wd": w, "lr": p["lr"], "epochs": p["epochs"]}
            for d, w in itertools.product(p["dropout"], p["wd"])]


def arm_configs(arm, grid):
    f, p = grid["finetune"], grid["pretrain"]
    if arm == "A5":   # joint üst sınır: Si ön-eğitimi ile aynı sabit tarif (ızgara yok)
        return [{"lr": p["lr"], "epochs": p["epochs"]}]
    names = {"A4": ["lr", "epochs", "lam_rep", "alpha"], "A6": ["lr", "epochs", "ewc"]}.get(
        arm, ["lr", "epochs"])
    return [dict(zip(names, vals)) for vals in itertools.product(*(f[n] for n in names))]


# ──────────────────────────────────────────────────────────────────────────────
# Veri (test etiketi YOK)
# ──────────────────────────────────────────────────────────────────────────────
def load_data(data_dir):
    """-> (df, replay_ids). df: tüm noktalar; depth_um YALNIZ dev'de dolu, test'te NaN.
    Etiket dosyası dev dışı bir point_id içeriyorsa ya da bir dev noktasının etiketi
    eksikse ValueError."""
    sp = pd.read_csv(os.path.join(data_dir, SPLITS_FILE))
    lab = pd.read_csv(os.path.join(data_dir, DEV_LABELS_FILE))
    rep = pd.read_csv(os.path.join(data_dir, REPLAY_FILE))
    if not set(sp["split"]) <= {"dev", "test"}:
        raise ValueError("split sütunu yalnız dev/test olabilir")
    dev_ids = set(sp.loc[sp["split"] == "dev", "point_id"])
    extra = set(lab["point_id"]) - dev_ids
    if extra:
        raise ValueError(f"etiket dosyası dev dışı {len(extra)} nokta içeriyor (örn. {sorted(extra)[:3]})")
    missing = dev_ids - set(lab["point_id"])
    if missing:
        raise ValueError(f"{len(missing)} dev noktasının etiketi yok")
    if lab["point_id"].duplicated().any():
        raise ValueError("etiket dosyasında yinelenen point_id")
    sp["depth_um"] = sp["point_id"].map(dict(zip(lab["point_id"], lab["depth_um"])))
    assert sp.loc[sp["split"] == "test", "depth_um"].isna().all()
    sp["mat"] = sp["material"].map({m: i for i, m in enumerate(MATERIALS)})
    assert sp["mat"].notna().all(), "bilinmeyen malzeme"
    sp["mat"] = sp["mat"].astype(int)
    sp["valid_rot"] = sp["valid_rot"].fillna(-1).astype(int)   # test: -1
    sp["log_scan_speed"] = np.log(sp["scan_speed"].astype(float))
    replay_ids = list(rep["point_id"])
    si_dev = set(sp.loc[(sp["mat"] == 0) & (sp["split"] == "dev"), "point_id"])
    if not set(replay_ids) <= si_dev:
        raise ValueError("replay tamponu Si dev dışı nokta içeriyor")
    return sp, replay_ids


class Fold:
    """Bir rotasyon (rot=0..2: train = dev & valid_rot != rot, valid = dev & valid_rot == rot)
    ya da final (rot=-1: train = tüm dev, valid yok, test öznitelikleri var).
    Standardizasyon Si-train ile fit edilir, bir kez."""

    def __init__(self, df, replay_ids, rot, ablation, device, target="log"):
        self.rot, self.ablation, self.device = rot, ablation, device
        self.log_target = (not ablation) and target == "log"   # ablasyon zaten lineer
        self.clip_neg = (not ablation) and target == "linear"  # --target linear: tahmin 0'da kırpılır
        feats, pcols = (FEATS_ABL, P_ABL) if ablation else (FEATS_MAIN, P_MAIN)
        self.dp = len(pcols)
        dev = df[df["split"] == "dev"]
        if rot >= 0:
            train, valid = dev[dev["valid_rot"] != rot], dev[dev["valid_rot"] == rot]
        else:
            train, valid = dev, dev.iloc[0:0]
        si = train[train["mat"] == 0]
        self.x_mean = si[feats].to_numpy(float).mean(0)
        sd = si[feats].to_numpy(float).std(0)
        self.x_std = np.where(sd > 0, sd, 1.0)
        y_si = si["depth_um"].to_numpy(float)
        y_si = np.log(y_si) if self.log_target else y_si
        self.y_mean, self.y_std = float(y_si.mean()), float(y_si.std()) or 1.0
        rset = set(replay_ids)

        def pack(rows, with_y=True):
            d = {"n": len(rows), "ids": rows["point_id"].tolist(),
                 "X": self._t((rows[feats].to_numpy(float) - self.x_mean) / self.x_std),
                 "P": self._t(rows[pcols].to_numpy(float)),
                 "in_replay": rows["point_id"].isin(rset).to_numpy()}
            if with_y:
                y = rows["depth_um"].to_numpy(float)
                d["y_um"] = y
                d["Y"] = self._t(((np.log(y) if self.log_target else y) - self.y_mean) / self.y_std)
            return d

        self.train = [pack(train[train["mat"] == m]) for m in range(4)]
        self.valid = [pack(valid[valid["mat"] == m]) for m in range(4)]
        # Test öznitelikleri YALNIZ final'de ve etiketsiz (with_y=False) kurulur.
        self.test = ([pack(df[(df["split"] == "test") & (df["mat"] == m)], with_y=False)
                      for m in range(4)] if rot < 0 else None)

    def _t(self, a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=self.device)


def cat_sets(sets):
    """[(X, P, Y), ...] -> tek (X, P, Y)."""
    return tuple(torch.cat([s[i] for s in sets]) for i in range(3))


def triple(d):
    return d["X"], d["P"], d["Y"]


# ──────────────────────────────────────────────────────────────────────────────
# Model: K-eksenli parametreler, forward, eğitim
# ──────────────────────────────────────────────────────────────────────────────
def init_params(K, dp, gen, device):
    """PyTorch varsayılan Linear init (U(±1/sqrt(fan_in))); FiLM W ve adapter çıkışı SIFIR."""
    def unif(shape, fan_in):
        return (torch.rand(shape, generator=gen, device=device) * 2 - 1) / math.sqrt(fan_in)

    def zeros(*shape):
        return torch.zeros(*shape, device=device)

    H, A = HIDDEN, ADAPTER_DIM
    return {"W1": unif((K, 3, H), 3), "b1": unif((K, 1, H), 3),
            "Wg": zeros(K, dp, H), "Wb": zeros(K, dp, H),
            "W2": unif((K, H, H), H), "b2": unif((K, 1, H), H),
            "Wd": unif((K, H, A), H), "bd": unif((K, 1, A), H),
            "Wu": zeros(K, A, H), "bu": zeros(K, 1, H),
            "W3": unif((K, H, 1), H), "b3": unif((K, 1, 1), H)}


def clone_params(params):
    return {k: v.detach().clone() for k, v in params.items()}


class Rng:
    """Tek cihaz generator'ı: perm ve dropout maskeleri K modelde bağımsız. `aux`
    akışı yalnız replay maskeleri içindir (A4'te replay kapalıyken ana akış A1 ile
    birebir aynı kalsın diye)."""

    def __init__(self, device, seed):
        self.device = device
        self.main = torch.Generator(device=device)
        self.main.manual_seed(int(seed))
        self.aux = torch.Generator(device=device)
        self.aux.manual_seed(int(seed) + 1)

    def perms(self, K, L):
        return torch.rand(K, L, generator=self.main, device=self.device).argsort(dim=1)

    def masks(self, K, rows, p, aux=False):
        g = self.aux if aux else self.main
        keep = torch.rand(2, K, rows, HIDDEN, generator=g, device=self.device) >= p
        m = keep.float() / (1.0 - p)
        return m[0], m[1]


def forward(params, x, p, masks=None, film=True, adapter=False):
    """x: (K,R,3); p: (R,dp) ya da (K,R,dp); masks: None (eval) ya da (m1, m2).
    Dönüş (K,R) ölçekli (standardize) tahmin."""
    K = x.shape[0]
    h = F.silu(torch.baddbmm(params["b1"], x, params["W1"]))
    if film:
        pk = p.expand(K, -1, -1) if p.dim() == 2 else p
        h = (1.0 + torch.bmm(pk, params["Wg"])) * h + torch.bmm(pk, params["Wb"])
    if masks is not None:
        h = h * masks[0]
    h = F.silu(torch.baddbmm(params["b2"], h, params["W2"]))
    if adapter:
        z = F.silu(torch.baddbmm(params["bd"], h, params["Wd"]))
        h = h + torch.baddbmm(params["bu"], z, params["Wu"])
    if masks is not None:
        h = h * masks[1]
    return torch.baddbmm(params["b3"], h, params["W3"]).squeeze(-1)


@torch.no_grad()
def predict_std(params, X, P, adapter=False):
    """(n,3),(n,dp) -> (K,n) numpy, standardize uzay, dropout kapalı."""
    K = params["W1"].shape[0]
    return forward(params, X.expand(K, -1, -1), P, None, adapter=adapter).cpu().numpy()


def _per_model_sq(tensors):
    return sum((t ** 2).sum(dim=tuple(range(1, t.dim()))) for t in tensors)


def point_loss(pred, y, loss="huber", reduction="none"):
    """Kayıp seçimi: huber (δ=HUBER_DELTA, standardize hedef uzayında) ya da mse."""
    if loss == "mse":
        return F.mse_loss(pred, y, reduction=reduction)
    return F.huber_loss(pred, y, reduction=reduction, delta=HUBER_DELTA)


def train_models(params, names, new, rng, *, epochs, lr, wd, dropout, adapter=False, loss_kind="huber",
                 batch=None, replay=None, lam_rep=0.0, anchor=None, alpha=0.0,
                 ewc=None, ewc_lam=0.0, log=None, log_every=0):
    """K modeli birlikte eğitir (params YERİNDE güncellenir). Eğitilen parametreler
    `names`; diğerleri donuk (optimizer'da yok, requires_grad=False).

    new=(X,P,Y): ana veri. batch=None -> full-batch; sayı -> her epoch model başına
    permütasyon + batch'lik parçalar. Model başına kayıp =
        mean Huber(new) + FILM_L2 * Σ(Wg²+Wb²)
        + lam_rep * mean Huber(replay)            (replay=(X,P,Y) verilmişse)
        + alpha * Σ_gövde (θ − anchor)²            (anchor: gövde başlangıç kopyası)
        + ewc_lam * Σ F ⊙ (θ − θ*)²                (ewc=(fisher, theta_star))
    Replay full-batch ve her adıma bütünüyle girdiği için λ_rep epoch bazında etkin
    ağırlıktır (process_4 λ hatası: parça sayısıyla çarpılmaz).
    log: liste; log_every epoch'ta bir {epoch, loss, grad_norm, lr, epoch_grad_ratio} eklenir.
    epoch_grad_ratio = ‖λ_rep ∇L_rep‖ / ‖∇L_new‖ (model başına, K ortalaması)."""
    for k, v in params.items():
        v.requires_grad_(k in names)
    tr = [params[n] for n in names]
    K = params["W1"].shape[0]
    X, P, Y = new
    N = X.shape[0]
    opt = torch.optim.AdamW(tr, lr=lr, weight_decay=wd, fused=(X.device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mini = batch is not None and N > batch
    use_film = any(n in names for n in FILM)
    for epoch in range(epochs):
        log_now = log is not None and log_every > 0 and (epoch % log_every == 0 or epoch == epochs - 1)
        perm = rng.perms(K, N) if mini else None
        starts = range(0, N, batch) if mini else [0]
        ep_loss, ep_gn, ep_ratio, n_chunk = 0.0, 0.0, 0.0, 0
        for i in starts:
            if mini:
                idx = perm[:, i:i + batch]
                x, p, y = X[idx], P[idx], Y[idx]
            else:
                x, p, y = X.expand(K, -1, -1), P, Y.expand(K, -1)
            opt.zero_grad(set_to_none=True)
            masks = rng.masks(K, x.shape[1], dropout)
            l_new = point_loss(forward(params, x, p, masks, adapter=adapter), y, loss_kind).mean(1)
            loss = l_new
            if use_film:
                loss = loss + FILM_L2 * _per_model_sq([params["Wg"], params["Wb"]])
            l_rep = None
            if replay is not None:
                Xr, Pr, Yr = replay
                mr = rng.masks(K, Xr.shape[0], dropout, aux=True)
                l_rep = lam_rep * point_loss(
                    forward(params, Xr.expand(K, -1, -1), Pr, mr, adapter=adapter),
                    Yr.expand(K, -1), loss_kind).mean(1)
                loss = loss + l_rep
            if anchor is not None:
                loss = loss + alpha * _per_model_sq([params[n] - anchor[n] for n in BODY])
            if ewc is not None:
                fisher, star = ewc
                loss = loss + ewc_lam * sum(
                    (fisher[n] * (params[n] - star[n]) ** 2).sum(dim=(1, 2)) for n in names)
            if log_now and l_rep is not None:
                g_new = torch.autograd.grad(l_new.sum(), tr, retain_graph=True, allow_unused=True)
                g_rep = torch.autograd.grad(l_rep.sum(), tr, retain_graph=True, allow_unused=True)
                n_new = _per_model_sq([g for g in g_new if g is not None]).sqrt()
                n_rep = _per_model_sq([g for g in g_rep if g is not None]).sqrt()
                ep_ratio += (n_rep / (n_new + 1e-12)).mean().item()
            loss.sum().backward()
            norms = _per_model_sq([t.grad for t in tr]).sqrt()
            coef = (CLIP_NORM / (norms + 1e-6)).clamp(max=1.0)
            for t in tr:
                t.grad.mul_(coef.view(K, *([1] * (t.dim() - 1))))
            opt.step()
            if log_now:
                ep_loss += l_new.detach().mean().item()
                ep_gn += norms.mean().item()
            n_chunk += 1
        if log_now:
            log.append({"epoch": epoch, "loss": ep_loss / n_chunk, "grad_norm": ep_gn / n_chunk,
                        "lr": sched.get_last_lr()[0],
                        "epoch_grad_ratio": ep_ratio / n_chunk if replay is not None else float("nan")})
        sched.step()
    for v in params.values():
        v.requires_grad_(False)
    return params


def compute_fisher(params, names, data, loss_kind="huber"):
    """Diyagonal Fisher (örnek başına Huber gradyanının karesi, eval modu). Her modelin
    Fisher'ı ortalaması 1 olacak şekilde normalize edilir (ewc ızgarası alpha ile aynı ölçek)."""
    X, P, Y = data
    K = params["W1"].shape[0]
    leaf = {k: v.detach().clone() for k, v in params.items()}
    tr = [leaf[n].requires_grad_(True) for n in names]
    acc = [torch.zeros_like(t) for t in tr]
    for i in range(X.shape[0]):
        pred = forward(leaf, X[i:i + 1].expand(K, -1, -1), P[i:i + 1], None)
        loss = point_loss(pred, Y[i:i + 1].expand(K, -1), loss_kind, reduction="sum")
        for a, g in zip(acc, torch.autograd.grad(loss, tr, allow_unused=False)):
            a += g ** 2
    n_el = sum(t[0].numel() for t in acc)
    mean = _per_model_sq([a.sqrt() for a in acc]) / n_el   # = Σ a / n_el (a >= 0)
    return {n: a / (mean.view(K, 1, 1) + 1e-30) for n, a in zip(names, acc)}


# ──────────────────────────────────────────────────────────────────────────────
# Kol mantığı
# ──────────────────────────────────────────────────────────────────────────────
def fit_arm(arm, cfg, base, fold, step, init, seed, device, K, log=None, log_every=0, fisher=None,
            loss_kind="huber"):
    """Bir kolun bir adımını K seed için eğitir. init: önceki adımın zincir parametreleri
    (A0/A5'te kullanılmaz: sıfırdan). Dönüş: params. `base`: {dropout, wd} (Si seçimi)."""
    rng = Rng(device, seed)
    from_scratch = arm in ("A0", "A5")
    params = init_params(K, fold.dp, rng.main, device) if from_scratch else clone_params(init)
    kw = dict(epochs=cfg["epochs"], lr=cfg["lr"], wd=base["wd"], dropout=base["dropout"],
              adapter=(arm == "A3"), log=log, log_every=log_every, loss_kind=loss_kind)
    tr = triple(fold.train[step])
    if arm == "A5":
        new = cat_sets([triple(fold.train[m]) for m in range(step + 1)])
        return train_models(params, ARM_NAMES[arm], new, rng, batch=BATCH, **kw)
    if arm == "A4":
        si = fold.train[0]
        keep = torch.tensor(si["in_replay"], device=device)
        sets = [(si["X"][keep], si["P"][keep], si["Y"][keep])]
        sets += [triple(fold.train[m]) for m in range(1, step)]
        anchor = {n: params[n].detach().clone() for n in BODY}
        return train_models(params, ARM_NAMES[arm], tr, rng, replay=cat_sets(sets),
                            lam_rep=cfg["lam_rep"], anchor=anchor, alpha=cfg["alpha"], **kw)
    if arm == "A6":
        star = {n: params[n].detach().clone() for n in ARM_NAMES[arm]}
        return train_models(params, ARM_NAMES[arm], tr, rng, ewc=(fisher, star),
                            ewc_lam=cfg["ewc"], **kw)
    return train_models(params, ARM_NAMES[arm], tr, rng, **kw)   # A0, A1, A2, A3


def fit_pretrain(cfg, fold, seed, device, K, log=None, log_every=0, loss_kind="huber"):
    rng = Rng(device, seed)
    params = init_params(K, fold.dp, rng.main, device)
    return train_models(params, ALL_TRAIN, triple(fold.train[0]), rng, epochs=cfg["epochs"],
                        lr=cfg["lr"], wd=cfg["wd"], dropout=cfg["dropout"], batch=BATCH,
                        log=log, log_every=log_every, loss_kind=loss_kind)


def fisher_data(fold, step):
    return cat_sets([triple(fold.train[m]) for m in range(step)])


def to_um(pred_std, fold):
    """(K,n) standardize -> (K,n) µm (log hedefte exp: daima > 0)."""
    z = pred_std.astype(np.float64) * fold.y_std + fold.y_mean
    with np.errstate(over="ignore"):
        return np.exp(z) if fold.log_target else np.maximum(z, 0.0) if fold.clip_neg else z


def ensemble(pred_std, fold):
    """Ortalama log tahmin (ablasyonda ortalama µm); dönüş (seed_mean_pred, seed_std) µm."""
    z = pred_std.astype(np.float64) * fold.y_std + fold.y_mean
    per_seed = to_um(pred_std, fold)
    with np.errstate(over="ignore"):
        mean = np.exp(z.mean(0)) if fold.log_target else np.maximum(z.mean(0), 0.0) if fold.clip_neg else z.mean(0)
    return mean, per_seed.std(0)


def eval_valid(params, fold, step, adapter):
    """Adım `step`'e kadar görülen malzemelerin valid metrikleri: [{...}] (eval_material sırası).
    seed_r2: seed başına (ensemble değil) valid R2."""
    out = []
    for m in range(step + 1):
        v = fold.valid[m]
        pred_std = predict_std(params, v["X"], v["P"], adapter)
        mean, sd = ensemble(pred_std, fold)
        seed_r2 = [metrics(v["y_um"], p)["r2"] for p in to_um(pred_std, fold)]
        neg = int(fold.clip_neg) and int(
            ((pred_std.astype(np.float64) * fold.y_std + fold.y_mean).mean(0) < 0).sum())
        out.append({"eval_material": MAT_SHORT[m], "m": m, "n": v["n"], **metrics(v["y_um"], mean),
                    "neg_clipped": neg,
                    "seed_std_mean": float(np.mean(sd)), "seed_r2": seed_r2})
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Seçim
# ──────────────────────────────────────────────────────────────────────────────
def is_diverged(r2):
    return (not math.isfinite(r2)) or r2 < DIVERGE_R2


def choose(cands, own, arm, step, rots):
    """cands: [{cfg, cid, r2: {rot: {m: r2}}}]; own: {m: {rot: r2}} (eski malzemelerin
    kendi adımındaki valid R2'si). Her aday için new/diverged/max_drop doldurulur ve
    seçilen aday döner (kısıtı sağlayan en yüksek new R2; yoksa en küçük max_drop).

    IRAKSAMA DIŞLAMA: herhangi bir rotasyonda YENİ malzemenin ENSEMBLE valid R2'si
    < DIVERGE_R2 (ya da sonlu değil) olan aday (c["diverged"]) kısıt sağlasa bile
    seçilmez; ıraksamayan hiç aday yoksa en yüksek new R2'li (sonlu) aday döner.
    Seed düzeyindeki ıraksama (n_seed_diverged) seçimi ETKİLEMEZ, yalnız raporlanır."""
    for c in cands:
        news = [c["r2"][r][step] for r in rots]
        c["new_r2"] = float(np.mean(news))
        c["diverged"] = any(is_diverged(x) for x in news)
        drops = {m: float(np.mean([own[m][r] for r in rots]) - np.mean([c["r2"][r][m] for r in rots]))
                 for m in range(step)}
        c["drops"] = drops
        c["max_drop"] = max(drops.values()) if drops else 0.0
        c["constraint_ok"] = arm not in CONSTRAINED_ARMS or c["max_drop"] <= MAX_DROP
    ok = [c for c in cands if not c["diverged"] and c["constraint_ok"]]
    if ok:
        best = max(ok, key=lambda c: c["new_r2"])   # eşitlikte ilk (max ilkini döner)
    else:
        live = [c for c in cands if not c["diverged"]]
        pool = live if live else cands
        best = min(pool, key=lambda c: (c["max_drop"], -c["new_r2"])) if live else \
            max(pool, key=lambda c: (c["new_r2"] if math.isfinite(c["new_r2"]) else -1e18))
    best["selected"] = True
    return best


def select_a_sel(arms):
    """A_sel (tek kol zinciri) kuralı. arms: {arm: {step: rec}} (step int ya da str; rec
    run_select_arm kaydı). Dönüş {"arm","constraint_ok","score","candidates":{arm:
    {score, constraint_ok, max_drop, diverged}}}. Kural modül docstring'inde.
    IRAKSAMA: Steel (adım 1) ya da Al (adım 2) için kol-içi seçilen kaydı diverged olan kol
    kısıt filtresinden ÖNCE dışlanır. Tüm adaylar ıraksadıysa A_sel tanımsızdır:
    {"arm": None, "reason": "tüm adaylar ıraksadı", ...} döner (final fazı SystemExit verir).
    Skor: None/sonlu olmayan valid R2 -1e18'e eşlenir."""
    def rec(a, s):
        r = arms[a]
        return r[s] if s in r else r[str(s)]

    def r2(x):
        return float(x) if x is not None and math.isfinite(x) else -1e18

    cands = {}
    for a in A_SEL_CANDIDATES:
        r1, r2_ = rec(a, 1), rec(a, 2)
        cands[a] = {"score": float(np.mean([r2(r1["valid_r2_mean"]), r2(r2_["valid_r2_mean"])])),
                    "constraint_ok": bool(r1["constraint_ok"] and r2_["constraint_ok"]),
                    "max_drop": float(max(r1["max_old_drop"], r2_["max_old_drop"])),
                    "diverged": bool(r1["diverged"] or r2_["diverged"])}

    live = [a for a in A_SEL_CANDIDATES if not cands[a]["diverged"]]
    if not live:
        return {"arm": None, "reason": "tüm adaylar ıraksadı", "constraint_ok": False,
                "score": None, "candidates": cands}

    def pick(pool, key, sign):
        best = None
        for a in A_SEL_CANDIDATES:           # eşitlikte (|fark| < tol) sıradaki ilk kalır
            if a in pool and (best is None or sign * (key(a) - key(best)) > A_SEL_TOL):
                best = a
        return best

    ok = [a for a in live if cands[a]["constraint_ok"]]
    if ok:
        arm = pick(ok, lambda a: cands[a]["score"], +1)
    else:
        arm = pick(live, lambda a: cands[a]["max_drop"], -1)
    return {"arm": arm, "constraint_ok": bool(ok), "score": cands[arm]["score"], "candidates": cands}


# ──────────────────────────────────────────────────────────────────────────────
# Çalıştırma bağlamı
# ──────────────────────────────────────────────────────────────────────────────
class Ctx:
    def __init__(self, df, replay_ids, grid, device, out_dir, *, ablation=False, K=N_SEEDS,
                 rots=(0, 1, 2), epochs_override=None, first_cfg_only=False, resume=True,
                 inputs_sha=None, selection_sha=None, verbose=True, target="log", loss="huber"):
        self.df, self.replay_ids, self.device = df, replay_ids, device
        self.ablation, self.K, self.rots = ablation, K, list(rots)
        self.target, self.loss = target, loss
        self.epochs_override, self.first_cfg_only = epochs_override, first_cfg_only
        self.out_dir, self.resume, self.verbose = out_dir, resume, verbose
        self.inputs_sha = inputs_sha or {}
        self.selection_sha = selection_sha
        self.grid = grid
        self._folds = {}
        self.t0 = time.time()
        self.script_sha = sha256_file(os.path.abspath(__file__))
        # final'de selection_sha (seçim dosyası) da girer: seçim değişirse eski ckpt yüklenmez.
        self.fp = hashlib.sha256(json.dumps(_jsonable({
            "grid": grid, "ablation": ablation, "K": K, "rots": self.rots,
            "ep": epochs_override, "first": first_cfg_only, "inputs": self.inputs_sha,
            "dev": str(device.type), "script": self.script_sha, "torch": torch.__version__,
            "selection": selection_sha,
            # yalnız varsayılan dışında parmak izine girer (varsayılan ckpt'ler geçerli kalır)
            **({"target": target} if target != "log" else {}),
            **({"loss": loss} if loss != "huber" else {})}), sort_keys=True).encode()).hexdigest()[:16]

    def say(self, *a):
        if self.verbose:
            print(f"[{time.time() - self.t0:7.1f}s]", *a, flush=True)

    def fold(self, rot):
        if rot not in self._folds:
            self._folds[rot] = Fold(self.df, self.replay_ids, rot, self.ablation, self.device, self.target)
        return self._folds[rot]

    def log_every(self, epochs):
        return max(1, epochs // 20)

    def apply(self, cfgs):
        out = [dict(c) for c in cfgs]
        if self.first_cfg_only:
            out = out[:1]
        if self.epochs_override:
            for c in out:
                c["epochs"] = self.epochs_override
        return out

    # --- ckpt ---
    def _ck(self, name):
        return os.path.join(self.out_dir, "ckpt", name + ".pt")

    def load_ck(self, name):
        p = self._ck(name)
        if not (self.resume and os.path.exists(p)):
            return None
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if obj["fp"] != self.fp:
            raise SystemExit(f"ckpt parmak izi uyuşmuyor ({p}); ayarlar/veri değişti — "
                             f"{os.path.join(self.out_dir, 'ckpt')} dizinini silip yeniden başlat")
        return obj

    def save_ck(self, name, obj):
        if not self.resume:
            return
        p = self._ck(name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save({**obj, "fp": self.fp}, p + ".tmp")
        os.replace(p + ".tmp", p)

    def to_dev(self, state):
        return {r: {k: v.to(self.device) for k, v in p.items()} for r, p in state.items()}

    @staticmethod
    def to_cpu(state):
        return {r: {k: v.cpu() for k, v in p.items()} for r, p in state.items()}


def _rows(prefix, cfg_cid, rot, metr, cfg, diverged):
    return [{**prefix, "config_id": cfg_cid, "rot": rot, "eval_material": m["eval_material"],
             "n": m["n"], "r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"],
             "seed_std_mean": m["seed_std_mean"], "diverged": diverged,
             "n_seed_diverged": sum(is_diverged(x) for x in m["seed_r2"]),
             "seed_r2": m["seed_r2"],     # valid_metrics_seed.csv için (VALID_COLS'ta yok)
             "config": json.dumps(cfg, sort_keys=True)} for m in metr]


def run_pretrain(ctx):
    """Si ön-eğitimi: dropout x wd ızgarası, Si valid ile seçim. -> dict(base, state, own, rows, log, rec)."""
    ck = ctx.load_ck("pre")
    if ck is not None:
        ctx.say("Si ön-eğitimi ckpt'den yüklendi")
        return {**ck, "state": ctx.to_dev(ck["state"])}
    cfgs = ctx.apply(pretrain_configs(ctx.grid))
    cands, rows, logs, states = [], [], [], {}
    for cfg in cfgs:
        cid, r2 = cfg_id(cfg), {}
        for rot in ctx.rots:
            fold, lg = ctx.fold(rot), []
            params = fit_pretrain(cfg, fold, seed_for(rot, 0), ctx.device, ctx.K, lg,
                                  ctx.log_every(cfg["epochs"]), loss_kind=ctx.loss)
            met = eval_valid(params, fold, 0, False)
            r2[rot] = {0: met[0]["r2"]}
            rows += _rows({"arm": "pre", "step": 0}, cid, rot, met, cfg, is_diverged(met[0]["r2"]))
            logs += [{"arm": "pre", "step": 0, "config_id": cid, "rot": rot, **l} for l in lg]
            states[(cid, rot)] = params
        cands.append({"cfg": cfg, "cid": cid, "r2": r2})
        ctx.say(f"Si ön-eğitim {cid}: valid R2 = {np.mean([r2[r][0] for r in ctx.rots]):.4f}")
    best = choose(cands, {}, "pre", 0, ctx.rots)
    state = {r: states[(best["cid"], r)] for r in ctx.rots}
    own = {0: {r: best["r2"][r][0] for r in ctx.rots}}
    rec = {"config": best["cfg"], "config_id": best["cid"], "valid_r2_mean": best["new_r2"],
           "diverged": best["diverged"]}
    out = {"base": dict(best["cfg"]), "state": state, "own": own, "rows": rows, "log": logs, "rec": rec}
    ctx.save_ck("pre", {**out, "state": ctx.to_cpu(state)})
    ctx.say(f"Si seçilen: {best['cid']} (R2 {best['new_r2']:.4f})")
    return out


def run_select_arm(ctx, arm, pre):
    """Bir kolun 3 adımı (Steel, Al, Ti): config ızgarası x rotasyon, seçim, zincir."""
    state = {r: clone_params(pre["state"][r]) for r in ctx.rots}
    own = {0: dict(pre["own"][0])}
    base, rows, logs, recs = pre["base"], [], [], {}
    cfgs = ctx.apply(arm_configs(arm, ctx.grid))
    for step in range(1, 4):
        name = f"{arm}_s{step}"
        ck = ctx.load_ck(name)
        if ck is not None:
            state, own[step] = ctx.to_dev(ck["state"]), ck["own_step"]
            rows, logs, recs[step] = rows + ck["rows"], logs + ck["log"], ck["rec"]
            ctx.say(f"{arm} adım {step} ckpt'den yüklendi")
            continue
        fishers = ({r: compute_fisher(state[r], ARM_NAMES[arm], fisher_data(ctx.fold(r), step),
                                           ctx.loss)
                    for r in ctx.rots} if arm == "A6" else {})
        cands, s_rows, s_logs = [], [], []
        for cfg in cfgs:
            cid, r2, outs = cfg_id(cfg), {}, {}
            for rot in ctx.rots:
                fold, lg = ctx.fold(rot), []
                params = fit_arm(arm, cfg, base, fold, step, state[rot], seed_for(rot, step),
                                 ctx.device, ctx.K, lg, ctx.log_every(cfg["epochs"]), fishers.get(rot),
                                 loss_kind=ctx.loss)
                met = eval_valid(params, fold, step, arm == "A3")
                r2[rot] = {m["m"]: m["r2"] for m in met}
                s_rows += _rows({"arm": arm, "step": step}, cid, rot, met, cfg,
                                is_diverged(met[step]["r2"]))
                s_logs += [{"arm": arm, "step": step, "config_id": cid, "rot": rot, **l} for l in lg]
                outs[rot] = params
            cands.append({"cfg": cfg, "cid": cid, "r2": r2, "params": outs})
        best = choose(cands, own, arm, step, ctx.rots)
        state = best["params"]
        own[step] = {r: best["r2"][r][step] for r in ctx.rots}
        rec = {"config": best["cfg"], "config_id": best["cid"], "valid_r2_mean": best["new_r2"],
               "max_old_drop": best["max_drop"], "drops": {MAT_SHORT[m]: d for m, d in best["drops"].items()},
               "constraint_ok": best["constraint_ok"], "diverged": best["diverged"],
               "n_candidates": len(cands), "n_diverged": sum(c["diverged"] for c in cands),
               "n_constraint_ok": sum(c["constraint_ok"] and not c["diverged"] for c in cands)}
        rows, logs, recs[step] = rows + s_rows, logs + s_logs, rec
        ctx.save_ck(name, {"state": ctx.to_cpu(state), "own_step": own[step], "rows": s_rows,
                           "log": s_logs, "rec": rec})
        flag = "" if rec["constraint_ok"] and not rec["diverged"] else "  [UYARI: kısıt/ıraksama]"
        ctx.say(f"{arm} adım {step} ({MAT_SHORT[step]}) seçilen {best['cid']}: valid R2 "
                f"{best['new_r2']:.4f}, max eski düşüş {best['max_drop']:.4f}{flag}")
    return rows, logs, recs


def run_select(ctx):
    """Tüm select fazı -> (valid_rows, log_rows, selection dict)."""
    pre = run_pretrain(ctx)
    rows, logs, arms = list(pre["rows"]), list(pre["log"]), {}
    for arm in ARMS:
        r, l, recs = run_select_arm(ctx, arm, pre)
        rows, logs, arms[arm] = rows + r, logs + l, recs
    sel = {"mode": "ablation" if ctx.ablation else "main", "n_seeds": ctx.K, "rots": ctx.rots,
           "epochs_override": ctx.epochs_override, "inputs_sha256": ctx.inputs_sha,
           "grid": ctx.grid, "pretrain": pre["rec"], "base": pre["base"], "arms": arms,
           "A_sel": select_a_sel(arms)}
    if sel["A_sel"]["arm"] is None:
        ctx.say(f"A_sel = TANIMSIZ ({sel['A_sel']['reason']})")
    else:
        ctx.say(f"A_sel = {sel['A_sel']['arm']} (skor {sel['A_sel']['score']:.4f}, "
                f"kısıt_ok={sel['A_sel']['constraint_ok']})")
    return rows, logs, sel


# ──────────────────────────────────────────────────────────────────────────────
# Final (dev'in tamamı; test tahmini, METRİK YOK)
# ──────────────────────────────────────────────────────────────────────────────
def predict_test_rows(params, fold, arm, step, adapter):
    """Satır başına özet (seed_mean_pred, seed_std) + seed_preds (K seed'in µm tahmini;
    predictions_final_seed.csv için)."""
    out = []
    for m in range(4):
        t = fold.test[m]
        pred_std = predict_std(params, t["X"], t["P"], adapter)
        mean, sd = ensemble(pred_std, fold)
        per_seed = to_um(pred_std, fold)
        out += [{"point_id": pid, "arm": arm, "step": step, "seed_mean_pred": float(a), "seed_std": float(b),
                 "seed_preds": per_seed[:, i].tolist()}
                for i, (pid, a, b) in enumerate(zip(t["ids"], mean, sd))]
    return out


def seed_long(rows):
    """predict_test_rows satırları -> uzun format DataFrame (point_id, arm, step, seed, pred_um)."""
    return pd.DataFrame([{"point_id": r["point_id"], "arm": r["arm"], "step": r["step"], "seed": k,
                          "pred_um": v} for r in rows for k, v in enumerate(r["seed_preds"])],
                        columns=FINAL_SEED_COLS)


def run_final(ctx, sel):
    """-> predict_test_rows satırları (özet + seed_preds); tüm kollar koşulur."""
    fold = ctx.fold(-1)
    base = sel["base"]
    ck = ctx.load_ck("final_pre")
    if ck is not None:
        state = ctx.to_dev({-1: ck["state"]})[-1]
        preds = ck["preds"]
    else:
        cfg = sel["pretrain"]["config"]
        state = fit_pretrain(cfg, fold, seed_for(-1, 0), ctx.device, ctx.K, loss_kind=ctx.loss)
        preds = predict_test_rows(state, fold, "pre", 0, False)
        ctx.save_ck("final_pre", {"state": ctx.to_cpu({-1: state})[-1], "preds": preds})
    ctx.say("final: Si ön-eğitimi hazır")
    all_preds = list(preds)
    pre_state = state
    for arm in ARMS:
        state = clone_params(pre_state)
        for step in range(1, 4):
            name = f"final_{arm}_s{step}"
            ck = ctx.load_ck(name)
            if ck is not None:
                state, preds = ctx.to_dev({-1: ck["state"]})[-1], ck["preds"]
            else:
                cfg = sel["arms"][arm][str(step)]["config"]
                fisher = (compute_fisher(state, ARM_NAMES[arm], fisher_data(fold, step), ctx.loss)
                          if arm == "A6" else None)
                state = fit_arm(arm, cfg, base, fold, step, state, seed_for(-1, step),
                                ctx.device, ctx.K, fisher=fisher, loss_kind=ctx.loss)
                preds = predict_test_rows(state, fold, arm, step, arm == "A3")
                ctx.save_ck(name, {"state": ctx.to_cpu({-1: state})[-1], "preds": preds})
            all_preds += preds
            ctx.say(f"final {arm} adım {step} ({MAT_SHORT[step]}) tamam")
    return all_preds


# ──────────────────────────────────────────────────────────────────────────────
# Çıktılar
# ──────────────────────────────────────────────────────────────────────────────
def env_info(ctx, extra=None):
    return _jsonable({
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
        "device": ctx.device.type,
        "cuda_device": torch.cuda.get_device_name(0) if ctx.device.type == "cuda" else None,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "dtype": str(torch.get_default_dtype()), "n_seeds": ctx.K, "rots": ctx.rots,
        "epochs_override": ctx.epochs_override, "first_cfg_only": ctx.first_cfg_only,
        "ablation": ctx.ablation, "inputs_sha256": ctx.inputs_sha, "fingerprint": ctx.fp,
        "script_sha256": ctx.script_sha, "g0_override": os.environ.get("CONTINUAL_G0_OVERRIDE") == "1",
        **(extra or {})})


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=2, sort_keys=True)
        f.write("\n")


def write_csv(path, rows_or_df, columns=None):
    df = rows_or_df if isinstance(rows_or_df, pd.DataFrame) else pd.DataFrame(rows_or_df, columns=columns)
    df.to_csv(path, index=False, float_format="%.10g")


def write_manifest(out_dir):
    names = sorted(n for n in os.listdir(out_dir)
                   if os.path.isfile(os.path.join(out_dir, n)) and n != "OUT_MANIFEST.sha256")
    with open(os.path.join(out_dir, "OUT_MANIFEST.sha256"), "w") as f:
        for n in names:
            f.write(f"{sha256_file(os.path.join(out_dir, n))}  {n}\n")


VALID_COLS = ["arm", "step", "config_id", "rot", "eval_material", "n", "r2", "rmse", "mae",
              "seed_std_mean", "diverged", "n_seed_diverged", "config"]
SEED_VALID_COLS = ["arm", "step", "config_id", "rot", "eval_material", "seed", "r2"]
FINAL_COLS = ["point_id", "arm", "step", "seed_mean_pred", "seed_std"]
FINAL_SEED_COLS = ["point_id", "arm", "step", "seed", "pred_um"]
LOG_COLS = ["arm", "step", "config_id", "rot", "epoch", "loss", "grad_norm", "lr", "epoch_grad_ratio"]


def valid_seed_long(rows):
    return [{"arm": r["arm"], "step": r["step"], "config_id": r["config_id"], "rot": r["rot"],
             "eval_material": r["eval_material"], "seed": k, "r2": v}
            for r in rows for k, v in enumerate(r["seed_r2"])]


def write_select_outputs(ctx, rows, logs, sel, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "valid_metrics.csv"), rows, VALID_COLS)
    write_csv(os.path.join(out_dir, "valid_metrics_seed.csv"), valid_seed_long(rows), SEED_VALID_COLS)
    write_csv(os.path.join(out_dir, "train_log.csv"), logs, LOG_COLS)
    write_json(os.path.join(out_dir, "selected_config.json"), sel)
    write_json(os.path.join(out_dir, "env.json"), env_info(ctx))
    write_manifest(out_dir)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def build_ctx(args, device, out_dir, **over):
    df, replay_ids = load_data(args.data_dir)
    sha = {f: sha256_file(os.path.join(args.data_dir, f)) for f in (SPLITS_FILE, DEV_LABELS_FILE, REPLAY_FILE)}
    kw = dict(ablation=args.ablation, K=args.seeds or N_SEEDS, inputs_sha=sha,
              target=args.target, loss=args.loss)
    kw.update(over)
    return Ctx(df, replay_ids, load_grid(args.grid), device, out_dir, **kw)


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--phase", choices=["smoke", "select", "final"], required=True)
    ap.add_argument("--data-dir", default="results", help="payload CSV'lerinin dizini")
    ap.add_argument("--out-dir", default="results/continual_out")
    ap.add_argument("--grid", default=os.path.join(here, "continual_grid.json"))
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    ap.add_argument("--selection", help="final: select fazının selected_config.json'u")
    ap.add_argument("--dry-run", action="store_true", help="1 config, 1 rotasyon, 2 seed, 20 epoch")
    ap.add_argument("--ablation", action="store_true",
                    help="girdi [power, log scan_speed, pass_count], p yerine 7 ham özellik, lineer µm hedef")
    ap.add_argument("--target", choices=["log", "linear"], default="log",
                    help="hedef: log (standardize log µm, exp ile geri) | linear (standardize µm, 0'da kırpılır); "
                         "--ablation'dan bağımsız (ablasyon zaten lineer)")
    ap.add_argument("--loss", choices=["huber", "mse"], default="huber",
                    help="kayıp: huber (δ=1, standardize uzayda) | mse")
    ap.add_argument("--seeds", type=int, help=f"seed sayısı (varsayılan {N_SEEDS})")
    ap.add_argument("--no-resume", action="store_true", help="ckpt kullanma/yazma")
    args = ap.parse_args(argv)

    setup_determinism(0)
    tag = "_ablation" if args.ablation else ""
    out_root = args.out_dir + tag
    resume = not args.no_resume

    if args.phase == "smoke":
        # Varsayılan (auto/cpu) CPU; Colab GPU eşdeğerlik kontrolü için --device cuda açıkça istenebilir.
        smoke_dev = torch.device("cpu") if args.device in ("auto", "cpu") else pick_device(args.device)
        ctx = build_ctx(args, smoke_dev, os.path.join(out_root, "smoke"), K=2,
                        epochs_override=50, first_cfg_only=True, resume=False)
        rows, logs, sel = run_select(ctx)
        os.makedirs(ctx.out_dir, exist_ok=True)
        write_csv(os.path.join(ctx.out_dir, "smoke_valid_metrics.csv"), rows, VALID_COLS)
        ctx.say(f"smoke tamam -> {ctx.out_dir}/smoke_valid_metrics.csv ({len(rows)} satır)")
        for arm in ARMS:
            r = sel["arms"][arm][3]
            print(f"  {arm}: Ti valid R2 {r['valid_r2_mean']:.4f}  max eski düşüş {r['max_old_drop']:.4f}")
        return

    device = pick_device(args.device)
    if args.phase == "select":
        over = dict(K=2, rots=[0], epochs_override=20, first_cfg_only=True) if args.dry_run else {}
        d = os.path.join(out_root, "dryrun") if args.dry_run else out_root
        ctx = build_ctx(args, device, d, resume=resume, **over)
        ctx.say(f"select: cihaz={device.type} seed={ctx.K} rot={ctx.rots} mod={'ablasyon' if ctx.ablation else 'ana'}")
        rows, logs, sel = run_select(ctx)
        write_select_outputs(ctx, rows, logs, sel, os.path.join(d, "select"))
        ctx.say(f"select tamam -> {os.path.join(d, 'select')}")
        return

    # final
    if not args.selection:
        raise SystemExit("--phase final için --selection selected_config.json gerekli")
    with open(args.selection) as f:
        sel = json.load(f)
    if (sel["mode"] == "ablation") != args.ablation:
        raise SystemExit("selected_config.json modu (ana/ablasyon) --ablation ile uyuşmuyor")
    over = dict(K=sel["n_seeds"] if not args.seeds else args.seeds)
    d = os.path.join(out_root, "dryrun") if args.dry_run else out_root
    if "A_sel" not in sel:
        raise SystemExit("selected_config.json'da A_sel yok (eski seçim); select fazını yeniden koş")
    if sel["A_sel"].get("arm") is None:
        raise SystemExit(f"A_sel tanımsız ({sel['A_sel'].get('reason')}); final fazı koşulmaz "
                         "(C1/C3 'değerlendirilemedi')")
    over["selection_sha"] = sha256_file(args.selection)
    ctx = build_ctx(args, device, d, resume=resume, **over)
    if ctx.inputs_sha != sel["inputs_sha256"]:
        raise SystemExit("payload CSV'leri select fazındakilerle aynı değil (sha256 farkı)")
    ctx.say(f"final: cihaz={device.type} seed={ctx.K}")
    preds = run_final(ctx, sel)
    od = os.path.join(d, "final")
    os.makedirs(od, exist_ok=True)
    write_csv(os.path.join(od, "predictions_final.csv"), pd.DataFrame(preds, columns=FINAL_COLS))
    write_csv(os.path.join(od, "predictions_final_seed.csv"), seed_long(preds))
    write_json(os.path.join(od, "env.json"), env_info(ctx, {"selection": os.path.basename(args.selection),
                                                    "selection_sha256": ctx.selection_sha,
                                                    "A_sel": sel["A_sel"]}))
    write_manifest(od)
    ctx.say(f"final tamam -> {od}/predictions_final.csv ({len(preds)} satır)")


if __name__ == "__main__":
    main()
