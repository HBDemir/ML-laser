#!/usr/bin/env python3
"""
Aşama B.2 — Vektörize (batched) multi-task NN eğitimi
================================================================================
`scripts/transfer_mtnn_model.py` ile AYNI mimari/kayıp/optimizer, ama K bağımsız
modeli TEK SEFERDE eğitir: tüm parametrelere başa bir "model ekseni" (K) eklenir
ve forward/backward `torch.baddbmm` (batched matmul) ile yapılır. Küçük model
(64-64) + küçük veri için tek gerçek GPU kazancı budur (naif GPU portu launch
overhead'inden dolayı CPU'dan yavaş çıkıyor).

Neden K model birbirini ETKİLEMEZ:
  * Toplam kayıp = Σ_k loss_k ve her model kendi parametrelerine bağlı -> her
    modelin gradyanı tam olarak kendi kaybının gradyanı.
  * AdamW tamamen elementwise (global norm / clip yok) -> K-ekseni üzerinde
    bağımsız. Cosine lr tüm modellerde aynı (epoch başına bir adım).
  * Dropout maskesi her model/satır/nöron için bağımsız örneklenir.

DÜZELTME (transfer_mtnn_model.py'den bilinçli sapma): orijinal döngüde her adıma TÜM Steel
satırları λ=4 ile eklendiği için epoch başına Steel ağırlığı λ*n_chunks (B.2'de 4*10=40) olurdu;
ön-kayıttaki λ=4 epoch bazındadır. Bu yüzden joint'te λ_adım = λ/n_chunks, n_chunks=ceil(N_si/64),
ve Silicon terimi sum/64 (sabit nominal batch; 21 satırlık son parça eşit satır ağırlığı alır).

Birebir korunan sabit config (transfer_mtnn_model.py): λ=4, δ=1, 64-64 SiLU,
dropout 0.3, AdamW lr=1e-3 wd=0.05, cosine, 1500 epoch SABİT, mini-batch 64
(her adımda Silicon'dan 64'lük parça + TÜM Steel train satırları; steel-only'de
Steel satırları parçalanır, lam=1).

Az-örnek taraması (B.2) protokolü (transfer_tabpfn_steel.py --phase fewshot ile aynı):
Silicon'un TÜM 597 noktası eğitimde; girdi/hedef ölçekleme istatistikleri Silicon
(597) üzerinden; Steel train = transfer_splits_steel_fewshot.csv'deki (n, rep)
'train' satırları; test = aynı (n, rep)'in 'test' satırları. Varyantlar:
  steelonly : yalnız Steel train, lam=1, material_id=STEEL
  joint     : Silicon + Steel birlikte (B2-a), lam=4
Çıktı tahminleri 10 BAĞIMSIZ INIT (ensemble) üzerinden ORTALANIR, sonra metrik hesaplanır.
(Not: "seed 0-9" DEĞİL — üretimde K modelin init/permütasyon/dropout'u tek bir
cihaz generator akışından çekilir; sıralı koşunun seed'lerine eşlenen tanımlı model yok.)

ADİLLİK NOTU: 44 Steel parametre kombinasyonunun tamamı Silicon ızgarasında da
bulunur; joint model Steel test noktalarının X'ini Silicon etiketiyle görür. Bu
sızıntı DEĞİL (etiket farklı bir malzemeye ait) ve LightGBM transfer ile TabPFN
joint'te de aynen böyledir; kıyas adildir.

RASTGELELİK: Üretimde (`DeviceRNG`) permütasyon/dropout/init GPU generator'ından
gelir -> sıralı koşuyla aynı SAYILARI üretmez (imkansız), istatistiksel olarak
aynı dağılım. Matematiğin (forward/backward/AdamW/cosine/batch yapısı) sıralı
kodla birebir aynı olduğu `ReplayRNG` ile kanıtlanır: sıralı koşunun global-RNG
akışı model başına bir `torch.Generator`'a kopyalanıp aynı permütasyon ve
dropout maskeleri vektörize koşuya verilir (bkz. `equivalence_test`).

Import yan etkisizdir (dosya okumaz). CLI: `python transfer_mtnn_vectorized.py --help`.
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_FEATURES = 3
EMBED_DIM = 8
HIDDEN = 64
DROPOUT = 0.3
WEIGHT_DECAY = 0.05
LR = 1e-3
EPOCHS = 1500
LAMBDA_STEEL = 4.0
HUBER_DELTA = 1.0
BATCH_SIZE = 64
SILICON_ID = 0
STEEL_ID = 1
N_SEEDS = 10
N_LIST = [40, 36, 32, 28, 24, 20, 16, 14, 12, 10, 8, 6, 4]
N_REPS = 50
MEASUREMENT_TOLERANCE_UM = 0.8


def make_features(scan_speed_arr, pass_count_arr, power_arr):
    """transfer_common.make_features ile birebir aynı."""
    return np.column_stack([np.log(scan_speed_arr), pass_count_arr, power_arr])


def metrics(y_true, y_pred, tolerance=MEASUREMENT_TOLERANCE_UM):
    """transfer_common.metrics ile birebir aynı (pooled, tolerans-düzeltilmiş)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    adj_err = np.maximum(0.0, abs_err - tolerance)
    return {
        "r2": float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(abs_err.mean()),
        "adj_r2": float(1.0 - np.sum(adj_err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "adj_rmse": float(np.sqrt(np.mean(adj_err ** 2))),
        "tol_accuracy": float((abs_err <= tolerance).mean()),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Parametreler (K-eksenli). Linear ağırlıkları (K, in, out) tutulur (baddbmm için).
# ──────────────────────────────────────────────────────────────────────────────
def init_params(K, device, generator=None):
    """PyTorch varsayılan init dağılımları: Embedding N(0,1); Linear ağırlık ve
    bias U(-1/sqrt(fan_in), 1/sqrt(fan_in)). K model için bağımsız örneklenir."""
    kw = dict(device=device, generator=generator)

    def unif(shape, fan_in):
        bound = 1.0 / math.sqrt(fan_in)
        return (torch.rand(shape, **kw) * 2 - 1) * bound

    d_in = N_FEATURES + EMBED_DIM
    params = {
        "E": torch.randn(K, 2, EMBED_DIM, **kw),
        "W1": unif((K, d_in, HIDDEN), d_in), "b1": unif((K, 1, HIDDEN), d_in),
        "W2": unif((K, HIDDEN, HIDDEN), HIDDEN), "b2": unif((K, 1, HIDDEN), HIDDEN),
        "W3": unif((K, HIDDEN, 1), HIDDEN), "b3": unif((K, 1, 1), HIDDEN),
    }
    return params


def params_from_modules(modules, device):
    """MaterialMTNN örneklerinden (transfer_mtnn_model / reference) K-eksenli
    parametre yığını. Eşdeğerlik testinde başlangıç ağırlıklarını birebir aktarır."""
    def st(f):
        return torch.stack([f(m).detach().clone() for m in modules]).to(device)
    return {
        "E": st(lambda m: m.embedding.weight),
        "W1": st(lambda m: m.body[0].weight.T), "b1": st(lambda m: m.body[0].bias[None, :]),
        "W2": st(lambda m: m.body[3].weight.T), "b2": st(lambda m: m.body[3].bias[None, :]),
        "W3": st(lambda m: m.head.weight.T), "b3": st(lambda m: m.head.bias[None, :]),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Rastgelelik kaynakları
# ──────────────────────────────────────────────────────────────────────────────
class DeviceRNG:
    """Üretim: tüm rastgelelik tek cihaz generator'ından, K modelde bağımsız."""

    def __init__(self, device, seed):
        self.device = device
        self.g = torch.Generator(device=device)
        self.g.manual_seed(int(seed))

    def perms(self, K, L):
        return torch.rand(K, L, generator=self.g, device=self.device).argsort(dim=1)

    def dropout_masks(self, K, rows, p):
        keep = torch.rand(2, K, rows, HIDDEN, generator=self.g, device=self.device) >= p
        m = keep.float() / (1.0 - p)
        return m[0], m[1]


class ReplayRNG:
    """Test: model başına bir CPU `torch.Generator` (sıralı koşunun global-RNG
    akışının kopyası). Sıralı `train_loop` ile AYNI çağrı sırası: epoch başına
    randperm, adım başına iki dropout maskesi (bernoulli_(1-p) / (1-p))."""

    def __init__(self, generators, device):
        self.gens = generators
        self.device = device

    def perms(self, K, L):
        return torch.stack([torch.randperm(L, generator=g) for g in self.gens]).to(self.device)

    def dropout_masks(self, K, rows, p):
        ms = [[torch.empty(rows, HIDDEN).bernoulli_(1 - p, generator=g) / (1 - p)
               for _ in range(2)] for g in self.gens]
        m1 = torch.stack([m[0] for m in ms]).to(self.device)
        m2 = torch.stack([m[1] for m in ms]).to(self.device)
        return m1, m2


# ──────────────────────────────────────────────────────────────────────────────
# Forward / eğitim / tahmin
# ──────────────────────────────────────────────────────────────────────────────
def forward(params, x, mat, masks=None):
    """x: (K, rows, 3); mat: (rows,) long (satır başına malzeme id, modeller arası
    ortak); masks: None (eval) ya da (m1, m2) her biri (K, rows, 64).
    Dönüş: (K, rows)."""
    emb = params["E"][:, mat, :]
    h = F.silu(torch.baddbmm(params["b1"], torch.cat([x, emb], dim=-1), params["W1"]))
    if masks is not None:
        h = h * masks[0]
    h = F.silu(torch.baddbmm(params["b2"], h, params["W2"]))
    if masks is not None:
        h = h * masks[1]
    return torch.baddbmm(params["b3"], h, params["W3"]).squeeze(-1)


def train_batched(params, X_st, y_st, rng, X_si=None, y_si=None, epochs=EPOCHS, lr=LR,
                  weight_decay=WEIGHT_DECAY, lam=None, batch_size=BATCH_SIZE,
                  dropout=DROPOUT, progress=None):
    """K modeli birlikte eğitir (yerinde günceller). Joint (X_si verilmiş):
    sıralı `train_loop` mantığı — her epoch Silicon permüte edilip batch_size'lık
    parçalara bölünür, her adıma TÜM Steel satırları eklenir, kayıp =
    mean Huber(Si parça) + lam*mean Huber(Steel) (lam varsayılan 4). Steel-only:
    Steel satırları permüte edilip parçalanır, kayıp = mean Huber (lam=1).

    X_st: (K, n, 3), y_st: (K, n) — model başına farklı Steel train kümesi.
    X_si: (S, 3), y_si: (S,) — tüm modeller için ortak Silicon (permütasyon model başına).
    progress: epoch'ta bir çağrılan callback(epoch) (opsiyonel)."""
    joint = X_si is not None
    if lam is None:
        lam = LAMBDA_STEEL if joint else 1.0
    device = X_st.device
    K, n = X_st.shape[:2]
    for p in params.values():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(list(params.values()), lr=lr, weight_decay=weight_decay,
                            fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mat_cache = {}

    def mat_ids(n_si_rows, n_st_rows):
        key = (n_si_rows, n_st_rows)
        if key not in mat_cache:
            mat_cache[key] = torch.cat([
                torch.full((n_si_rows,), SILICON_ID, dtype=torch.long),
                torch.full((n_st_rows,), STEEL_ID, dtype=torch.long)]).to(device)
        return mat_cache[key]

    def step(x, y, mat, n_si_rows):
        opt.zero_grad(set_to_none=True)
        masks = rng.dropout_masks(K, x.shape[1], dropout)
        hub = F.huber_loss(forward(params, x, mat, masks), y, reduction="none", delta=HUBER_DELTA)
        if joint:
            # λ_adım = λ / n_chunks: epoch başına Steel toplam ağırlığı λ olur (her adıma TÜM
            # Steel satırları eklendiği için bölmesek etkin λ ≈ λ*n_chunks olurdu). Silicon terimi
            # sabit nominal batch_size'a bölünür: 21 satırlık son parçadaki satırlar da
            # diğerleriyle eşit ağırlık alır.
            per_model = (hub[:, :n_si_rows].sum(1) / batch_size
                         + (lam / n_chunks) * hub[:, n_si_rows:].mean(1))
        else:
            per_model = lam * hub.mean(1)
        per_model.sum().backward()
        opt.step()

    S = X_si.shape[0] if joint else 0
    n_chunks = math.ceil(S / batch_size) if joint else 1
    for epoch in range(epochs):
        if joint:
            perm = rng.perms(K, S)
            xs, ys = X_si[perm], y_si[perm]
            for i in range(0, S, batch_size):
                c = min(batch_size, S - i)
                x = torch.cat([xs[:, i:i + c], X_st], dim=1)
                y = torch.cat([ys[:, i:i + c], y_st], dim=1)
                step(x, y, mat_ids(c, n), c)
        else:
            perm = rng.perms(K, n)
            xs = torch.gather(X_st, 1, perm[..., None].expand(-1, -1, X_st.shape[2]))
            ys = torch.gather(y_st, 1, perm)
            for i in range(0, n, batch_size):
                c = min(batch_size, n - i)
                step(xs[:, i:i + c], ys[:, i:i + c], mat_ids(0, c), 0)
        sched.step()
        if progress is not None:
            progress(epoch)
    return params


@torch.no_grad()
def predict_batched(params, X_te, material_id):
    """X_te: (K, T, 3) -> (K, T) numpy (ölçekli uzay). Dropout kapalı."""
    mat = torch.full((X_te.shape[1],), material_id, dtype=torch.long, device=X_te.device)
    return forward(params, X_te, mat, None).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# Sıralı referans (transfer_mtnn_model.py'nin birebir kopyası, Colab'da orijinal
# dosya yok diye burada) — yalnızca eşdeğerlik testi için.
# ──────────────────────────────────────────────────────────────────────────────
class _RefMaterialMTNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(2, 8)
        self.body = nn.Sequential(
            nn.Linear(3 + 8, 64), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(64, 64), nn.SiLU(), nn.Dropout(0.3))
        self.head = nn.Linear(64, 1)

    def forward(self, x, material_id):
        return self.head(self.body(torch.cat([x, self.embedding(material_id)], dim=1))).squeeze(-1)


def _ref_loss(pred, y, is_steel, lam_step):
    """Silicon: sum(Huber)/64 (SABİT nominal batch, son parça dahil); Steel: lam_step * mean(Huber).
    lam_step = λ / n_chunks (joint) ya da 1.0 (steel-only) — çağıran hesaplar. Literal, paylaşılan koddan değil."""
    is_steel = is_steel.bool()
    total = None
    if (~is_steel).any():
        total = nn.HuberLoss(delta=1.0, reduction="sum")(pred[~is_steel], y[~is_steel]) / 64
    if is_steel.any():
        term = lam_step * nn.HuberLoss(delta=1.0)(pred[is_steel], y[is_steel])
        total = term if total is None else total + term
    return total


def _ref_train(model, X, y, material_id, is_steel, epochs, lam):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    is_steel = is_steel.bool()
    idx_si, idx_st = torch.where(~is_steel)[0], torch.where(is_steel)[0]
    both = len(idx_si) > 0 and len(idx_st) > 0
    driver = idx_si if len(idx_si) > 0 else idx_st
    # λ_adım = λ / ceil(N_silicon/64) (joint); steel-only'de lam=1 olduğu gibi kalır.
    lam_step = lam / math.ceil(len(idx_si) / 64) if both else lam
    model.train()
    for _ in range(epochs):
        perm = driver[torch.randperm(len(driver))]
        for i in range(0, len(perm), 64):
            chunk = perm[i:i + 64]
            idx = torch.cat([chunk, idx_st]) if both else chunk
            opt.zero_grad()
            _ref_loss(model(X[idx], material_id[idx]), y[idx], is_steel[idx], lam_step).backward()
            opt.step()
        sched.step()


def sequential_reference(joint, seed, X_si, y_si, X_st, y_st, X_te, epochs=EPOCHS):
    """Tek model, sıralı (CPU, global RNG) eğitim — transfer_mtnn_eval.run_steelonly /
    run_joint(finetune=False) ile aynı akış. Dönüş: (ölçekli tahmin (T,), başlangıç
    modeli, eğitim başlamadan hemen önceki global CPU RNG durumu)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _RefMaterialMTNN()
    init_model = _RefMaterialMTNN()
    init_model.load_state_dict(model.state_dict())
    rng_state = torch.default_generator.get_state()

    def ids(n, m):
        return torch.full((n,), m, dtype=torch.long)

    n_st = len(X_st)
    if joint:
        n_si = len(X_si)
        X = torch.cat([X_si, X_st]); y = torch.cat([y_si, y_st])
        mat = torch.cat([ids(n_si, 0), ids(n_st, 1)])
        is_st = torch.cat([torch.zeros(n_si, dtype=torch.bool), torch.ones(n_st, dtype=torch.bool)])
        _ref_train(model, X, y, mat, is_st, epochs, 4.0)
    else:
        _ref_train(model, X_st, y_st, ids(n_st, 1), torch.ones(n_st, dtype=torch.bool), epochs, 1.0)
    model.eval()
    with torch.no_grad():
        pred = model(X_te, ids(len(X_te), 1)).numpy()
    return pred, init_model, rng_state


# ──────────────────────────────────────────────────────────────────────────────
# Veri
# ──────────────────────────────────────────────────────────────────────────────
class Data:
    """Payload klasöründen okunan veri. Silicon istatistikleri (597 nokta)."""

    def __init__(self, payload_dir):
        import pandas as pd
        self.pd = pd
        si = pd.read_csv(os.path.join(payload_dir, "silicon_features_targets.csv"))
        self.splits = pd.read_csv(os.path.join(payload_dir, "transfer_splits_steel_fewshot.csv"))
        X_si = make_features(si["scan_speed"].values, si["pass_count"].values, si["power"].values)
        y_si = si["depth_um"].values.astype(float)
        self.mu_x, self.sd_x = X_si.mean(0), X_si.std(0)
        self.sd_x[self.sd_x == 0] = 1.0
        self.mu_y, self.sd_y = float(y_si.mean()), float(y_si.std())
        self.X_si = (X_si - self.mu_x) / self.sd_x
        self.y_si = (y_si - self.mu_y) / self.sd_y

    def scale_x(self, df):
        X = make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)
        return (X - self.mu_x) / self.sd_x

    def scale_y(self, y):
        return (np.asarray(y, dtype=float) - self.mu_y) / self.sd_y

    def unscale(self, y):
        return y * self.sd_y + self.mu_y

    def rep_arrays(self, n, reps):
        """(n, rep) başına train/test (point_index'e göre sıralı). Dönüş: listeler."""
        sub_n = self.splits[self.splits["n"] == n]
        out = []
        for r in reps:
            sub = sub_n[sub_n["rep"] == r].sort_values("point_index")
            tr, te = sub[sub["split"] == "train"], sub[sub["split"] == "test"]
            assert len(tr) == n and len(te) > 0, f"n={n} rep={r}: beklenmeyen split boyutu"
            out.append(dict(
                X_tr=self.scale_x(tr), y_tr=self.scale_y(tr["depth_um"].values),
                X_te=self.scale_x(te), y_te_um=te["depth_um"].values.astype(float),
                point_index=te["point_index"].values))
        return out


def _tens(a, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype).to(device)


def train_group(data, n, reps, n_seeds, joint, device, rng_seed, epochs=EPOCHS, progress=None,
                arr=None, rng=None, params=None):
    """Tek n için K = len(reps)*n_seeds modeli birlikte eğitir (model k = rep_idx*n_seeds + init_idx;
    n_seeds = rep başına bağımsız init sayısı). rng/params verilirse (eşdeğerlik/yönlendirme
    testi) kullanılır. Dönüş: ölçekli tahminler (len(reps), n_seeds, T)."""
    if arr is None:
        arr = data.rep_arrays(n, reps)
    R, K = len(reps), len(reps) * n_seeds
    rep_of_model = np.repeat(np.arange(R), n_seeds)
    X_st = _tens(np.stack([arr[i]["X_tr"] for i in rep_of_model]), device)
    y_st = _tens(np.stack([arr[i]["y_tr"] for i in rep_of_model]), device)
    X_te = _tens(np.stack([arr[i]["X_te"] for i in rep_of_model]), device)
    if rng is None:
        rng = DeviceRNG(device, rng_seed)
    if params is None:
        params = init_params(K, device, rng.g)
    kw = dict(X_si=_tens(data.X_si, device), y_si=_tens(data.y_si, device)) if joint else {}
    train_batched(params, X_st, y_st, rng, epochs=epochs, progress=progress, **kw)
    return predict_batched(params, X_te, STEEL_ID).reshape(R, n_seeds, -1)


def run_n(data, n, reps, n_seeds, device, seed_base, epochs=EPOCHS, progress=None):
    """Tek n, iki varyant. Dönüş (per-point DataFrame, aggregate DataFrame)."""
    pd = data.pd
    arr = data.rep_arrays(n, reps)  # bir kez hesapla, iki varyantta paylaş
    preds = {}
    for v, joint in (("steelonly", False), ("joint", True)):
        # Her (n, varyant) için ayrı, yeniden üretilebilir generator tohumu.
        p = train_group(data, n, reps, n_seeds, joint, device,
                        rng_seed=seed_base + 1000 * n + (1 if joint else 0), epochs=epochs, arr=arr,
                        progress=(lambda e, v=v: progress(v, e)) if progress else None)
        preds[v] = data.unscale(p.mean(axis=1))  # bağımsız-init ensemble ortalaması (R, T) µm
    pt_rows, agg_rows = [], []
    for i, rep in enumerate(reps):
        a = arr[i]
        pt_rows.append(pd.DataFrame(dict(
            n=n, rep=rep, point_index=a["point_index"], measured_um=a["y_te_um"],
            pred_steelonly_um=preds["steelonly"][i], pred_joint_um=preds["joint"][i])))
        ms = metrics(a["y_te_um"], preds["steelonly"][i])
        mj = metrics(a["y_te_um"], preds["joint"][i])
        row = dict(n=n, rep=rep)
        for k in ("r2", "rmse", "mae", "adj_r2", "adj_rmse", "tol_accuracy"):
            row[f"{k}_steelonly"] = ms[k]
            row[f"{k}_joint"] = mj[k]
        agg_rows.append(row)
    return pd.concat(pt_rows, ignore_index=True), pd.DataFrame(agg_rows)


def run_sweep(payload_dir, out_dir, ckpt_dir, device, ns=N_LIST, n_reps=N_REPS, n_seeds=N_SEEDS,
              epochs=EPOCHS, seed_base=0, use_tqdm=True):
    """Tam tarama. Her n bitince ckpt_dir'e yazar; yeniden çalıştırınca biten n'ler atlanır
    (oturum kopmasına karşı). Sonda out_dir'e iki nihai CSV yazar."""
    import pandas as pd
    data = Data(payload_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    # Konfigürasyon parmak izi: farklı ayarlarla üretilmiş eski checkpoint'in sessizce
    # kullanılmasını engeller.
    import json
    cfg = dict(n_reps=n_reps, n_seeds=n_seeds, epochs=epochs, seed_base=seed_base)
    cfg_path = os.path.join(ckpt_dir, "config.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if old != cfg:
            raise RuntimeError(f"ckpt_dir farklı konfigürasyonla üretilmiş: {old} != {cfg}. "
                               f"Yeni bir ckpt klasörü kullan ya da eskisini sil.")
    else:
        json.dump(cfg, open(cfg_path, "w"))
    reps = list(range(n_reps))
    if use_tqdm:
        from tqdm.auto import tqdm
        bar = tqdm(total=len(ns) * 2 * epochs, desc="epoch (n x varyant)", unit="ep")
    t0 = time.time()
    for n in ns:
        pt_path = os.path.join(ckpt_dir, f"n{n}_predictions.csv")
        ag_path = os.path.join(ckpt_dir, f"n{n}_raw.csv")
        if os.path.exists(pt_path) and os.path.exists(ag_path):
            if use_tqdm:
                bar.update(2 * epochs)
                bar.set_postfix_str(f"n={n} checkpoint'ten atlandı")
            continue
        if use_tqdm:
            bar.set_postfix_str(f"n={n}")
        prog = (lambda v, e: bar.update(1)) if use_tqdm else None
        pt, ag = run_n(data, n, reps, n_seeds, device, seed_base, epochs, prog)
        pt.to_csv(pt_path + ".tmp", index=False)
        ag.to_csv(ag_path + ".tmp", index=False)
        os.replace(pt_path + ".tmp", pt_path)
        os.replace(ag_path + ".tmp", ag_path)
    if use_tqdm:
        bar.close()
    pt = pd.concat([pd.read_csv(os.path.join(ckpt_dir, f"n{n}_predictions.csv")) for n in ns], ignore_index=True)
    ag = pd.concat([pd.read_csv(os.path.join(ckpt_dir, f"n{n}_raw.csv")) for n in ns], ignore_index=True)
    pt.to_csv(os.path.join(out_dir, "mtnn_fewshot_predictions.csv"), index=False)
    ag.to_csv(os.path.join(out_dir, "mtnn_fewshot_raw.csv"), index=False)
    print(f"Bitti: {time.time() - t0:.0f}s -> {out_dir}/mtnn_fewshot_predictions.csv ({len(pt)} satır), "
          f"mtnn_fewshot_raw.csv ({len(ag)} satır)")
    return pt, ag


# ──────────────────────────────────────────────────────────────────────────────
# Eşdeğerlik testi (sıralı vs vektörize, aynı seed'ler, aynı başlangıç ağırlığı,
# aynı permütasyon + dropout maskeleri)
# ──────────────────────────────────────────────────────────────────────────────
def equivalence_test(payload_dir, device, cases=((12, 0), (40, 3)), seeds=(0, 1, 2),
                     epochs=EPOCHS, tol_um=1e-4, verbose=True):
    """Config sabitlerini de sınar: sıralı referans config'i bağımsız literallerle (λ=4,
    dropout=0.3, lr=1e-3, ...) kullanır; modül sabitleri (LAMBDA_STEEL, DROPOUT, LR...) yalnızca
    vektörize tarafta okunur, bu yüzden sabit kayarsa test KALIR.
    Her (n, rep) ve her varyant için sıralı referans ile ReplayRNG'li vektörize
    koşuyu karşılaştırır. Dönüş: sonuç listesi (dict) ve genel geçti/kaldı."""
    data = Data(payload_dir)
    rows = []
    for n, rep in cases:
        a = data.rep_arrays(n, [rep])[0]
        X_si, y_si = torch.tensor(data.X_si, dtype=torch.float32), torch.tensor(data.y_si, dtype=torch.float32)
        X_st, y_st = torch.tensor(a["X_tr"], dtype=torch.float32), torch.tensor(a["y_tr"], dtype=torch.float32)
        X_te = torch.tensor(a["X_te"], dtype=torch.float32)
        for joint in (False, True):
            t0 = time.time()
            seq, inits, gens = [], [], []
            for s in seeds:
                p, init_model, state = sequential_reference(joint, s, X_si, y_si, X_st, y_st, X_te, epochs)
                seq.append(p)
                inits.append(init_model)
                g = torch.Generator()
                g.set_state(state)
                gens.append(g)
            t_seq = time.time() - t0
            K = len(seeds)
            params = params_from_modules(inits, device)
            t0 = time.time()
            kw = dict(X_si=_tens(data.X_si, device), y_si=_tens(data.y_si, device)) if joint else {}
            train_batched(params, _tens(a["X_tr"], device)[None].expand(K, -1, -1).contiguous(),
                          _tens(a["y_tr"], device)[None].expand(K, -1).contiguous(),
                          ReplayRNG(gens, device), epochs=epochs, **kw)
            vec = predict_batched(params, _tens(a["X_te"], device)[None].expand(K, -1, -1).contiguous(), STEEL_ID)
            t_vec = time.time() - t0
            seq = np.stack(seq)
            d_scaled = np.abs(seq - vec)
            d_um = d_scaled * data.sd_y
            ok = bool(d_um.max() < tol_um)
            rows.append(dict(n=n, rep=rep, variant="joint" if joint else "steelonly",
                             max_abs_diff_um=float(d_um.max()), mean_abs_diff_um=float(d_um.mean()),
                             max_abs_diff_scaled=float(d_scaled.max()), ok=ok,
                             t_seq_s=t_seq, t_vec_s=t_vec))
            if verbose:
                print(f"n={n:>2} rep={rep} {rows[-1]['variant']:<9} max|Δ|={d_um.max():.2e} µm "
                      f"(ort {d_um.mean():.2e})  {'GEÇTI' if ok else 'KALDI'}  "
                      f"[sıralı {t_seq:.1f}s, vektörize {t_vec:.1f}s]")
    all_ok = all(r["ok"] for r in rows)
    if verbose:
        print(f"\nGENEL SONUÇ (eşik {tol_um:g} µm): {'TÜMÜ GEÇTI' if all_ok else 'EŞLEŞMEDİ — B.2 sonuçlarına GÜVENME'}")
    return rows, all_ok


def routing_test(payload_dir, device, n=12, reps=(0, 1), n_init=2, epochs=EPOCHS, tol_um=1e-4, verbose=True):
    """K-ekseni VERİ YÖNLENDİRMESİ testi: gerçek `train_group` yolunu (rep_of_model, np.stack,
    reshape) kullanır; her modelin KENDİ rep'inin Steel verisiyle eğitildiğini, o (rep, init)
    için ayrı koşulan sıralı referansla karşılaştırarak doğrular. Model k = rep_idx*n_init + init_idx."""
    data = Data(payload_dir)
    arr = data.rep_arrays(n, list(reps))
    X_si, y_si = torch.tensor(data.X_si, dtype=torch.float32), torch.tensor(data.y_si, dtype=torch.float32)
    rows = []
    for joint in (False, True):
        seq, inits, gens = [], [], []
        for a in arr:
            for s in range(n_init):
                p, init_model, state = sequential_reference(
                    joint, s, X_si, y_si, torch.tensor(a["X_tr"], dtype=torch.float32),
                    torch.tensor(a["y_tr"], dtype=torch.float32), torch.tensor(a["X_te"], dtype=torch.float32), epochs)
                seq.append(p); inits.append(init_model)
                g = torch.Generator(); g.set_state(state); gens.append(g)
        vec = train_group(data, n, list(reps), n_init, joint, device, rng_seed=0, epochs=epochs, arr=arr,
                          rng=ReplayRNG(gens, device), params=params_from_modules(inits, device))
        seq = np.stack(seq).reshape(len(reps), n_init, -1)
        d_um = np.abs(seq - vec) * data.sd_y
        # Duyarlılık: rep'ler gerçekten farklı veri kullanıyor mu? (aksi hâlde test boş olurdu)
        cross = np.abs(seq[0] - seq[1]).max() * data.sd_y if len(reps) > 1 and seq.shape[2] > 0 else float("nan")
        ok = bool(d_um.max() < tol_um) and (len(reps) < 2 or cross > 100 * tol_um)
        rows.append(dict(variant="joint" if joint else "steelonly", max_abs_diff_um=float(d_um.max()),
                         rep0_vs_rep1_um=float(cross), ok=ok))
        if verbose:
            print(f"yönlendirme n={n} reps={list(reps)} {rows[-1]['variant']:<9} max|Δ|={d_um.max():.2e} µm "
                  f"(rep'ler arası fark {cross:.2f} µm)  {'GEÇTI' if ok else 'KALDI'}")
    return rows, all(r["ok"] for r in rows)


def seed_variance_check(payload_dir, device, n=12, seed_bases=(0, 1, 2), n_reps=N_REPS, n_seeds=N_SEEDS,
                        epochs=EPOCHS, ref_gap=0.018):
    """Aynı n'i farklı seed_base ile birkaç kez koşar; üretim RNG'sinin koşular arası değişkenliğini
    ölçer ve `ref_gap` (CPU doğrulamasında vektörize-sıralı tek-rep R² farkı, 0.018) ile kıyaslar."""
    data = Data(payload_dir)
    res = {"steelonly": [], "joint": []}
    for sb in seed_bases:
        _, ag = run_n(data, n, list(range(n_reps)), n_seeds, device, sb, epochs)
        res["steelonly"].append(ag["r2_steelonly"].values)
        res["joint"].append(ag["r2_joint"].values)
    out = {}
    for v, runs in res.items():
        runs = np.stack(runs)                      # (bases, reps)
        sd_mean = float(runs.mean(axis=1).std(ddof=1))      # per-n ortalama R²'nin koşular arası std'si
        sd_rep = float(runs.std(axis=0, ddof=1).mean())     # tek rep R²'sinin koşular arası std'si
        within = ref_gap <= 2 * np.sqrt(2) * sd_rep         # iki bağımsız koşu farkının ~2σ'sı
        out[v] = dict(mean_r2_per_run=runs.mean(axis=1).round(4).tolist(), sd_of_n_mean=sd_mean,
                      sd_single_rep=sd_rep, gap_within_noise=bool(within))
        print(f"n={n} {v:<9}: per-n ort. R² koşular={out[v]['mean_r2_per_run']}  std(per-n ort.)={sd_mean:.4f}  "
              f"std(tek rep)={sd_rep:.4f}  -> Δ{ref_gap} {'gürültü içinde' if within else 'gürültüden BÜYÜK, incele'}")
    return out


def _device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("mode", choices=["equivalence", "routing", "variance", "sweep"])
    ap.add_argument("--payload", default="colab_payload")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ckpt", default="mtnn_ckpt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--ns", type=int, nargs="*", default=N_LIST)
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    args = ap.parse_args()
    dev = _device(args.device)
    if args.mode == "equivalence":
        _, ok = equivalence_test(args.payload, dev, epochs=args.epochs)
        raise SystemExit(0 if ok else 1)
    if args.mode == "routing":
        _, ok = routing_test(args.payload, dev, epochs=args.epochs)
        raise SystemExit(0 if ok else 1)
    if args.mode == "variance":
        seed_variance_check(args.payload, dev, n_reps=args.reps, n_seeds=args.seeds, epochs=args.epochs)
        return
    run_sweep(args.payload, args.out, args.ckpt, dev, ns=args.ns, n_reps=args.reps,
              n_seeds=args.seeds, epochs=args.epochs)


if __name__ == "__main__":
    main()
