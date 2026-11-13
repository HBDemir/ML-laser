#!/usr/bin/env python3
"""
Aşama B.1 — Multi-task NN mimarisi + eğitim döngüsü (process_4)
================================================================================
Bu modül SADECE mimari + eğitim döngüsü tanımlar. Hiçbir veri okumaz, hiçbir
CSV yazmaz, import sırasında yan etki YOK — tüm veri/ölçekleme/CV mantığı
`scripts/transfer_mtnn_eval.py`'de.

SABİT config (process_4/processdiary_4.md ön-kaydı — DEĞİŞTİRİLEMEZ):
  λ (Steel kayıp ağırlığı)       = 4
  Gövde                          = 64-64, SiLU
  Dropout                        = 0.3
  Weight decay (AdamW)           = 0.05
  Öğrenme oranı (AdamW)          = 1e-3
  Epoch                          = 1500 SABİT (early-stopping YOK — processdiary_3.md,
                                    sklearn MLP'de early-stopping zararlı çıkmıştı:
                                    219 epoch'ta durunca R²=0.516, early-stopping
                                    kapatılıp 2000 epoch'a izin verilince R²=0.660)
  Ensemble                       = 10 seed

Mimari:
  girdi: 3 özellik (log(scan_speed), pass_count, power; standardize edilmiş,
         bkz. transfer_mtnn_eval.py) concat nn.Embedding(2, 8)[material_id]
         (0=Silicon, 1=Steel)
    -> Linear(11, 64) -> SiLU -> Dropout(0.3)
    -> Linear(64, 64) -> SiLU -> Dropout(0.3)
    -> Linear(64, 1)                     (ortak lineer kafa, ölçekli depth_um)

Kayıp: loss = Huber(Si, δ=1.0) + λ·Huber(Steel, δ=1.0). Hedef Silicon TRAIN
fold ortalama/std'siyle ölçeklendiği için (bkz. transfer_mtnn_eval.py), ölçekli
uzayda δ=1.0 ≈ "1 Silicon-train-std" demektir — ön-kayıttaki "δ≈1 std" şartı
böyle sağlanıyor. Tek-malzemeli eğitimlerde (steel-only varyant, fine-tune
aşamaları) λ UYGULANMAZ: λ sadece Si+Steel'i AYNI döngüde birleştirirken
göreceli ağırlık anlamına sahiptir; tek malzeme varken göreceli ağırlıklandırma
tanımsızdır, çağıran taraf bu durumlarda lam=1.0 geçer (bkz. transfer_mtnn_eval.py).

NOT (process_5): yukarıdaki sabit config ön-kayıt içindir; `scripts/mtnn_hpo_*.py`
bunları override eder (`MaterialMTNN(depth=, activation=, ...)`, `build_model(seed, **cfg)`
ve `train_loop(epochs=, lr=, weight_decay=, batch_size=)` üzerinden); process_4
sonuçları varsayılanlarla üretilmiştir. Tüm varsayılanlar ön-kayıtlı değerlerde
kalır (G0 regresyon kapısı: scripts/mtnn_g0_check.py).

Cihaz notu: bu veri/model boyutunda (yüzlerce satır, 64-64 gizli katman) CPU,
MPS'ten (Apple GPU) HIZLI çıktı (ölçüldü: 1500 epoch/513 satır için CPU 1.58s,
MPS 4.98s — küçük tensörlerde MPS kernel-launch overhead'i baskın). Bu modül
VARSAYILAN OLARAK CPU kullanır; eval script'i de CPU'da çalışır.
"""

import numpy as np
import torch
import torch.nn as nn

N_FEATURES = 3
EMBED_DIM = 8
HIDDEN = 64
DROPOUT = 0.3
WEIGHT_DECAY = 0.05
LR = 1e-3
EPOCHS = 1500
LAMBDA_STEEL = 4.0
HUBER_DELTA = 1.0
# Mini-batch boyutu: ön-kayıtta YOK (implementasyon parametresi). 64, YALNIZCA
# Silicon-only fold-0 sağlık denemesine bakılarak seçildi (batch 32/64/128 ≈ aynı
# R², 256 hafif düşük); Steel sonuçlarına bakılmadı. Bkz. train_loop docstring'i.
BATCH_SIZE = 64
N_MATERIALS = 2
DEPTH = 2
ACTIVATION = "silu"
ACTIVATIONS = {"silu": nn.SiLU, "tanh": nn.Tanh}
SILICON_ID = 0
STEEL_ID = 1

SEEDS = list(range(10))  # 10 seed ensemble (ön-kayıt)

DEVICE = torch.device("cpu")


class MaterialMTNN(nn.Module):
    """Malzeme embedding + ortak gövde (`depth` x [Linear(hidden) -> act ->
    Dropout]; varsayılan 64-64, SiLU, dropout 0.3) + ortak lineer kafa (tek
    çıkış, ölçekli depth_um)."""

    def __init__(self, n_features=N_FEATURES, embed_dim=EMBED_DIM, hidden=HIDDEN, dropout=DROPOUT,
                 depth=DEPTH, activation=ACTIVATION):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth >= 1 olmalı: {depth}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation bilinmiyor: {activation!r} (seçenekler: {sorted(ACTIVATIONS)})")
        act = ACTIVATIONS[activation]
        self.embedding = nn.Embedding(N_MATERIALS, embed_dim)
        layers, in_dim = [], n_features + embed_dim
        for _ in range(depth):
            layers += [nn.Linear(in_dim, hidden), act(), nn.Dropout(dropout)]
            in_dim = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, material_id):
        emb = self.embedding(material_id)
        h = self.body(torch.cat([x, emb], dim=1))
        return self.head(h).squeeze(-1)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_model(seed, **cfg):
    """`torch.manual_seed(seed)` ile tekrarlanabilir ağırlık init + dropout maskesi.
    `cfg` (hidden, depth, dropout, embed_dim, activation) doğrudan MaterialMTNN'e
    geçer; boşsa ön-kayıtlı varsayılanlar kullanılır."""
    set_seed(seed)
    return MaterialMTNN(**cfg).to(DEVICE)


def combined_huber_loss(pred, y, is_steel, lam=LAMBDA_STEEL, delta=HUBER_DELTA):
    """loss = Huber(Si) + lam*Huber(Steel). `is_steel` hepsi False/True ise
    (tek-malzemeli batch) ilgili tek terim hesaplanır; çağıran taraf bu
    durumda lam=1.0 geçmelidir (bkz. modül docstring'i)."""
    huber = nn.HuberLoss(delta=delta)
    is_steel = is_steel.bool()
    total = None
    if (~is_steel).any():
        term = huber(pred[~is_steel], y[~is_steel])
        total = term if total is None else total + term
    if is_steel.any():
        term = lam * huber(pred[is_steel], y[is_steel])
        total = term if total is None else total + term
    return total


def chunked_huber_loss(pred, y, is_steel, lam_step, driver_denom, driver_is_steel, delta=HUBER_DELTA):
    """Sürücü grup (Silicon; yoksa tek mevcut grup) Huber toplamı / driver_denom;
    eklenen Steel grubu (varsa) lam_step * grup ORTALAMASI."""
    h = nn.HuberLoss(delta=delta, reduction="none")(pred, y)
    is_steel = is_steel.bool()
    drv = is_steel if driver_is_steel else ~is_steel
    total = h[drv].sum() / driver_denom
    other = ~drv
    if other.any():
        total = total + lam_step * h[other].mean()
    return total


def train_loop(model, X, y, material_id, is_steel, epochs=EPOCHS, lr=LR,
                weight_decay=WEIGHT_DECAY, lam=LAMBDA_STEEL, freeze_trunk=False,
                trainable_params=None, batch_size=BATCH_SIZE, lam_mode="epoch_normalized"):
    """Mini-batch eğitim döngüsü. AdamW + cosine annealing (epoch başına bir
    scheduler adımı), 1500 epoch sabit (early-stopping YOK). "Epoch" = veri
    üzerinde bir TAM geçiş (ilk denemede full-batch kullanılmıştı: 1500 epoch =
    yalnızca 1500 gradient adımı, Silicon underfit oldu — Si-only fold 0 R²=0.58,
    Joint 10-seed Silicon CV R²=0.574 — mini-batch ile düzeltildi).

    Kayıp `loss = Huber(Si) + lam*Huber(Steel)` GRUP ORTALAMALARI olarak tanımlı
    (spec). Mini-batch'te bunu birebir korumak için: iki malzeme birlikteyse her
    adımda Silicon satırları karıştırılıp `batch_size`'lık parçalara bölünür ve
    HER adımda TÜM Steel train satırları (çok az: ~35) o adımın Steel terimi
    olarak eklenir; tek malzemeyse o malzeme parçalara bölünür.

    `lam_mode` (YALNIZCA iki malzeme birlikteyken anlamlı; reviewer bulgusu):
      "per_step"        : her adımda loss = H_si(batch) + lam*H_st(tüm Steel).
                          Grup-ortalaması Huber'lerin oranı HER adımda lam'dır
                          (orijinal/literal spec yorumu). Steel satırları ise
                          her epoch'ta nb=ceil(n_si/batch_size) kez tekrar görülür.
      "epoch_normalized": Steel terimi lam/nb ile ölçeklenir; böylece Steel'in
                          epoch toplamı lam*H_st olur (Steel'e "epoch başına bir
                          lam ağırlıklı geçiş"). NOT: Silicon epoch toplamı
                          nb*H_si_batch ≈ nb*H_si olduğundan bu, Steel/Silicon
                          gradyan oranını lam/nb'ye düşürür (bkz.
                          `epoch_grad_ratio`, eval raporunda ölçülü).

    `freeze_trunk=True` ise gövde (body) dondurulur, sadece `trainable_params`
    eğitilir (B2-b: embedding+head)."""
    if freeze_trunk:
        for p in model.body.parameters():
            p.requires_grad_(False)
    if trainable_params is None:
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    is_steel = is_steel.bool()
    idx_si = torch.where(~is_steel)[0]
    idx_st = torch.where(is_steel)[0]
    both = len(idx_si) > 0 and len(idx_st) > 0
    # Sürücü grup: Silicon varsa Silicon (Steel her adıma tam eklenir), yoksa tek mevcut grup.
    driver = idx_si if len(idx_si) > 0 else idx_st

    nb = int(np.ceil(len(driver) / batch_size))
    lam_step = lam / nb if (both and lam_mode == "epoch_normalized") else lam
    if lam_mode not in ("per_step", "epoch_normalized"):
        raise ValueError(f"lam_mode bilinmiyor: {lam_mode}")

    # Sürücü grup terimi: sum/min(batch_size, n_driver) (sabit nominal payda) —
    # son (kısa) parçadaki satırlar 64'lük adımlardakinden fazla ağırlık almasın.
    # Tek parçalı (n<=batch_size) durumda ortalamaya eşittir.
    driver_denom = min(batch_size, len(driver))
    driver_is_steel = len(idx_si) == 0

    model.train()
    for _ in range(epochs):
        perm = driver[torch.randperm(len(driver), device=driver.device)]
        for i in range(0, len(perm), batch_size):
            chunk = perm[i:i + batch_size]
            idx = torch.cat([chunk, idx_st]) if both else chunk
            optimizer.zero_grad()
            pred = model(X[idx], material_id[idx])
            loss = chunked_huber_loss(pred, y[idx], is_steel[idx], lam_step, driver_denom,
                                      driver_is_steel)
            loss.backward()
            optimizer.step()
        scheduler.step()

    if freeze_trunk:
        for p in model.body.parameters():
            p.requires_grad_(True)
    return model


@torch.no_grad()
def predict(model, X, material_id):
    model.eval()
    return model(X, material_id).detach().cpu().numpy()


def epoch_grad_ratio(model, X, y, material_id, is_steel, lam, lam_mode, batch_size=BATCH_SIZE):
    """TEŞHİS (eğitim yapmaz, ağırlık değiştirmez): bir epoch boyunca Silicon ve
    Steel kayıp terimlerinin gövde+kafa gradyanlarını AYRI AYRI toplar ve
    ||Steel katkısı|| / ||Silicon katkısı|| oranını döndürür (epoch bazında etkin
    lambda). Model dropout'suz (eval) modda ölçülür."""
    model.eval()
    huber = nn.HuberLoss(delta=HUBER_DELTA)
    is_steel = is_steel.bool()
    idx_si = torch.where(~is_steel)[0]
    idx_st = torch.where(is_steel)[0]
    nb = int(np.ceil(len(idx_si) / batch_size))
    lam_step = lam / nb if lam_mode == "epoch_normalized" else lam
    params = [p for p in model.parameters() if p.requires_grad]
    acc_si = [torch.zeros_like(p) for p in params]
    acc_st = [torch.zeros_like(p) for p in params]
    perm = idx_si[torch.randperm(len(idx_si))]
    for i in range(0, len(perm), batch_size):
        chunk = perm[i:i + batch_size]
        hs = nn.HuberLoss(delta=HUBER_DELTA, reduction="none")(model(X[chunk], material_id[chunk]), y[chunk])
        g_si = torch.autograd.grad(hs.sum() / min(batch_size, len(idx_si)), params)
        g_st = torch.autograd.grad(
            lam_step * huber(model(X[idx_st], material_id[idx_st]), y[idx_st]), params)
        for a, g in zip(acc_si, g_si):
            a += g
        for a, g in zip(acc_st, g_st):
            a += g
    n_si_ = torch.sqrt(sum((a ** 2).sum() for a in acc_si))
    n_st_ = torch.sqrt(sum((a ** 2).sum() for a in acc_st))
    return float(n_st_ / n_si_)
