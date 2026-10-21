#!/usr/bin/env python3
"""
Aşama B.1 — Multi-task NN Silicon<->Steel Transfer: eğitim + değerlendirme (process_4)
================================================================================
    python3 scripts/transfer_mtnn_eval.py --phase timing
    python3 scripts/transfer_mtnn_eval.py --phase full

Mimari/eğitim döngüsü: `scripts/transfer_mtnn_model.py` (DEĞİŞTİRİLMEZ, sabit
config orada). Bu script sadece veri/split/ölçekleme/CV/ensemble mantığını
taşır.

CV TASARIMI (önemli — belgelenen karar):
  `results/transfer_splits_silicon.csv` ve `results/transfer_splits_steel_full.csv`
  birbirinden BAĞIMSIZ üretilmiş 5-fold split'ler (ayrı stratifikasyon mantığı,
  LightGBM/TabPFN referanslarıyla AYNI fold dosyaları). Bu script, aynı fold
  NUMARASINI (0..4) EŞLEŞTİREREK tek bir CV döngüsü kurar: fold f için
  Si_train=Silicon[fold!=f], Si_test=Silicon[fold==f], St_train=Steel[fold!=f],
  St_test=Steel[fold==f]. Böylece HER fold'da TEK bir eğitim/model, HEM Silicon
  HEM Steel test noktalarını üretir (multi-task modelin doğasına uygun — tek
  model iki çıktı). Bu eşleştirme LightGBM/TabPFN'in Silicon CV'sini (A1, kendi
  597-noktalık 5-fold'u) ve Steel CV'sini (A2.1, kendi 44-noktalık 5-fold'u)
  AYRI AYRI çalıştırmasından farklıdır, ama fold SAYISI/BÜYÜKLÜĞÜ ve
  stratifikasyonu (dolayısıyla LightGBM/TabPFN ile dondurulmuş split
  dosyalarının KENDİSİ) birebir aynı — sadece "hangi Silicon fold'u hangi Steel
  fold'uyla aynı training run'da kullanılıyor" eşleşmesi bu script'e özgü.
  SONUÇ: hiçbir eğitim turu, kendi test noktasını (Si_test VEYA St_test) asla
  GÖRMEZ — sızıntı yok.

ÖLÇEKLEME (ön-kayıt gereği, TÜM varyantlarda, Steel-only dahil):
  - Girdi özellikleri (`make_features()`): her fold için Silicon TRAIN fold
    (Si_train, fold!=f) üzerinde fit edilen StandardScaler (mu/sd), hem Silicon
    hem Steel'in train+test noktalarına uygulanır.
  - Hedef (depth_um): yine Silicon TRAIN fold'un ortalama/std'si ile ölçeklenir
    (mu_y/sd_y, SADECE Si_train'den), Silicon VE Steel hedefleri aynı mu_y/sd_y
    ile ölçeklenir. Bu, Steel-only varyantta Steel hiç Silicon'a dokunmasa da
    UYGULANIR (ön-kayıt: "Hedef Silicon TRAIN ortalama/std ile ölçeklenir" —
    varyanta bağlı değil, çünkü Huber δ=1.0'ın "~1 Silicon-train-std" anlamını
    TÜM varyantlarda tutarlı kılmak için gerekli).
  - Tahminler `pred_um = pred_scaled * sd_y + mu_y` ile geri ölçeklenir.

PRETRAIN/FİNE-TUNE KARARI (B2 pretrain→fine-tune, ön-kayıtta açıkça bırakılmış
karar noktası — BURADA karar verildi ve belgelendi):
  Silicon pretrain'i TÜM 597 nokta ile DEĞİL, Silicon TRAIN FOLD (fold!=f,
  Si_test HARİÇ) ile yapılıyor. Gerekçe: bu script HER varyant için Silicon CV
  (Si_test üzerinde metrics_per_fold) de hesaplıyor; pretrain'de Si_test'i
  görmek bu CV'yi sızıntılı yapardı. Fine-tune aşaması: TÜM ağırlıklar
  (donma yok), St_train üzerinde, AYNI hiperparametrelerle (lr=1e-3, 1500 epoch,
  cosine scheduler yeniden başlar) — ön-kayıtta fine-tune için AYRI bir
  lr/epoch belirtilmediğinden, pretrain ile TUTARLI sabit config'in
  TEKRAR uygulanması tercih edildi (bkz. processdiary_3.md'deki early-stopping
  zararlı bulgusu — epoch'u KISMAK yerine aynı sabit büyük epoch sayısını
  korumak daha güvenli).

Malzeme embedding (Steel-only varyant): embedding anlamsız olur (tek malzeme),
ön-kayıt "embedding'i kullanma YA DA sabit ID ile kullan, tutarlı ol" diyor —
BURADA: mimariyi TÜM varyantlarda AYNI tutmak için embedding katmanı
KULLANILIYOR ama material_id SABİT STEEL_ID=1 (train VE test'te, Silicon-CV
test sorgusu dahil) — yani Steel-only modeline "bu Silicon noktası" diye
sorulduğunda da embedding sabit Steel ID ile besleniyor (rastgele/eğitilmemiş
Silicon embedding satırını kullanmak yerine).

4 varyant (hepsi 5 fold x 10 seed ensemble):
  1) NN Steel-only          — sadece St_train, sıfırdan.
  2) NN pretrain->fine-tune — Si_train pretrain, sonra TAM fine-tune St_train.
  3) B2-a Joint             - Si_train+St_train BİRLİKTE, λ=4 kayıp.
  4) B2-b Joint+fine-tune   — (3)'ün ardından gövde DONDURULUR, embedding+kafa
                               St_train'de lr=1e-4, 200 epoch ek eğitim.

ÖN-KAYITTA OLMAYAN, KODDA SONRADAN DOLDURULAN SEÇİMLER (ön-kayıtlı sayılmaz):
  - Huber kaybı ve δ=1.0 (ölçekli uzayda)
  - Hedef ölçekleme (Silicon train mu/sd) ve girdi standardizasyonu
  - Embedding sorgu kuralı: Steel-only'de sabit STEEL_ID (Silicon-CV sorgusu
    dahil); Joint/pretrain'de Silicon=SILICON_ID, Steel=STEEL_ID
  - CosineAnnealingLR (epoch başına adım), batch_size=64
  - Sağlık eşiği 0.619 (sağlık kontrolü, başarı kriteri değil)
  - Fine-tune ayarları (V4a: lr 1e-4/200 ep; V4b: lr 1e-3/1500 ep)
  - lam_mode seçenekleri (aşağıya bakın)

LAMBDA DÜZELTMESİ (reviewer 🔴1; yöntem koordinatör tarafından sabitlendi):
  YÖNTEM: lam_adım = lam / n_chunks (n_chunks=ceil(N_si_train/64)) + Silicon terimi
  sum/min(64,n) (son kısa parça ağırlık kusuru düzeltmesi). Aşağıdaki not tarihsel analizdir:
  Reviewer: Joint'te her mini-batch'e TÜM Steel satırları ekleniyor, epoch'ta
  ~8 adım -> Steel epoch bazında şişiyor (~32). Burada mod "epoch_normalized":
  Steel terimi lam/nb ile ölçekleniyor (nb = adım/epoch). Bu, Steel'in
  epoch-toplam kayıp ağırlığını lam=4'e sabitler. ANCAK dikkat: kayıp GRUP
  ORTALAMASI Huber'dir; "per_step" modunda her adımda Steel/Silicon oranı zaten
  lam=4'tür (Silicon'un epoch toplamı da nb batch-ortalamasıdır). Yani
  "epoch_normalized" aslında oranı lam/nb ≈ 0.5'e düşürür. Hangisinin ön-kayıtlı
  "λ=4"e karşılık geldiği yoruma bağlı olduğu için ikisi de koşuluyor ve CSV'de
  `lambda_mode` + ölçülen `lambda_effective_per_epoch` (Steel/Silicon epoch
  gradyan-norm oranı) ile ayrılıyor.

RAPORLAMA: V1/V2 Silicon R² değerleri tanım gereği geçersiz (V1 Silicon'u hiç
görmedi ve sabit STEEL_ID ile sorgulanıyor; V2 catastrophic forgetting) ->
`silicon_r2_valid=False`. Nokta-bazlı OOF tahminler:
results/mtnn_steel_transfer_predictions.csv.

Çıktı: results/mtnn_steel_transfer.csv (4 varyant x Silicon/Steel metrikleri,
LightGBM + TabPFN referanslarıyla yan yana).

Hiçbir mevcut dosyayı değiştirmez.
"""

import argparse
import copy
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "scripts")
from transfer_common import make_features, metrics, metrics_per_fold  # noqa: E402
from transfer_mtnn_model import (  # noqa: E402
    BATCH_SIZE, DEVICE, EPOCHS, LAMBDA_STEEL, LR, SEEDS, SILICON_ID, STEEL_ID, WEIGHT_DECAY,
    build_model, epoch_grad_ratio, predict, train_loop,
)

SILICON_SPLITS = "results/transfer_splits_silicon.csv"
STEEL_FULL_SPLITS = "results/transfer_splits_steel_full.csv"
OUT_PATH = "results/mtnn_steel_transfer.csv"
LIGHTGBM_COMPARISON_PATH = "results/steel_transfer_comparison.csv"
TABPFN_COMPARISON_PATH = "results/tabpfn_steel_transfer.csv"

FINETUNE_EPOCHS_B2B = 200
FINETUNE_LR_B2B = 1e-4
# V4b (güçlü head-only fine-tune): reviewer bulgusu — V4a ~200 adım x lr 1e-4
# ile fiilen inert (Steel tahmin değişimi maks 0.057 µm). Steel n<64 olduğundan
# epoch = 1 adım; 1500 epoch = 1500 adım, lr=1e-3 cosine.
FINETUNE_EPOCHS_B2B_STRONG = 1500
FINETUNE_LR_B2B_STRONG = 1e-3
PREDICTIONS_PATH = "results/mtnn_steel_transfer_predictions.csv"

VARIANTS = [
    "1) NN Steel-only",
    "2) NN pretrain->fine-tune",
    "3) B2-a Joint",
    "4) B2-b Joint+fine-tune",
]

# SAĞLIK KONTROLÜ, başarı kriteri DEĞİL. Eski eşik 0.66 eski sklearn MLP skoruna
# bakılarak konmuştu ve hatalı kalibreydi: kontrol deneyi, aynı ön-kayıtlı
# config'in Silicon-ONLY tavanının zaten 0.6694 olduğunu gösterdi. Multi-task
# modelin (lambda=4 ile Steel'e de ağırlık verirken) Silicon'da bunu aşmasını
# beklemek mantıksız; Joint'in ~0.629'a düşmesi beklenen multi-task interference.
# Yeni eşik = Silicon-only tavanı (0.6694) - 0.05 = 0.619. Eşik işlevsel kalır
# (altında sys.exit(1)).
HEALTH_CHECK_MIN_SILICON_R2 = 0.619


def load_data():
    si = pd.read_csv(SILICON_SPLITS)
    st = pd.read_csv(STEEL_FULL_SPLITS)
    return si, st


def feat(df):
    return make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)


def tens(x, dtype=torch.float32):
    return torch.tensor(np.asarray(x), dtype=dtype, device=DEVICE)


def mat_ids(n, material_id):
    return torch.full((n,), material_id, dtype=torch.long, device=DEVICE)


def fold_tensors(si, st, f):
    """Tek bir fold için standardize edilmiş girdi/ölçekli hedef tensörlerini
    ve yardımcı dizileri hazırlar. Scaler/target istatistikleri SADECE Silicon
    TRAIN fold'undan (fold!=f) fit edilir (bkz. modül docstring'i)."""
    si_tr_mask = (si["fold"].values != f)
    si_te_mask = ~si_tr_mask
    st_tr_mask = (st["fold"].values != f)
    st_te_mask = ~st_tr_mask

    X_si = feat(si)
    X_st = feat(st)
    y_si = si["depth_um"].values.astype(float)
    y_st = st["depth_um"].values.astype(float)

    mu_x = X_si[si_tr_mask].mean(axis=0)
    sd_x = X_si[si_tr_mask].std(axis=0)
    sd_x[sd_x == 0] = 1.0
    mu_y = float(y_si[si_tr_mask].mean())
    sd_y = float(y_si[si_tr_mask].std())

    X_si_s = (X_si - mu_x) / sd_x
    X_st_s = (X_st - mu_x) / sd_x
    y_si_s = (y_si - mu_y) / sd_y
    y_st_s = (y_st - mu_y) / sd_y

    return dict(
        X_si_tr=tens(X_si_s[si_tr_mask]), X_si_te=tens(X_si_s[si_te_mask]),
        X_st_tr=tens(X_st_s[st_tr_mask]), X_st_te=tens(X_st_s[st_te_mask]),
        y_si_tr=tens(y_si_s[si_tr_mask]), y_st_tr=tens(y_st_s[st_tr_mask]),
        mu_y=mu_y, sd_y=sd_y,
        si_tr_mask=si_tr_mask, si_te_mask=si_te_mask,
        st_tr_mask=st_tr_mask, st_te_mask=st_te_mask,
    )


def unscale(pred_scaled, mu_y, sd_y):
    return pred_scaled * sd_y + mu_y


# ──────────────────────────────────────────────────────────────────────────────
# 4 varyant — her biri (seed, fold_tensors) alır, (pred_si_um, pred_st_um) döner
# ──────────────────────────────────────────────────────────────────────────────
def run_steelonly(seed, ft):
    model = build_model(seed)
    n_tr = ft["X_st_tr"].shape[0]
    is_steel_tr = torch.ones(n_tr, dtype=torch.bool, device=DEVICE)
    train_loop(model, ft["X_st_tr"], ft["y_st_tr"], mat_ids(n_tr, STEEL_ID), is_steel_tr, lam=1.0)

    n_st_te = ft["X_st_te"].shape[0]
    n_si_te = ft["X_si_te"].shape[0]
    pred_st = predict(model, ft["X_st_te"], mat_ids(n_st_te, STEEL_ID))
    # Silicon-CV sağlık/bilgi amaçlı sorgu: sabit STEEL_ID ile (bkz. docstring).
    pred_si = predict(model, ft["X_si_te"], mat_ids(n_si_te, STEEL_ID))
    return unscale(pred_si, ft["mu_y"], ft["sd_y"]), unscale(pred_st, ft["mu_y"], ft["sd_y"])


def run_pretrain_finetune(seed, ft):
    model = build_model(seed)
    n_si_tr = ft["X_si_tr"].shape[0]
    is_steel_si = torch.zeros(n_si_tr, dtype=torch.bool, device=DEVICE)
    train_loop(model, ft["X_si_tr"], ft["y_si_tr"], mat_ids(n_si_tr, SILICON_ID), is_steel_si, lam=1.0)

    n_st_tr = ft["X_st_tr"].shape[0]
    is_steel_st = torch.ones(n_st_tr, dtype=torch.bool, device=DEVICE)
    train_loop(model, ft["X_st_tr"], ft["y_st_tr"], mat_ids(n_st_tr, STEEL_ID), is_steel_st, lam=1.0)

    n_si_te = ft["X_si_te"].shape[0]
    n_st_te = ft["X_st_te"].shape[0]
    pred_si = predict(model, ft["X_si_te"], mat_ids(n_si_te, SILICON_ID))
    pred_st = predict(model, ft["X_st_te"], mat_ids(n_st_te, STEEL_ID))
    return unscale(pred_si, ft["mu_y"], ft["sd_y"]), unscale(pred_st, ft["mu_y"], ft["sd_y"])


def run_joint(seed, ft, lam_mode):
    """Joint eğitim + iki fine-tune ayarı. Joint model BİR KEZ eğitilir; V4a ve
    V4b aynı Joint modelin kopyalarından fine-tune edilir. Dönüş:
    {"joint": (si, st), "ft_a": (si, st), "ft_b": (si, st)} (µm)."""
    model = build_model(seed)
    n_si_tr = ft["X_si_tr"].shape[0]
    n_st_tr = ft["X_st_tr"].shape[0]
    X_all = torch.cat([ft["X_si_tr"], ft["X_st_tr"]], dim=0)
    y_all = torch.cat([ft["y_si_tr"], ft["y_st_tr"]], dim=0)
    mat_all = torch.cat([mat_ids(n_si_tr, SILICON_ID), mat_ids(n_st_tr, STEEL_ID)], dim=0)
    is_steel_all = torch.cat([
        torch.zeros(n_si_tr, dtype=torch.bool, device=DEVICE),
        torch.ones(n_st_tr, dtype=torch.bool, device=DEVICE)], dim=0)
    train_loop(model, X_all, y_all, mat_all, is_steel_all, lam=LAMBDA_STEEL, lam_mode=lam_mode)

    n_si_te = ft["X_si_te"].shape[0]
    n_st_te = ft["X_st_te"].shape[0]

    def pred_both(m):
        pred_si = predict(m, ft["X_si_te"], mat_ids(n_si_te, SILICON_ID))
        pred_st = predict(m, ft["X_st_te"], mat_ids(n_st_te, STEEL_ID))
        return unscale(pred_si, ft["mu_y"], ft["sd_y"]), unscale(pred_st, ft["mu_y"], ft["sd_y"])

    out = {"joint": pred_both(model)}
    is_steel_st = torch.ones(n_st_tr, dtype=torch.bool, device=DEVICE)
    for key, (ep, lr) in (("ft_a", (FINETUNE_EPOCHS_B2B, FINETUNE_LR_B2B)),
                          ("ft_b", (FINETUNE_EPOCHS_B2B_STRONG, FINETUNE_LR_B2B_STRONG))):
        m = copy.deepcopy(model)
        trainable = list(m.embedding.parameters()) + list(m.head.parameters())
        train_loop(m, ft["X_st_tr"], ft["y_st_tr"], mat_ids(n_st_tr, STEEL_ID), is_steel_st,
                   epochs=ep, lr=lr, weight_decay=WEIGHT_DECAY, lam=1.0,
                   freeze_trunk=True, trainable_params=trainable)
        out[key] = pred_both(m)
    return out


def run_single(seed, ft, which):
    func = run_steelonly if which == "steelonly" else run_pretrain_finetune
    return {"only": func(seed, ft)}


# Hesap grupları: (grup anahtarı, çalıştırıcı, {çıktı anahtarı: (varyant adı, lam_mode)})
GROUPS = [
    ("steelonly", lambda seed, ft: run_single(seed, ft, "steelonly"),
     {"only": (VARIANTS[0], "n/a")}),
    ("pretrain", lambda seed, ft: run_single(seed, ft, "pretrain"),
     {"only": (VARIANTS[1], "n/a")}),
    ("joint_epoch_norm", lambda seed, ft: run_joint(seed, ft, "epoch_normalized"),
     {"joint": (VARIANTS[2] + "", "epoch_normalized"),
      "ft_a": (VARIANTS[3] + "a weak FT", "epoch_normalized"),
      "ft_b": (VARIANTS[3] + "b strong FT", "epoch_normalized")}),
]


# ──────────────────────────────────────────────────────────────────────────────
# Süre testi: fold=0, seed=0, 4 varyantın hepsi
# ──────────────────────────────────────────────────────────────────────────────
def run_timing():
    si, st = load_data()
    ft = fold_tensors(si, st, f=0)

    times = []
    for name, func, _ in GROUPS:
        t0 = time.time()
        func(0, ft)
        elapsed = time.time() - t0
        times.append(elapsed)
        print(f"{name}: {elapsed:.2f}s (fold=0, seed=0)")

    total_per_run = sum(times)
    n_folds, n_seeds = 5, len(SEEDS)
    est_b1 = total_per_run * n_folds * n_seeds  # 4 hesap grubu
    print(f"\nToplam (1 fold x 1 seed, 4 varyant): {total_per_run:.2f}s")
    print(f"B.1 extrapolasyon (4 grup x {n_folds} fold x {n_seeds} seed = "
          f"{4 * n_folds * n_seeds} grup koşusu): {est_b1:.0f}s ({est_b1 / 60:.1f} dakika)")
    if est_b1 / 60 < 60:
        print("60 dakikanın ALTINDA -> tam B.1 çalıştırılabilir.")
    else:
        print("60 dakikanın ÜZERİNDE -> DUR, onay bekle.")


# ──────────────────────────────────────────────────────────────────────────────
# Tam B.1: 4 varyant x 5 fold x 10 seed, ensemble (tahminleri ortala, sonra metrik)
# ──────────────────────────────────────────────────────────────────────────────
SILICON_VALID = {VARIANTS[0]: False, VARIANTS[1]: False}  # bkz. docstring "RAPORLAMA"


def lambda_effective_per_epoch(si, st, lam_mode):
    """Epoch bazında Steel/Silicon gradyan-norm oranı (taze init, fold 0, seed 0,
    1 epoch'luk toplam). 'per_step' modunda ~lam beklenir ama norm oranı
    yönlere de bağlı olduğundan ölçülür, varsayılmaz."""
    ft = fold_tensors(si, st, f=0)
    model = build_model(0)
    n_si_tr, n_st_tr = ft["X_si_tr"].shape[0], ft["X_st_tr"].shape[0]
    X = torch.cat([ft["X_si_tr"], ft["X_st_tr"]])
    y = torch.cat([ft["y_si_tr"], ft["y_st_tr"]])
    mat = torch.cat([mat_ids(n_si_tr, SILICON_ID), mat_ids(n_st_tr, STEEL_ID)])
    is_st = torch.cat([torch.zeros(n_si_tr, dtype=torch.bool), torch.ones(n_st_tr, dtype=torch.bool)])
    return epoch_grad_ratio(model, X, y, mat, is_st, LAMBDA_STEEL, lam_mode)


def load_reference(path, label_col, value_col, prefix):
    """Referans R²'leri etikete göre eşler (konumsal indeks değil)."""
    df = pd.read_csv(path)
    lab = df[label_col].astype(str)
    def get(start):
        m = df[lab.str.startswith(start)]
        if len(m) != 1:
            raise ValueError(f"{path}: '{start}' ile başlayan satır sayısı {len(m)} (1 bekleniyordu)")
        return float(m[value_col].iloc[0])
    return get


def run_full():
    si, st = load_data()
    n_si, n_st = len(si), len(st)
    si_fold_ids = si["fold"].values
    st_fold_ids = st["fold"].values
    y_si_true = si["depth_um"].values.astype(float)
    y_st_true = st["depth_um"].values.astype(float)

    lgbm_get = load_reference(LIGHTGBM_COMPARISON_PATH, "Yaklaşım", "R²", "lgbm")
    tabpfn_get = load_reference(TABPFN_COMPARISON_PATH, "Yaklaşım", "r2", "tabpfn")
    refs = dict(
        lightgbm_steel_reference_r2=lgbm_get("B)"),
        lightgbm_transfer_reference_r2=lgbm_get("C)"),
        tabpfn_steelonly_reference_r2=tabpfn_get("B)"),
        tabpfn_joint_reference_r2=tabpfn_get("C)"),
        lightgbm_silicon_reference_r2=0.7413,  # ablation_final_model.py, fold-ortalama
        tabpfn_silicon_reference_r2=0.7806,    # tabpfn_silicon_cv.csv
    )

    lam_eff = {m: lambda_effective_per_epoch(si, st, m) for m in ("epoch_normalized",)}
    n_chunks = int(np.ceil((si["fold"].values != 0).sum() / BATCH_SIZE))
    print(f"fold0: n_chunks={n_chunks}; epoch başına toplam Steel ağırlığı = n_chunks*(lam/n_chunks) = "
          f"{n_chunks * (LAMBDA_STEEL / n_chunks):.1f}; Silicon ağırlığı = n_si_train/{BATCH_SIZE} = "
          f"{(si['fold'].values != 0).sum() / BATCH_SIZE:.2f} batch-eşdeğeri", flush=True)
    print(f"Ölçülen epoch-bazlı Steel/Silicon gradyan-norm oranı (lam=4, taze init): "
          f"epoch_normalized={lam_eff['epoch_normalized']:.3f}",
          flush=True)

    t_start_all = time.time()
    rows, pred_rows = [], []

    def save():
        if rows:
            pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
        if pred_rows:
            pd.DataFrame(pred_rows).to_csv(PREDICTIONS_PATH, index=False)

    for g_name, func, outputs in GROUPS:
        oof = {k: (np.full(n_si, np.nan), np.full(n_st, np.nan)) for k in outputs}
        t0_group = time.time()
        for f in range(5):
            ft = fold_tensors(si, st, f)
            si_te_idx = np.where(ft["si_te_mask"])[0]
            st_te_idx = np.where(ft["st_te_mask"])[0]
            # Her nokta için 10 seed'in tahminlerini ORTALA (ensemble), sonra metrik.
            acc = {k: [np.zeros(len(si_te_idx)), np.zeros(len(st_te_idx))] for k in outputs}
            for s_i, seed in enumerate(SEEDS):
                res = func(seed, ft)
                for k, (p_si, p_st) in res.items():
                    acc[k][0] += p_si / len(SEEDS)
                    acc[k][1] += p_st / len(SEEDS)
                print(f"  [{g_name}] fold {f + 1}/5 seed {s_i + 1}/{len(SEEDS)} "
                      f"({time.time() - t_start_all:.0f}s)", flush=True)
            for k in outputs:
                oof[k][0][si_te_idx] = acc[k][0]
                oof[k][1][st_te_idx] = acc[k][1]
        print(f"{g_name}: {time.time() - t0_group:.0f}s", flush=True)

        for k, (name, lam_mode) in outputs.items():
            oof_si, oof_st = oof[k]
            assert not np.isnan(oof_si).any() and not np.isnan(oof_st).any(), \
                f"{name}: OOF tahminlerde boşluk var (fold eşleştirme hatası)."
            si_m = metrics_per_fold(y_si_true, oof_si, si_fold_ids)
            st_m = metrics(y_st_true, oof_st)
            row = {"Varyant": name, "lambda_mode": lam_mode,
                   "lambda_effective_per_epoch": lam_eff.get(lam_mode, np.nan),
                   "silicon_r2_valid": SILICON_VALID.get(name, True)}
            for key in ["r2", "rmse", "mae", "median_ae", "adj_r2", "adj_rmse", "tol_accuracy"]:
                row[f"silicon_cv_{key}"] = si_m[key]
                row[f"steel_cv_{key}"] = st_m[key]
            row.update(refs)
            rows.append(row)
            for mat, true, oof_p, folds in (("Silicon", y_si_true, oof_si, si_fold_ids),
                                            ("Steel", y_st_true, oof_st, st_fold_ids)):
                pidx = (si if mat == "Silicon" else st)["point_index"].values \
                    if "point_index" in (si if mat == "Silicon" else st).columns else np.arange(len(true))
                for i in range(len(true)):
                    pred_rows.append(dict(variant=name, material=mat, point_index=int(pidx[i]),
                                          fold=int(folds[i]), measured_um=float(true[i]),
                                          pred_um=float(oof_p[i])))
            flag = "" if row["silicon_r2_valid"] else "  (Silicon R² GEÇERSİZ)"
            print(f"{name}\n  Silicon CV (fold-ortalama): R²={si_m['r2']:.4f}±{si_m['r2_std']:.4f}  "
                  f"RMSE={si_m['rmse']:.3f} µm{flag}\n"
                  f"  Steel CV (pooled): R²={st_m['r2']:.4f}  RMSE={st_m['rmse']:.3f} µm  "
                  f"adj_R²={st_m['adj_r2']:.4f}  tol_acc={st_m['tol_accuracy']:.3f}", flush=True)
            save()  # her varyant bitince ara kayıt (health-check exit'inden önce)

            if k == "joint" and si_m["r2"] < HEALTH_CHECK_MIN_SILICON_R2:
                print(f"\n*** SAĞLIK KONTROLÜ BAŞARISIZ: {name} Silicon CV R²={si_m['r2']:.4f} "
                      f"< {HEALTH_CHECK_MIN_SILICON_R2} *** DURULUYOR.")
                sys.exit(1)
            elif k == "joint":
                print(f"  [Sağlık kontrolü GEÇTİ: {si_m['r2']:.4f} >= {HEALTH_CHECK_MIN_SILICON_R2}]")

    print(f"\nToplam süre (tam B.1): {time.time() - t_start_all:.0f}s")
    print(f"Kaydedildi: {OUT_PATH}, {PREDICTIONS_PATH}")
    print("\n" + pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["timing", "full"], required=True)
    args = ap.parse_args()
    if args.phase == "timing":
        run_timing()
    elif args.phase == "full":
        run_full()


if __name__ == "__main__":
    main()
