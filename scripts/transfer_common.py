#!/usr/bin/env python3
"""
Ortak modül — Silicon → Steel Transfer Learning altyapısı (process_4, Aşama 0)
================================================================================
Bu modül, aşağıdaki script'lerde TEKRARLANAN veri yükleme / özellik / split /
metrik mantığını, DAVRANIŞI BİREBİR KORUYARAK tek bir yerde toplar:
  - scripts/ablation_steel_transfer_sample_size.py  (FIXED_PARAMS, 4-katmanlı
    stratifikasyon pass_labels_st, make_features, build_df, N_LIST, ...)
  - scripts/ablation_final_model.py                  (MEASUREMENT_TOLERANCE_UM,
    tolerans-düzeltilmiş RMSE/R² hesaplama mantığı)
  - scripts/ablation_steel_transfer.py                (Steel 5-fold CV stratifikasyonu,
    SILICON_PARAMS/SILICON_NUM_ROUNDS)

ÖNEMLİ: Bu modül import edildiğinde YAN ETKİ YARATMAZ — hiçbir dosya okumaz,
hiçbir hesaplama yapmaz. Yalnızca fonksiyon/sabit tanımlar. Veri yüklemek için
`load_raw_all()` çağrılmalı.

ÖNEMLİ (metrik tanımı): İki farklı R² tanımı var — `metrics()` (pooled, tüm OOF
tahminler tek dizi olarak bir kez hesaplanır) ve `metrics_per_fold()`
(fold-ortalama, her fold ayrı hesaplanıp ortalanır). Mevcut LightGBM
benchmark'ları bu ikisini FARKLI yerlerde kullanıyor (Silicon CV R²=0.7413 →
fold-ortalama; Steel steel-only/transfer R²=0.807/0.802 → pooled) — detay için
`metrics()` docstring'ine bakın. Aşama A/B'de hangi benchmark'la kıyaslanıyorsa
o tanım kullanılmalı, aksi halde sayılar karşılaştırılabilir olmaz.

    python3 -c "from scripts.transfer_common import load_raw_all, build_df; ..."
veya repo kökünden script içinde:
    import sys; sys.path.insert(0, "scripts")
    from transfer_common import load_raw_all, build_df, make_features, metrics
"""

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# VERİ KAYNAĞI (ablation_steel_transfer_sample_size.py / ablation_final_model.py
# / ablation_steel_transfer.py ile birebir aynı)
# ──────────────────────────────────────────────────────────────────────────────
METADATA_DIR = "data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
    # 21.11.2026 — Titanyum (63 nokta, 1.45 W). Bu dosya process_1-3'teki 8
    # ablation_*.py script'inin kendi listelerine BİLEREK eklenmedi: onlar geçmiş
    # bölümleri yeniden üretiyor ve dosya listeleri dondurulmuş durumda.
    # Burada eklenmesi Silicon/Steel çıktılarını DEĞİŞTİRMEZ (Titanyum satırları
    # build_df(material) ile filtrelenir, dedup anahtarı çakışmaz) — bu iddia
    # scripts/verify_titanium_data.py ile her koşuda yeniden kanıtlanır.
    "16112026_metadata.xlsx",
]

# load_raw_all()'ın Titanyum ÖNCESİ hâli — yalnızca regresyon testi için.
METADATA_FILES_PRE_TITANIUM = [f for f in METADATA_FILES if f != "16112026_metadata.xlsx"]

# 27.11.2026 — DÜZELTİLMİŞ veri listesi (v2). METADATA_FILES (v1) dondurulmuş
# çıktıların kaynağı olduğu için DEĞİŞTİRİLMEDİ; v2 ayrı bir liste.
# Gerekçe: Steel 1.45 W için `21072026_metadata.xlsx` (10–950 mm/s, yalnız pass 10)
# tutarsız bir ölçüm dosyası. Aynı numuneler (aynı Sample date + Sample no) üzerinde
# 16072026'dan ~3.4x, yeni gelen `17072026_metadata.xlsx`'ten ~4.4x yüksek derinlik
# veriyor (pass 10, 600–950 mm/s ortalaması: 87.5 µm vs 19.8 µm). "Hız >= 600'de
# derinlik artıyor" anomalisi bu dosyadan geliyor. v2: 21072026 çıkarıldı,
# 17072026 (600–950 mm/s × pass 1/5/10, 24 satır) eklendi. Diğer dosyalar ve sıra aynı.
METADATA_FILES_V2 = [
    "17072026_metadata.xlsx" if f == "21072026_metadata.xlsx" else f for f in METADATA_FILES
]

# 27.11.2026 — 3-malzemeli eğitim listeleri (Silicon + Steel + Alüminyum; process_6/
# processdiary_6.md §10). Alüminyum 24112026_metadata.xlsx (Material = "Aluminium",
# 64 nokta, 1.45/1.65/1.85 W). 25112026_metadata.xlsx (Steel 1.65/1.85 W) BİLEREK
# hiçbir listede YOK. Mevcut listeler (METADATA_FILES / _V2) DEĞİŞMEDİ.
AL_FILE = "24112026_metadata.xlsx"
METADATA_FILES_3MAT_V1 = METADATA_FILES + [AL_FILE]
METADATA_FILES_3MAT_V2 = METADATA_FILES_V2 + [AL_FILE]

# Ölçüm toleransı (ablation_final_model.py / ablation_steel_transfer.py ile aynı):
# profilometre ölçümünde ~0.8 µm'lik bir hata payı var; |tahmin - ölçüm| <= tolerans
# ise tahmin pratikte doğru sayılır.
MEASUREMENT_TOLERANCE_UM = 0.8

# Silicon'da tuned LightGBM hiperparametreleri (ablation_steel_transfer*.py ile aynı,
# native LightGBM API formunda).
SILICON_PARAMS = dict(
    objective="regression", learning_rate=0.0327, num_leaves=31, max_depth=-1,
    min_data_in_leaf=13, lambda_l1=1.7202, lambda_l2=1.5597,
    feature_fraction=0.8722, bagging_fraction=0.6158, bagging_freq=1,
    seed=42, verbosity=-1,
)
SILICON_NUM_ROUNDS = 400

# Steel üzerinde SIZINTISIZ sabit hiperparametreler (ablation_steel_transfer_sample_size.py
# ile birebir aynı — Steel verisine hiç bakılmadan seçilmiş tek sabit konfigürasyon,
# tüm n değerlerinde aynen kullanılıyor). Yalnızca n-sweep (fewshot) için.
FIXED_PARAMS = dict(
    objective="regression", max_depth=-1, learning_rate=0.05, num_leaves=7,
    min_data_in_leaf=2, lambda_l1=1.0, lambda_l2=1.0,
    feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
    seed=42, verbosity=-1,
)
FIXED_ROUNDS = 100

# Steel TAM VERİ (44 nokta) 5-fold CV hiperparametreleri — ablation_steel_transfer.py
# ile birebir aynı (native LightGBM API). FIXED_PARAMS/FIXED_ROUNDS'tan AYRI bir
# küme: FIXED_PARAMS n-sweep (fewshot) için "sızıntısız" sabit konfigürasyon,
# STEEL_FULL_CV_PARAMS ise tam-veri benchmark'ını (steel-only R²=0.807,
# transfer R²=0.802, bkz. results/steel_transfer_comparison.csv) üreten orijinal
# (daha küçük min_data_in_leaf=3, lambda_l1/l2=0.5, rounds=50) konfigürasyon.
STEEL_FULL_CV_PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=7, max_depth=-1,
    min_data_in_leaf=3, lambda_l1=0.5, lambda_l2=0.5,
    feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
    seed=42, verbosity=-1,
)
STEEL_FULL_CV_NUM_ROUNDS = 50

# Silicon nihai üretim modeli hiperparametreleri — ablation_final_model.py'deki
# TUNED_PARAMS ile birebir aynı DEĞER (sklearn LGBMRegressor API formunda; bu
# modülde kullanılmak üzere BURAYA KOPYALANDI, çünkü ablation_final_model.py'yi
# import etmek tüm script'i çalıştırıp process_3/figures ve results/ altındaki
# dosyaların üzerine yazar — bu kesinlikle yasak). SILICON_PARAMS (yukarıda,
# native lgb.train API'si, warm-start base booster için) ile AYNI hiperparametre
# DEĞERLERİNİ taşır (n_estimators=400=SILICON_NUM_ROUNDS, learning_rate=0.0327,
# vb.) — yalnızca API ismi farklı; Silicon CV R²=0.7413 benchmark'ı bu parametre
# setiyle (LGBMRegressor, sklearn API) üretildi.
SILICON_TUNED_PARAMS = dict(
    n_estimators=400, learning_rate=0.0327, num_leaves=31, max_depth=-1,
    min_child_samples=13, reg_alpha=1.7202, reg_lambda=1.5597,
    colsample_bytree=0.8722, subsample=0.6158, subsample_freq=1,
    random_state=42, verbosity=-1,
)

# ablation_steel_transfer_sample_size.py ile birebir aynı örnek-sayısı taraması sabitleri.
N_LIST = [40, 36, 32, 28, 24, 20, 16, 14, 12, 10, 8, 6, 4]
N_RANDOM_REPEATS = 50


def make_features(scan_speed_arr, pass_count_arr, power_arr):
    """ablation_*.py script'leriyle birebir aynı özellik mantığı."""
    return np.column_stack([np.log(scan_speed_arr), pass_count_arr, power_arr])


def load_raw_all(files=None):
    """Tüm METADATA_FILES'i (files=None) ya da verilen dosya listesini oku + birleştir + dedup et (ablation_*.py ile birebir
    aynı 'eski veri kazanır' dedup mantığı: aynı (material, power, scan_speed,
    pass_count, sample_date, sample_no) kombinasyonunda ilkini tut).

    Yan etkisiz DEĞİLDİR (disk okuması yapar) — bilerek çağrıya bağlı (lazy),
    modül import edildiğinde otomatik ÇALIŞMAZ.
    """
    if files is None:
        files = METADATA_FILES
    frames = []
    for f in files:
        d = pd.read_excel(f"{METADATA_DIR}/{f}")
        d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
               "Sample date", "Sample no"]].copy()
        d.columns = ["material", "power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"]
        frames.append(d)
    raw_all = pd.concat(frames, ignore_index=True)
    raw_all = raw_all.drop_duplicates(
        subset=["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"], keep="first")
    return raw_all


def build_df(raw_all, material):
    """(power, scan_speed, pass_count) başına ortalama depth_um — ablation_*.py
    script'leriyle birebir aynı groupby mantığı."""
    raw = raw_all[raw_all["material"] == material].drop(columns="material")
    return (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
               .agg(depth_um=("depth_um", "mean")))


def pass_labels_steel_fewshot(df_st):
    """ablation_steel_transfer_sample_size.py ile birebir aynı 4-katmanlı
    stratifikasyon: "1"/"5"/"10"/"10_hi" (pass=10 içindeki 600+ mm/s alt-bölgesi
    ayrı katman — bkz. o script'teki gerekçe)."""
    return np.where(
        (df_st["pass_count"].values == 10) & (df_st["scan_speed"].values >= 600),
        "10_hi", df_st["pass_count"].astype(str).values,
    )


def pass_labels_steel_plain(df_st):
    """ablation_steel_transfer.py'deki (tam-veri 5-fold CV) stratifikasyon:
    salt pass_count'a göre (4-katmanlı ayrım YOK)."""
    return df_st["pass_count"].astype(str).values


def metrics(y_true, y_pred, tolerance=MEASUREMENT_TOLERANCE_UM):
    """ablation_final_model.py / ablation_steel_transfer.py'deki tolerans-düzeltilmiş
    RMSE/R² mantığıyla birebir aynı metrik seti. dict döndürür:
      r2, rmse, mae, median_ae, adj_r2, adj_rmse, tol_accuracy

    ÖNEMLİ — İKİ FARKLI R² TANIMI VAR, KARIŞTIRILMAMALI:
    Bu fonksiyon y_true/y_pred'i TEK BİR DİZİ olarak alır ve TEK BİR (pooled) R²
    hesaplar — fold'lara göre ayrıştırma/ortalama YAPMAZ. Mevcut LightGBM
    benchmark'larının HANGİSİ bu tanımla, hangisi "fold-ortalama" (bkz.
    `metrics_per_fold`) tanımıyla üretildiğini bilmek Aşama A/B'de doğru
    kıyaslama için KRİTİK:

      - Silicon CV R²=0.7413 (ablation_final_model.py) → FOLD-ORTALAMA.
        O script 5 fold için ayrı ayrı `r2_score(y[val_idx], y_val)` hesaplayıp
        `np.mean(cv_r2)` alıyor — yani `metrics_per_fold()` tanımı. Bu fonksiyon
        (`metrics`, pooled) ile aynı veriyi hesaplarsanız FARKLI bir sayı
        çıkabilir (farklı fold boyutları/varyansı nedeniyle pooled ve
        fold-ortalama R² genelde örtüşmez).
      - Steel steel-only R²=0.807 / transfer R²=0.802 (ablation_steel_transfer.py)
        → POOLED (bu fonksiyonun tanımı). O script 5 fold'un OOF tahminlerini
        TEK bir diziye topluyor (`pred_steelonly[val_idx] = ...`) ve döngü
        bittikten SONRA, tüm 44 nokta üzerinde TEK SEFER `metrics(y_st,
        pred_steelonly, ...)` çağırıyor — fold başına ayrı r2_score YOK.

    Kısacası: Silicon kıyaslaması için `metrics_per_fold()`, Steel
    steel-only/transfer kıyaslaması için bu `metrics()` (pooled OOF üzerinde)
    kullanılmalı. bkz. scripts/verify_transfer_splits.py — her ikisi de bu
    ayrımla doğrulanıyor.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)

    ss_tot = np.sum((y_true - y_true.mean()) ** 2)

    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = 1.0 - np.sum(err ** 2) / ss_tot if ss_tot > 0 else float("nan")
    mae = float(abs_err.mean())
    median_ae = float(np.median(abs_err))

    # Tolerans-düzeltilmiş: toleransın içindeki fark 0 hata sayılır, yalnızca
    # toleransı AŞAN kısım gerçek hata olarak RMSE/R²'ye girer.
    adj_err = np.maximum(0.0, abs_err - tolerance)
    adj_rmse = float(np.sqrt(np.mean(adj_err ** 2)))
    adj_r2 = 1.0 - np.sum(adj_err ** 2) / ss_tot if ss_tot > 0 else float("nan")

    tol_hit = abs_err <= tolerance
    tol_accuracy = float(tol_hit.mean())

    return {
        "r2": float(r2),
        "rmse": rmse,
        "mae": mae,
        "median_ae": median_ae,
        "adj_r2": float(adj_r2),
        "adj_rmse": adj_rmse,
        "tol_accuracy": tol_accuracy,
    }


def metrics_per_fold(y_true, y_pred, fold_ids, tolerance=MEASUREMENT_TOLERANCE_UM):
    """FOLD-ORTALAMA metrikler — ablation_final_model.py'deki Silicon CV
    R²=0.7413 benchmark'ıyla AYNI tanım (`np.mean(cv_r2)`, satır ~87):
    her fold için AYRI AYRI `metrics()` çağrılır, sonra fold'lar arası
    ortalama + std alınır. `metrics()` (pooled, TEK bir hesap) ile
    KARIŞTIRILMAMALI — bkz. `metrics()` docstring'i.

    Parametreler:
      y_true, y_pred: tüm noktaların (OOF) gerçek/tahmin değerleri.
      fold_ids: her noktaya atanmış fold numarası (örn. dondurulmuş split
        CSV'lerindeki 'fold' sütunu).

    Dönen dict: `metrics()`'in her anahtarı için ortalama (anahtarın kendi adıyla)
    VE std (anahtar + "_std" ile), ayrıca "n_folds".
    Kullanım: Aşama A/B'de Silicon K1 eşiği (CV R²≥0.70) bu fonksiyonla
    hesaplanan "r2" anahtarıyla karşılaştırılmalı.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    fold_ids = np.asarray(fold_ids)

    per_fold_metrics = []
    for f in np.unique(fold_ids):
        mask = fold_ids == f
        per_fold_metrics.append(metrics(y_true[mask], y_pred[mask], tolerance=tolerance))

    keys = per_fold_metrics[0].keys()
    out = {}
    for k in keys:
        vals = np.array([pf[k] for pf in per_fold_metrics])
        out[k] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
    out["n_folds"] = len(per_fold_metrics)
    return out
