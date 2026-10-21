#!/usr/bin/env python3
"""
Doğrulama — Dondurulmuş Transfer Split'leri (process_4, Aşama 0.5)
===========================================================================
    python3 scripts/verify_transfer_splits.py

Üç dondurulmuş split dosyasını kullanarak mevcut LightGBM benchmark'larını
YENİDEN HESAPLAR ve şu mevcut (DEĞİŞTİRİLMEYEN) referans dosyalarla karşılaştırır:

  1) results/transfer_splits_steel_fewshot.csv  -> steel-only/transfer n-sweep'i
     (ablation_steel_transfer_sample_size.py, FIXED_PARAMS/FIXED_ROUNDS) yeniden
     üretir; referans: results/steel_transfer_sample_size_random.csv,
     results/steel_transfer_learning_curve.csv.
     Bu referanslar YUVARLANMAMIŞ (tam float) değerler içeriyor -> kabul
     kriteri: fark < 1e-6 (TOL_EXACT).

  2) results/transfer_splits_silicon.csv  -> Silicon FOLD-ORTALAMA CV R²/RMSE'sini
     (ablation_final_model.py, SILICON_TUNED_PARAMS, `metrics_per_fold()` tanımı)
     yeniden üretir; referans: results/tolerance_accuracy_final.csv
     ("CV R² (ham)"=0.7413, "CV RMSE (µm)"=3.416).

  3) results/transfer_splits_steel_full.csv  -> Steel tam-veri (44 nokta) POOLED
     5-fold CV steel-only/transfer R²/RMSE'sini (ablation_steel_transfer.py,
     STEEL_FULL_CV_PARAMS, `metrics()` [pooled] tanımı) yeniden üretir;
     referans: results/steel_transfer_comparison.csv (B/C satırları,
     R²=0.807/0.802).

  (2) ve (3)'ün referansları CSV'de 4 (R²) / 3 (RMSE) ondalığa YUVARLANMIŞ
  olarak saklı — bu dosyalarda tam-hassasiyetli (yuvarlanmamış) bir referans
  YOK, dolayısıyla <1e-6 kıyaslaması bu ikisi için anlamsız/imkansız olurdu.
  Bunun için ayrı, yuvarlama hassasiyetine denk bir tolerans kullanılıyor:
  R² için TOL_R2_ROUNDED4=5e-5 (round-to-4-decimal hata sınırı), RMSE için
  TOL_RMSE_ROUNDED3=5e-4 (round-to-3-decimal hata sınırı). Bu, (1)'deki
  1e-6 kriterinden DAHA GEVŞEK bir tolerans değil — mevcut referans
  dosyasının kendi yuvarlama çözünürlüğü bu; ondan daha sıkı bir kıyaslama
  yapılabilir bir şey ölçmez.

Bu script hiçbir mevcut dosyayı YAZMAZ/ÜZERİNE YAZMAZ — yalnızca YENİ
results/transfer_splits_verification.csv dosyasını üretir ve konsola özet
basar. Herhangi bir kontrol toleransı aşarsa script sys.exit(1) ile çıkar
(CI/otomasyon için başarısızlık net şekilde yakalanabilsin diye).
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score
from scipy import stats as sstats
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, "scripts")
from transfer_common import (  # noqa: E402
    load_raw_all, build_df, make_features, metrics, metrics_per_fold,
    SILICON_PARAMS, SILICON_NUM_ROUNDS, FIXED_PARAMS, FIXED_ROUNDS,
    STEEL_FULL_CV_PARAMS, STEEL_FULL_CV_NUM_ROUNDS, SILICON_TUNED_PARAMS,
    N_LIST, N_RANDOM_REPEATS,
)

FULL_DATA_CEILING_R2 = 0.802  # ablation_steel_transfer_sample_size.py ile aynı referans tavan

TOL_EXACT = 1e-6            # yuvarlanmamış referanslar için (fewshot sweep/curve)
TOL_R2_ROUNDED4 = 5e-5      # round(x, 4) referanslar için (Silicon/Steel-full R²)
TOL_RMSE_ROUNDED3 = 5e-4    # round(x, 3) referanslar için (Silicon/Steel-full RMSE)

any_failure = False

# ──────────────────────────────────────────────────────────────────────────────
# VERİ — transfer_common üzerinden, orijinal script'lerle birebir aynı yükleme
# ──────────────────────────────────────────────────────────────────────────────
raw_all = load_raw_all()
df_si = build_df(raw_all, "Silicon Wafer")
df_st = build_df(raw_all, "Stainless Steel")

X_si = make_features(df_si["scan_speed"].values, df_si["pass_count"].values, df_si["power"].values)
y_si = df_si["depth_um"].values
X_st = make_features(df_st["scan_speed"].values, df_st["pass_count"].values, df_st["power"].values)
y_st = df_st["depth_um"].values
n_st = len(y_st)

base_booster = lgb.train(SILICON_PARAMS, lgb.Dataset(X_si, label=y_si), num_boost_round=SILICON_NUM_ROUNDS)


def fit_predict(train_idx, test_idx, use_init):
    ds = lgb.Dataset(X_st[train_idx], label=y_st[train_idx], free_raw_data=False)
    kwargs = dict(init_model=base_booster) if use_init else {}
    m = lgb.train(FIXED_PARAMS, ds, num_boost_round=FIXED_ROUNDS, **kwargs)
    return m.predict(X_st[test_idx])


# ──────────────────────────────────────────────────────────────────────────────
# DONDURULMUŞ SPLIT'LERİ OKU
# ──────────────────────────────────────────────────────────────────────────────
splits = pd.read_csv("results/transfer_splits_steel_fewshot.csv")
assert set(splits["n"].unique()) == set(N_LIST), "Dondurulmuş split'lerdeki n listesi N_LIST ile uyuşmuyor"

rows_random = []
for n in N_LIST:
    r2_s, r2_t, rmse_s, rmse_t = [], [], [], []
    for rep in range(N_RANDOM_REPEATS):
        sub = splits[(splits["n"] == n) & (splits["rep"] == rep)]
        tr_idx = sub.loc[sub["split"] == "train", "point_index"].to_numpy()
        te_idx = sub.loc[sub["split"] == "test", "point_index"].to_numpy()
        assert len(tr_idx) == n and len(tr_idx) + len(te_idx) == n_st

        p_steel = fit_predict(tr_idx, te_idx, use_init=False)
        p_trans = fit_predict(tr_idx, te_idx, use_init=True)
        y_te = y_st[te_idx]
        r2_s.append(r2_score(y_te, p_steel)); r2_t.append(r2_score(y_te, p_trans))
        rmse_s.append(np.sqrt(np.mean((p_steel - y_te) ** 2)))
        rmse_t.append(np.sqrt(np.mean((p_trans - y_te) ** 2)))
    r2_s, r2_t, rmse_s, rmse_t = map(np.array, (r2_s, r2_t, rmse_s, rmse_t))
    _, p_rmse = sstats.ttest_rel(rmse_s, rmse_t)
    win_rate = np.mean(rmse_t < rmse_s)
    rows_random.append(dict(
        n=n, r2_steel=r2_s.mean(), r2_steel_std=r2_s.std(), r2_transfer=r2_t.mean(), r2_transfer_std=r2_t.std(),
        rmse_steel=rmse_s.mean(), rmse_transfer=rmse_t.mean(),
        p_value=p_rmse, transfer_win_rate=win_rate,
    ))
df_random_recomputed = pd.DataFrame(rows_random)

# ──────────────────────────────────────────────────────────────────────────────
# ÖĞRENME EĞRİSİ (ablation_steel_transfer_sample_size.py ile birebir aynı türetme)
# ──────────────────────────────────────────────────────────────────────────────
curve_recomputed = df_random_recomputed[df_random_recomputed["n"] != 40].sort_values("n").reset_index(drop=True).copy()
curve_recomputed["pct_of_ceiling"] = curve_recomputed["r2_transfer"] / FULL_DATA_CEILING_R2
curve_recomputed["marginal_gain_per_point"] = curve_recomputed["r2_transfer"].diff() / curve_recomputed["n"].diff()

# ──────────────────────────────────────────────────────────────────────────────
# KARŞILAŞTIRMA 1/3 — fewshot n-sweep + öğrenme eğrisi (DEĞİŞTİRİLMİYOR, salt okuma)
# ──────────────────────────────────────────────────────────────────────────────
ref_random = pd.read_csv("results/steel_transfer_sample_size_random.csv").sort_values("n").reset_index(drop=True)
ref_curve = pd.read_csv("results/steel_transfer_learning_curve.csv").sort_values("n").reset_index(drop=True)

report_rows = []
for col in ["r2_steel", "r2_transfer", "rmse_steel", "rmse_transfer", "p_value", "transfer_win_rate"]:
    merged = ref_random[["n", col]].merge(
        df_random_recomputed[["n", col]], on="n", suffixes=("_ref", "_recomputed"))
    assert len(merged) == len(N_LIST), (
        f"random_sweep/{col}: merge sonrası {len(merged)} satır bekleniyordu {len(N_LIST)} "
        f"(bir n kayboldu — inner join sessizce satır düşürmüş olabilir)")
    for _, r in merged.iterrows():
        report_rows.append(dict(
            source="random_sweep", n=int(r["n"]), column=col,
            ref=r[f"{col}_ref"], recomputed=r[f"{col}_recomputed"],
            abs_diff=abs(r[f"{col}_ref"] - r[f"{col}_recomputed"]),
            tolerance=TOL_EXACT,
        ))

n_curve_expected = len(N_LIST) - 1  # n=40 öğrenme eğrisinden filtrelendi
for col in ["r2_steel", "r2_transfer", "rmse_steel", "rmse_transfer", "pct_of_ceiling", "marginal_gain_per_point"]:
    merged = ref_curve[["n", col]].merge(
        curve_recomputed[["n", col]], on="n", suffixes=("_ref", "_recomputed"))
    assert len(merged) == n_curve_expected, (
        f"learning_curve/{col}: merge sonrası {len(merged)} satır bekleniyordu {n_curve_expected}")
    for _, r in merged.iterrows():
        ref_v, rec_v = r[f"{col}_ref"], r[f"{col}_recomputed"]
        abs_diff = abs(ref_v - rec_v) if pd.notna(ref_v) and pd.notna(rec_v) else np.nan
        report_rows.append(dict(
            source="learning_curve", n=int(r["n"]), column=col,
            ref=ref_v, recomputed=rec_v, abs_diff=abs_diff, tolerance=TOL_EXACT,
        ))

# ──────────────────────────────────────────────────────────────────────────────
# KARŞILAŞTIRMA 2/3 — Silicon CV, FOLD-ORTALAMA tanımı (ablation_final_model.py,
# "CV R²={np.mean(cv_r2)}" ile birebir aynı tanım — bkz. transfer_common.metrics_per_fold).
# Referans: results/tolerance_accuracy_final.csv ("CV R² (ham)"=0.7413,
# "CV RMSE (µm)"=3.416) — bu dosyadaki değerler 4/3 ondalığa YUVARLANMIŞ, bu
# yüzden TOL_R2_ROUNDED4 / TOL_RMSE_ROUNDED3 kullanılıyor (bkz. üstteki not).
# ──────────────────────────────────────────────────────────────────────────────
silicon_splits = pd.read_csv("results/transfer_splits_silicon.csv")
assert len(silicon_splits) == len(df_si), "Silicon split satır sayısı df_si ile uyuşmuyor"
fold_si = silicon_splits.sort_values("point_index")["fold"].to_numpy()
assert len(np.unique(fold_si)) == 5, "Silicon split'te 5 fold bekleniyordu"

oof_pred_si = np.zeros(len(y_si))
for f in np.unique(fold_si):
    tr_mask, val_mask = fold_si != f, fold_si == f
    m = LGBMRegressor(**SILICON_TUNED_PARAMS)
    m.fit(X_si[tr_mask], y_si[tr_mask])
    oof_pred_si[val_mask] = m.predict(X_si[val_mask])

silicon_cv_recomputed = metrics_per_fold(y_si, oof_pred_si, fold_si)

ref_tol_silicon = pd.read_csv("results/tolerance_accuracy_final.csv").iloc[0]
silicon_checks = [
    ("r2", ref_tol_silicon["CV R² (ham)"], silicon_cv_recomputed["r2"], TOL_R2_ROUNDED4),
    ("rmse", ref_tol_silicon["CV RMSE (µm)"], silicon_cv_recomputed["rmse"], TOL_RMSE_ROUNDED3),
]
for col, ref_v, rec_v, tol in silicon_checks:
    report_rows.append(dict(
        source="silicon_cv_fold_avg", n=len(df_si), column=col,
        ref=ref_v, recomputed=rec_v, abs_diff=abs(ref_v - rec_v), tolerance=tol,
    ))

# ──────────────────────────────────────────────────────────────────────────────
# KARŞILAŞTIRMA 3/3 — Steel tam-veri (44 nokta) 5-fold CV, POOLED tanımı
# (ablation_steel_transfer.py — tüm fold'ların OOF tahmini birleştirilip TEK
# SEFER metrics() çağrılıyor, bkz. transfer_common.metrics docstring).
# Referans: results/steel_transfer_comparison.csv (B/C satırları).
# ──────────────────────────────────────────────────────────────────────────────
steel_full_splits = pd.read_csv("results/transfer_splits_steel_full.csv")
assert len(steel_full_splits) == len(df_st), "Steel-full split satır sayısı df_st ile uyuşmuyor"
fold_st_full = steel_full_splits.sort_values("point_index")["fold"].to_numpy()
assert len(np.unique(fold_st_full)) == 5, "Steel-full split'te 5 fold bekleniyordu"

pred_steelonly_oof = np.zeros(n_st)
pred_transfer_oof = np.zeros(n_st)
for f in np.unique(fold_st_full):
    tr_mask, val_mask = fold_st_full != f, fold_st_full == f
    ds = lgb.Dataset(X_st[tr_mask], label=y_st[tr_mask], free_raw_data=False)
    m_steelonly = lgb.train(STEEL_FULL_CV_PARAMS, ds, num_boost_round=STEEL_FULL_CV_NUM_ROUNDS)
    pred_steelonly_oof[val_mask] = m_steelonly.predict(X_st[val_mask])
    m_transfer = lgb.train(STEEL_FULL_CV_PARAMS, ds, num_boost_round=STEEL_FULL_CV_NUM_ROUNDS,
                            init_model=base_booster)
    pred_transfer_oof[val_mask] = m_transfer.predict(X_st[val_mask])

steelonly_recomputed = metrics(y_st, pred_steelonly_oof)
transfer_recomputed = metrics(y_st, pred_transfer_oof)

ref_steel_cmp = pd.read_csv("results/steel_transfer_comparison.csv")
ref_steelonly = ref_steel_cmp[ref_steel_cmp["Yaklaşım"].str.startswith("B)")].iloc[0]
ref_transfer = ref_steel_cmp[ref_steel_cmp["Yaklaşım"].str.startswith("C)")].iloc[0]

steel_full_checks = [
    ("steelonly_r2", ref_steelonly["R²"], steelonly_recomputed["r2"], TOL_R2_ROUNDED4),
    ("steelonly_rmse", ref_steelonly["RMSE (µm)"], steelonly_recomputed["rmse"], TOL_RMSE_ROUNDED3),
    ("transfer_r2", ref_transfer["R²"], transfer_recomputed["r2"], TOL_R2_ROUNDED4),
    ("transfer_rmse", ref_transfer["RMSE (µm)"], transfer_recomputed["rmse"], TOL_RMSE_ROUNDED3),
]
for col, ref_v, rec_v, tol in steel_full_checks:
    report_rows.append(dict(
        source="steel_full_cv_pooled", n=n_st, column=col,
        ref=ref_v, recomputed=rec_v, abs_diff=abs(ref_v - rec_v), tolerance=tol,
    ))

# ──────────────────────────────────────────────────────────────────────────────
# RAPOR + KABUL/REDDETME
# ──────────────────────────────────────────────────────────────────────────────
report_df = pd.DataFrame(report_rows)
report_df["pass"] = report_df["abs_diff"].isna() | (report_df["abs_diff"] < report_df["tolerance"])
report_df.to_csv("results/transfer_splits_verification.csv", index=False)
print("Kaydedildi: results/transfer_splits_verification.csv")

for source, tol_desc in [
    ("random_sweep", f"< {TOL_EXACT:.0e} (yuvarlanmamış referans)"),
    ("learning_curve", f"< {TOL_EXACT:.0e} (yuvarlanmamış referans)"),
    ("silicon_cv_fold_avg", "round(4)/round(3) referans çözünürlüğü"),
    ("steel_full_cv_pooled", "round(4)/round(3) referans çözünürlüğü"),
]:
    sub = report_df[report_df["source"] == source]
    max_diff = sub["abs_diff"].max()
    n_fail = (~sub["pass"]).sum()
    print(f"\n=== {source} ({tol_desc}) === satır={len(sub)}  maks|fark|={max_diff:.3e}  BAŞARISIZ={n_fail}")

any_failure = bool((~report_df["pass"]).any())

print(f"\n{'='*70}")
if not any_failure:
    print(f"SONUÇ: Tüm {len(report_df)} satır toleransları karşıladı (fewshot: <1e-6; "
          f"Silicon/Steel-full: referans dosyasının round(4)/round(3) çözünürlüğü içinde). "
          f"DOĞRULAMA BAŞARILI.")
else:
    print("SONUÇ: DOĞRULAMA BAŞARISIZ — aşağıdaki satırlar toleransı aşıyor:")
    print(report_df[~report_df["pass"]].to_string(index=False))
print(f"{'='*70}")

if any_failure:
    sys.exit(1)
