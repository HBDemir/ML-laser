#!/usr/bin/env python3
"""
Steel Örnek Sayısı Taraması — Transfer Ne Zaman Anlamlı Hale Geliyor?
=======================================================================
    python scripts/ablation_steel_transfer_sample_size.py

Soru: 44 Steel noktasından geriye doğru azaltarak gidersek (her adımda ELDE
KALAN noktalar "en anlamlı"/en bilgilendirici olacak şekilde seçilirse),
hangi eğitim-örneği sayısında transfer (Silicon-booster üzerine continued
boosting) steel-only'yi (sıfırdan eğitim) gerçekten ve anlamlı şekilde
geçmeye başlıyor?

İki eğri karşılaştırılıyor:
  1) "Bilgilendirici sıra" (deterministik) — tüm 44 nokta, kapsama-maksimize
     (farthest-point) algoritmasıyla "en çekirdek" noktadan başlayarak tam
     bir sıraya diziliyor. n azaldıkça sıranın SONUNDAN nokta atılıyor, yani
     kalan n nokta her zaman o n için seçilebilecek en dağınık/temsili
     küçük-alt-kümedir. Test seti = o adımda dışarıda kalan (44-n) nokta.
  2) "Rastgele" (50 tekrar, stratified) — aynı n değerlerinde, standart
     rastgele train/test bölünmesi; eşleştirilmiş t-testiyle anlamlılık.

Her n için steel-only(n) ve transfer(n) BİREBİR aynı hiperparametre/tur
sayısıyla eğitiliyor (Steel verisine hiç bakılmadan seçilmiş TEK SABİT
konfigürasyon — bkz. aşağı, sızıntısız), tek fark transfer'de
init_model=Silicon-booster.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy import stats as sstats
import warnings
warnings.filterwarnings("ignore")

METADATA_DIR = "data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
]

SILICON_PARAMS = dict(
    objective="regression", learning_rate=0.0327, num_leaves=31, max_depth=-1,
    min_data_in_leaf=13, lambda_l1=1.7202, lambda_l2=1.5597,
    feature_fraction=0.8722, bagging_fraction=0.6158, bagging_freq=1,
    seed=42, verbosity=-1,
)
SILICON_NUM_ROUNDS = 400

N_LIST = [40, 36, 32, 28, 24, 20, 16, 14, 12, 10, 8, 6, 4]
N_RANDOM_REPEATS = 50


# SIZINTISIZ hiperparametreler: önceki sürümde n'e göre 3 kademeli bir şema
# kullanılıyordu, ama bu şemanın sabitleri (learning_rate/num_leaves/tur sayısı)
# daha önce AYRI bir script'te (ablation_steel_transfer.py) 44 Steel noktasının
# TAMAMI üzerinden yapılan küçük taramalarla seçilmişti — yani bu taramanın
# "test" noktalarının bir kısmına, hiperparametre seçilirken dolaylı olarak
# bakılmıştı (klasik hiperparametre sızıntısı). Burada bunun yerine, Steel
# verisine hiç bakılmadan (genel küçük-veri gradient-boosting sağduyusuyla)
# seçilmiş TEK SABİT bir konfigürasyon, tüm n değerlerinde aynen kullanılıyor.
FIXED_PARAMS = dict(
    objective="regression", max_depth=-1, learning_rate=0.05, num_leaves=7,
    min_data_in_leaf=2, lambda_l1=1.0, lambda_l2=1.0,
    feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
    seed=42, verbosity=-1,
)
FIXED_ROUNDS = 100


def params_for_n(n):
    return FIXED_PARAMS, FIXED_ROUNDS


def make_features(scan_speed_arr, pass_count_arr, power_arr):
    return np.column_stack([np.log(scan_speed_arr), pass_count_arr, power_arr])


# ──────────────────────────────────────────────────────────────────────────────
# VERİ
# ──────────────────────────────────────────────────────────────────────────────
frames = []
for f in METADATA_FILES:
    d = pd.read_excel(f"{METADATA_DIR}/{f}")
    d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
           "Sample date", "Sample no"]].copy()
    d.columns = ["material", "power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"]
    frames.append(d)
raw_all = pd.concat(frames, ignore_index=True)
raw_all = raw_all.drop_duplicates(
    subset=["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"], keep="first")


def build_df(material):
    raw = raw_all[raw_all["material"] == material].drop(columns="material")
    return (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
               .agg(depth_um=("depth_um", "mean")))


df_si, df_st = build_df("Silicon Wafer"), build_df("Stainless Steel")
X_si, y_si = make_features(df_si["scan_speed"].values, df_si["pass_count"].values, df_si["power"].values), df_si["depth_um"].values
X_st, y_st = make_features(df_st["scan_speed"].values, df_st["pass_count"].values, df_st["power"].values), df_st["depth_um"].values
# Salt pass_count'a göre stratify etmek yetersiz: pass=10 grubu içinde
# 600-950 mm/s'lik "garip" yüksek-hız alt-bölgesi var (8 nokta, tutarsız
# yüksek derinlikler) ve bu ayrıca stratify edilmezse, n büyüdükçe (test seti
# küçüldükçe) bu birkaç noktanın train'e mi test'e mi düştüğü şansa kalıp R²'yi
# gereksiz yere zıplatıyor. pass=10'u hız bölgesine göre ikiye bölerek 4 katmanlı
# stratify kullanılıyor: "1", "5", "10" (10-550 mm/s), "10_hi" (600-950 mm/s).
pass_labels_st = np.where(
    (df_st["pass_count"].values == 10) & (df_st["scan_speed"].values >= 600),
    "10_hi", df_st["pass_count"].astype(str).values,
)
n_st = len(y_st)
print(f"Silicon: {len(df_si)} nokta  |  Steel: {n_st} nokta")

base_booster = lgb.train(SILICON_PARAMS, lgb.Dataset(X_si, label=y_si), num_boost_round=SILICON_NUM_ROUNDS)

# ──────────────────────────────────────────────────────────────────────────────
# "BİLGİLENDİRİCİ SIRA" — tüm 44 noktanın kapsama-maksimize (farthest-point) dizilimi
# ──────────────────────────────────────────────────────────────────────────────
feat2d_norm = (X_st[:, :2] - X_st[:, :2].min(0)) / (X_st[:, :2].max(0) - X_st[:, :2].min(0))
centroid = feat2d_norm.mean(0)
order = [int(np.argmax(np.linalg.norm(feat2d_norm - centroid, axis=1)))]
remaining = set(range(n_st)) - set(order)
while remaining:
    rem = np.array(sorted(remaining))
    dists = np.min(np.linalg.norm(feat2d_norm[rem][:, None, :] - feat2d_norm[None, order, :], axis=2), axis=1)
    nxt = int(rem[np.argmax(dists)])
    order.append(nxt)
    remaining.discard(nxt)
order = np.array(order)


def fit_predict(train_idx, test_idx, use_init):
    params, rounds = params_for_n(len(train_idx))
    ds = lgb.Dataset(X_st[train_idx], label=y_st[train_idx], free_raw_data=False)
    kwargs = dict(init_model=base_booster) if use_init else {}
    m = lgb.train(params, ds, num_boost_round=rounds, **kwargs)
    return m.predict(X_st[test_idx])


rows_informative = []
for n in N_LIST:
    train_idx = order[:n]
    test_idx = order[n:]
    p_steel = fit_predict(train_idx, test_idx, use_init=False)
    p_trans = fit_predict(train_idx, test_idx, use_init=True)
    y_te = y_st[test_idx]
    rows_informative.append(dict(
        n=n, n_test=len(test_idx),
        r2_steel=r2_score(y_te, p_steel), r2_transfer=r2_score(y_te, p_trans),
        rmse_steel=np.sqrt(np.mean((p_steel - y_te) ** 2)), rmse_transfer=np.sqrt(np.mean((p_trans - y_te) ** 2)),
    ))
df_informative = pd.DataFrame(rows_informative)
df_informative["transfer_daha_iyi"] = df_informative["r2_transfer"] > df_informative["r2_steel"]
print("\n=== Bilgilendirici sıra (deterministik, kapsama-maksimize) ===")
print(df_informative.to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────────
# "RASTGELE" — her n için 50 tekrar, eşleştirilmiş anlamlılık testi
# ──────────────────────────────────────────────────────────────────────────────
rows_random = []
for n in N_LIST:
    r2_s, r2_t, rmse_s, rmse_t = [], [], [], []
    for rep in range(N_RANDOM_REPEATS):
        tr_idx, te_idx = train_test_split(
            np.arange(n_st), train_size=n, stratify=pass_labels_st, random_state=rep)
        p_steel = fit_predict(tr_idx, te_idx, use_init=False)
        p_trans = fit_predict(tr_idx, te_idx, use_init=True)
        y_te = y_st[te_idx]
        r2_s.append(r2_score(y_te, p_steel)); r2_t.append(r2_score(y_te, p_trans))
        rmse_s.append(np.sqrt(np.mean((p_steel - y_te) ** 2))); rmse_t.append(np.sqrt(np.mean((p_trans - y_te) ** 2)))
    r2_s, r2_t, rmse_s, rmse_t = map(np.array, (r2_s, r2_t, rmse_s, rmse_t))
    _, p_rmse = sstats.ttest_rel(rmse_s, rmse_t)
    win_rate = np.mean(rmse_t < rmse_s)
    rows_random.append(dict(
        n=n, r2_steel=r2_s.mean(), r2_steel_std=r2_s.std(), r2_transfer=r2_t.mean(), r2_transfer_std=r2_t.std(),
        rmse_steel=rmse_s.mean(), rmse_transfer=rmse_t.mean(),
        p_value=p_rmse, transfer_win_rate=win_rate,
    ))
df_random = pd.DataFrame(rows_random)
print(f"\n=== Rastgele ({N_RANDOM_REPEATS} tekrar) ===")
print(df_random.to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────────
# CROSSOVER: minimum n — transfer anlamlı ÜSTÜN (p<0.05 VE win-rate>%55 VE R² farkı pozitif)
# ──────────────────────────────────────────────────────────────────────────────
sig = df_random[(df_random["p_value"] < 0.05) & (df_random["transfer_win_rate"] > 0.55) &
                 (df_random["r2_transfer"] > df_random["r2_steel"])]
if len(sig):
    crossover_n = int(sig["n"].max())  # en büyük n'den başlayarak, hangi n'lerde hâlâ anlamlı — en küçük n'yi de bulalım
    crossover_n_min = int(sig["n"].min())
    print(f"\nTransfer'in istatistiksel olarak anlamlı üstün olduğu n değerleri: {sorted(sig['n'].tolist())}")
else:
    crossover_n_min = None
    print("\nHiçbir n'de transfer istatistiksel olarak anlamlı üstün bulunamadı (p<0.05 eşiğiyle).")

df_informative.to_csv("results/steel_transfer_sample_size_informative.csv", index=False)
df_random.to_csv("results/steel_transfer_sample_size_random.csv", index=False)
print("\nKaydedildi: results/steel_transfer_sample_size_informative.csv")
print("Kaydedildi: results/steel_transfer_sample_size_random.csv")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSELLEŞTİRME
# ──────────────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(df_informative["n"], df_informative["r2_steel"], "o-", color="#e07326", label="Steel-only (bilgilendirici sıra)")
ax1.plot(df_informative["n"], df_informative["r2_transfer"], "o-", color="#1f8f7f", label="Transfer (bilgilendirici sıra)")
ax1.plot(df_random["n"], df_random["r2_steel"], "s--", color="#e07326", alpha=0.5, label="Steel-only (rastgele ort.)")
ax1.plot(df_random["n"], df_random["r2_transfer"], "s--", color="#1f8f7f", alpha=0.5, label="Transfer (rastgele ort.)")
ax1.fill_between(df_random["n"], df_random["r2_steel"] - df_random["r2_steel_std"],
                  df_random["r2_steel"] + df_random["r2_steel_std"], color="#e07326", alpha=0.08)
ax1.fill_between(df_random["n"], df_random["r2_transfer"] - df_random["r2_transfer_std"],
                  df_random["r2_transfer"] + df_random["r2_transfer_std"], color="#1f8f7f", alpha=0.08)
ax1.invert_xaxis()
ax1.set_ylim(-1.6, 1.3)
ax1.set_xlabel("Eğitim örneği sayısı n (44'ten geriye)")
ax1.set_ylabel("R² (test)")
ax1.set_title("Örnek sayısına göre R²: steel-only vs transfer")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

ax2.bar(df_random["n"].astype(str), df_random["transfer_win_rate"] * 100,
        color=["#1f8f7f" if p < 0.05 else "#c9c9c9" for p in df_random["p_value"]])
ax2.axhline(50, color="black", lw=0.8, ls="--")
ax2.set_xlabel("Eğitim örneği sayısı n")
ax2.set_ylabel("Transfer'in daha düşük RMSE verdiği tekrar oranı (%)")
ax2.set_title("Transfer kazanma oranı (koyu = p<0.05, anlamlı)")
ax2.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig("process_3/figures/fig23_steel_transfer_sample_size_sweep.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig23_steel_transfer_sample_size_sweep.png")

# ──────────────────────────────────────────────────────────────────────────────
# ASIL SORU: steel-only'yi geçmek değil — transfer'in KENDİ öğrenme eğrisi ne
# zaman platoya oturuyor? Amaç Steel'i modele en az örnekle doğru tanıtmak;
# transfer ile steel-only'nin R²'si eşit olsa bile sorun değil, önemli olan
# transfer'in ulaşabileceği tavana kaç örnekle yaklaşıldığı.
# ──────────────────────────────────────────────────────────────────────────────
FULL_DATA_CEILING_R2 = 0.802  # Bölüm 17 — 44 nokta, 5-fold CV transfer R² (referans tavan)

curve = df_random[df_random["n"] != 40].sort_values("n").reset_index(drop=True).copy()
curve["pct_of_ceiling"] = curve["r2_transfer"] / FULL_DATA_CEILING_R2
curve["marginal_gain_per_point"] = curve["r2_transfer"].diff() / curve["n"].diff()
curve.to_csv("results/steel_transfer_learning_curve.csv", index=False)
print("\nKaydedildi: results/steel_transfer_learning_curve.csv")
print(curve[["n", "r2_transfer", "pct_of_ceiling", "marginal_gain_per_point"]].to_string(index=False))

thresholds = [0.7, 0.8, 0.9]
first_n = {}
for th in thresholds:
    hit = curve[curve["pct_of_ceiling"] >= th]
    first_n[th] = int(hit["n"].min()) if len(hit) else None
print("\nTavanın (R²=0.802) şu yüzdesine ilk ulaşan n:")
for th, n in first_n.items():
    print(f"  %{int(th*100)}  ->  n={n}")

fig4, (ax5, ax6) = plt.subplots(1, 2, figsize=(13, 5))

ax5.plot(curve["n"], curve["r2_transfer"], "o-", color="#1f8f7f", lw=2, label="Transfer R² (rastgele ort.)")
ax5.fill_between(curve["n"], curve["r2_transfer"] - curve["r2_transfer_std"],
                  curve["r2_transfer"] + curve["r2_transfer_std"], color="#1f8f7f", alpha=0.12)
ax5.axhline(FULL_DATA_CEILING_R2, color="black", ls="--", lw=1, label=f"Tam-veri tavanı (R²={FULL_DATA_CEILING_R2})")
for th, c in zip(thresholds, ["#e07326", "#6a3fb5", "#1f8f7f"]):
    ax5.axhline(FULL_DATA_CEILING_R2 * th, color=c, ls=":", lw=0.8, alpha=0.7)
    if first_n[th]:
        ax5.annotate(f"%{int(th*100)} @ n={first_n[th]}", (first_n[th], FULL_DATA_CEILING_R2 * th),
                      textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=c)
ax5.invert_xaxis()
ax5.set_xlabel("Eğitim örneği sayısı n"); ax5.set_ylabel("Transfer R² (test)")
ax5.set_title("Transfer'in öğrenme eğrisi — kaç örnekle tavana yaklaşılıyor?")
ax5.legend(fontsize=8); ax5.grid(alpha=0.3)

ax6.bar(curve["n"].astype(str), curve["marginal_gain_per_point"], color="#3b7dd8")
ax6.axhline(0, color="black", lw=0.8)
ax6.set_xlabel("Eğitim örneği sayısı n"); ax6.set_ylabel("Ek 1 örnek başına marjinal R² kazancı")
ax6.set_title("Marjinal getiri — nerede düzleşiyor?")
ax6.grid(alpha=0.3, axis="y")

fig4.tight_layout()
fig4.savefig("process_3/figures/fig24_steel_transfer_learning_curve.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig24_steel_transfer_learning_curve.png")

print("\nTamamlandı.")
