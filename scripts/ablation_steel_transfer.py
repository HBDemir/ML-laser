#!/usr/bin/env python3
"""
Silicon → Stainless Steel Transfer Learning (LightGBM)
========================================================
    python scripts/ablation_steel_transfer.py

Nihai Silicon Wafer modelinin (ablation_final_model.py, tuned LightGBM)
Stainless Steel'e transferi denendi. Steel verisi küçük (44 nokta, tek güç
seviyesi=1.45W, pass=1/5/10) — sıfırdan eğitmek güvenilir olmayabilir;
Silicon'da öğrenilen "hız/pass/güç → derinlik" genel eğilimi faydalı bir
başlangıç noktası olabilir.

Üç yaklaşım, Steel üzerinde stratified 5-fold CV (pass_count'a göre) ile
karşılaştırıldı:
  A) Zero-shot  — yalnız Silicon'la eğitilmiş model, Steel'e hiç dokunmadan uygulanıyor
  B) Steel-only — küçük veri hiperparametreleriyle Steel train-fold'dan sıfırdan eğitim
  C) Transfer   — B) ile BİREBİR aynı hiperparametreler/tur sayısı, tek fark
                  init_model=Silicon-booster ile devam-eğitimi (warm start) —
                  transferin gerçek etkisini izole etmek için B)/C) kasıtlı olarak
                  yalnız bu tek değişkende farklılaşıyor.

SONUÇ (bkz. rapor Bölüm 17): transfer, steel-only'yi geçemedi — 30/50/80/100/150
tur sayılarının hepsinde steel-only tutarlı şekilde daha iyi (küçük ama sistemli
bir fark). Silicon'dan gelen ağaç yapısı Steel'e olumlu bir önyargı değil, hafif
bir olumsuz önyargı getiriyor gibi görünüyor — muhtemelen iki malzemenin
soğurma/yansıma fiziği yeterince farklı olduğundan.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings("ignore")

METADATA_DIR = "data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
]

MEASUREMENT_TOLERANCE_UM = 0.8

# Bölüm 15/16'daki tuned Silicon hiperparametreleri (native LightGBM API'ye çevrildi)
SILICON_PARAMS = dict(
    objective="regression", learning_rate=0.0327, num_leaves=31, max_depth=-1,
    min_data_in_leaf=13, lambda_l1=1.7202, lambda_l2=1.5597,
    feature_fraction=0.8722, bagging_fraction=0.6158, bagging_freq=1,
    seed=42, verbosity=-1,
)
SILICON_NUM_ROUNDS = 400

# Steel için küçük-veri hiperparametreleri (min_data_in_leaf/num_leaves küçültüldü —
# ~35 eğitim noktasıyla Silicon'un min_data_in_leaf=13'ü bölünmeleri aşırı kısıtlardı).
# B) ve C) AYNI hiperparametreleri ve tur sayısını kullanıyor; tek fark C)'de
# init_model=base_booster ile devam-eğitimi (warm start) yapılması — böylece
# transferin gerçek etkisi izole ediliyor. (rounds=50, küçük bir grid-search ile
# 30/50/80/100/150 arasından en iyi bulunan değer.)
STEEL_PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=7, max_depth=-1,
    min_data_in_leaf=3, lambda_l1=0.5, lambda_l2=0.5,
    feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
    seed=42, verbosity=-1,
)
STEEL_NUM_ROUNDS = 50


def make_features(scan_speed_arr, pass_count_arr, power_arr):
    return np.column_stack([np.log(scan_speed_arr), pass_count_arr, power_arr])


# ──────────────────────────────────────────────────────────────────────────────
# VERİ — process_3 ile birebir aynı ("eski veri kazanır" dedup)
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
               .agg(depth_um=("depth_um", "mean"), n_samples=("depth_um", "size")))


df_si = build_df("Silicon Wafer")
df_st = build_df("Stainless Steel")
print(f"Silicon: {len(df_si)} nokta  |  Steel: {len(df_st)} nokta (güç={sorted(df_st['power'].unique())}, "
      f"pass={sorted(df_st['pass_count'].unique())})")

X_si = make_features(df_si["scan_speed"].values, df_si["pass_count"].values, df_si["power"].values)
y_si = df_si["depth_um"].values

X_st = make_features(df_st["scan_speed"].values, df_st["pass_count"].values, df_st["power"].values)
y_st = df_st["depth_um"].values
pass_labels_st = df_st["pass_count"].astype(str).values

# ──────────────────────────────────────────────────────────────────────────────
# A) ZERO-SHOT — yalnız Silicon modeli, Steel'e hiç dokunmadan uygulanıyor
# ──────────────────────────────────────────────────────────────────────────────
si_train = lgb.Dataset(X_si, label=y_si)
base_booster = lgb.train(SILICON_PARAMS, si_train, num_boost_round=SILICON_NUM_ROUNDS)
pred_zeroshot = base_booster.predict(X_st)

# ──────────────────────────────────────────────────────────────────────────────
# B) STEEL-ONLY  &  C) TRANSFER (continued boosting) — 5-fold CV, pass_count'a göre stratified
# ──────────────────────────────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pred_steelonly = np.zeros(len(y_st))
pred_transfer = np.zeros(len(y_st))

for tr_idx, val_idx in cv.split(X_st, pass_labels_st):
    X_tr, y_tr = X_st[tr_idx], y_st[tr_idx]
    X_val = X_st[val_idx]
    steel_train_set = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)

    m_steelonly = lgb.train(STEEL_PARAMS, steel_train_set, num_boost_round=STEEL_NUM_ROUNDS)
    pred_steelonly[val_idx] = m_steelonly.predict(X_val)

    m_transfer = lgb.train(STEEL_PARAMS, steel_train_set, num_boost_round=STEEL_NUM_ROUNDS,
                            init_model=base_booster)
    pred_transfer[val_idx] = m_transfer.predict(X_val)

# ──────────────────────────────────────────────────────────────────────────────
# METRİKLER (ham + Bölüm 16'daki tolerans-düzeltilmiş RMSE/R²)
# ──────────────────────────────────────────────────────────────────────────────
def metrics(y_true, y_pred, label):
    err = y_pred - y_true
    abs_err = np.abs(err)
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = r2_score(y_true, y_pred)
    adj_err = np.maximum(0.0, abs_err - MEASUREMENT_TOLERANCE_UM)
    adj_rmse = np.sqrt(np.mean(adj_err ** 2))
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    adj_r2 = 1 - np.sum(adj_err ** 2) / ss_tot
    tol_acc = (abs_err <= MEASUREMENT_TOLERANCE_UM).mean()
    return {
        "Yaklaşım": label, "R²": round(r2, 4), "RMSE (µm)": round(rmse, 3),
        "Tolerans-düzeltilmiş R²": round(adj_r2, 4),
        "Tolerans-düzeltilmiş RMSE (µm)": round(adj_rmse, 3),
        "Tolerans içi isabet": round(tol_acc, 3),
        "Ort. mutlak hata (µm)": round(abs_err.mean(), 3),
    }


results = pd.DataFrame([
    metrics(y_st, pred_zeroshot, "A) Zero-shot (yalnız Silicon)"),
    metrics(y_st, pred_steelonly, "B) Steel-only (sıfırdan, küçük veri)"),
    metrics(y_st, pred_transfer, "C) Transfer (Silicon→Steel, continued boosting)"),
])
print("\n" + results.to_string(index=False))
results.to_csv("results/steel_transfer_comparison.csv", index=False)
print("\nKaydedildi: results/steel_transfer_comparison.csv")

per_point = pd.DataFrame({
    "power": df_st["power"], "scan_speed": df_st["scan_speed"], "pass_count": df_st["pass_count"],
    "measured_um": y_st, "pred_zeroshot_um": pred_zeroshot, "pred_steelonly_um": pred_steelonly,
    "pred_transfer_um": pred_transfer,
})
per_point.to_csv("results/steel_transfer_predictions.csv", index=False)
print("Kaydedildi: results/steel_transfer_predictions.csv")

# ──────────────────────────────────────────────────────────────────────────────
# GÖRSELLEŞTİRME
# ──────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
preds = [pred_zeroshot, pred_steelonly, pred_transfer]
titles = [
    f"A) Zero-shot\nR²={results.iloc[0]['R²']:.3f}  RMSE={results.iloc[0]['RMSE (µm)']:.2f} µm",
    f"B) Steel-only\nR²={results.iloc[1]['R²']:.3f}  RMSE={results.iloc[1]['RMSE (µm)']:.2f} µm",
    f"C) Transfer\nR²={results.iloc[2]['R²']:.3f}  RMSE={results.iloc[2]['RMSE (µm)']:.2f} µm",
]
colors = ["#3b7dd8", "#e07326", "#1f8f7f"]
lim = [0, max(y_st.max(), max(p.max() for p in preds)) * 1.08]
for ax, pred, title, c in zip(axes, preds, titles, colors):
    ax.scatter(y_st, pred, c=c, s=32, alpha=0.85, edgecolors="white", lw=0.4)
    ax.plot(lim, lim, "k--", lw=1, alpha=0.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Ölçülen derinlik (µm)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Tahmin (µm)")
fig.suptitle("Silicon → Stainless Steel: Zero-shot vs Steel-only vs Transfer (LightGBM)", y=1.03)
fig.tight_layout()
fig.savefig("process_3/figures/fig20_steel_transfer_comparison.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig20_steel_transfer_comparison.png")

# ──────────────────────────────────────────────────────────────────────────────
# AZ-ÖRNEK (FEW-SHOT) REJİMİ — yalnız 10 Steel noktasıyla eğitim
#
# 44 noktalık tam-veri rejiminde transfer işe yaramadı (bkz. yukarı) — ama o
# rejimde steel-only zaten güçlü (problem düşük boyutlu). Asıl soru: veri
# GERÇEKTEN kıtsa (yalnız 10 nokta) transferin faydası ortaya çıkar mı?
# Tek bir rastgele 10-nokta seçimi çok gürültülü olur (10 nokta çok az), o
# yüzden 200 farklı rastgele (pass_count'a göre stratified) 10-train/34-test
# bölünmesi üzerinden EŞLEŞTİRİLMİŞ (paired) karşılaştırma yapılıyor — her
# tekrarda steel-only ve transfer AYNI train/test bölünmesini kullanıyor.
# ──────────────────────────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split
from scipy import stats as sstats

FEWSHOT_N_TRAIN = 10
FEWSHOT_N_REPEATS = 200
FEWSHOT_ROUNDS = 30
FEWSHOT_PARAMS = dict(
    objective="regression", learning_rate=0.1, num_leaves=3, max_depth=-1,
    min_data_in_leaf=2, lambda_l1=1.0, lambda_l2=1.0,
    feature_fraction=1.0, bagging_fraction=1.0, bagging_freq=0,
    seed=42, verbosity=-1,
)

fs_rmse_steel, fs_rmse_transfer = [], []
fs_r2_steel, fs_r2_transfer = [], []
for rep in range(FEWSHOT_N_REPEATS):
    X_tr, X_te, y_tr, y_te, _, _ = train_test_split(
        X_st, y_st, pass_labels_st, train_size=FEWSHOT_N_TRAIN,
        stratify=pass_labels_st, random_state=rep)
    ds = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)

    m_steel = lgb.train(FEWSHOT_PARAMS, ds, num_boost_round=FEWSHOT_ROUNDS)
    pred_steel = m_steel.predict(X_te)
    m_transfer = lgb.train(FEWSHOT_PARAMS, ds, num_boost_round=FEWSHOT_ROUNDS, init_model=base_booster)
    pred_transfer = m_transfer.predict(X_te)

    fs_rmse_steel.append(np.sqrt(np.mean((pred_steel - y_te) ** 2)))
    fs_rmse_transfer.append(np.sqrt(np.mean((pred_transfer - y_te) ** 2)))
    fs_r2_steel.append(r2_score(y_te, pred_steel))
    fs_r2_transfer.append(r2_score(y_te, pred_transfer))

fs_rmse_steel, fs_rmse_transfer = np.array(fs_rmse_steel), np.array(fs_rmse_transfer)
fs_r2_steel, fs_r2_transfer = np.array(fs_r2_steel), np.array(fs_r2_transfer)

t_rmse, p_rmse = sstats.ttest_rel(fs_rmse_steel, fs_rmse_transfer)
t_r2, p_r2 = sstats.ttest_rel(fs_r2_transfer, fs_r2_steel)
win_rate = np.mean(fs_rmse_transfer < fs_rmse_steel)

print(f"\nAz-örnek rejimi (train={FEWSHOT_N_TRAIN}, {FEWSHOT_N_REPEATS} tekrar, stratified):")
print(f"  Steel-only({FEWSHOT_N_TRAIN})  R²={fs_r2_steel.mean():.4f} ± {fs_r2_steel.std():.3f}   "
      f"RMSE={fs_rmse_steel.mean():.3f} µm")
print(f"  Transfer({FEWSHOT_N_TRAIN})    R²={fs_r2_transfer.mean():.4f} ± {fs_r2_transfer.std():.3f}   "
      f"RMSE={fs_rmse_transfer.mean():.3f} µm")
print(f"  Eşleştirilmiş t-testi: RMSE p={p_rmse:.4g}   R² p={p_r2:.4g}   "
      f"(transfer daha düşük RMSE veren tekrar oranı: {win_rate:.1%})")

fewshot_summary = pd.DataFrame([
    {"Yaklaşım": f"Steel-only ({FEWSHOT_N_TRAIN} nokta)", "R² (ort.)": round(fs_r2_steel.mean(), 4),
     "R² (std)": round(fs_r2_steel.std(), 4), "RMSE (ort., µm)": round(fs_rmse_steel.mean(), 3),
     "RMSE (std, µm)": round(fs_rmse_steel.std(), 3)},
    {"Yaklaşım": f"Transfer ({FEWSHOT_N_TRAIN} nokta)", "R² (ort.)": round(fs_r2_transfer.mean(), 4),
     "R² (std)": round(fs_r2_transfer.std(), 4), "RMSE (ort., µm)": round(fs_rmse_transfer.mean(), 3),
     "RMSE (std, µm)": round(fs_rmse_transfer.std(), 3)},
])
fewshot_summary["Eşleştirilmiş t-testi p (RMSE)"] = [np.nan, round(p_rmse, 5)]
fewshot_summary["Transfer kazanma oranı (RMSE)"] = [np.nan, round(win_rate, 3)]
fewshot_summary.to_csv("results/steel_transfer_fewshot_comparison.csv", index=False)
print("Kaydedildi: results/steel_transfer_fewshot_comparison.csv")

fig2, (axb, axd) = plt.subplots(1, 2, figsize=(11, 4.6))
axb.boxplot([fs_r2_steel, fs_r2_transfer], labels=[f"Steel-only\n({FEWSHOT_N_TRAIN} nokta)",
                                                     f"Transfer\n({FEWSHOT_N_TRAIN} nokta)"],
            patch_artist=True, boxprops=dict(facecolor="#e8ecf3"))
axb.set_ylabel("R² (test, 34 nokta)")
axb.set_title(f"Az-örnek rejimi — R² dağılımı ({FEWSHOT_N_REPEATS} tekrar)")
axb.grid(alpha=0.3)

diff = fs_rmse_steel - fs_rmse_transfer
axd.hist(diff, bins=30, color="#1f8f7f", alpha=0.85, edgecolor="white")
axd.axvline(0, color="#c53b3b", ls="--", lw=1.5)
axd.set_xlabel("RMSE farkı: steel-only − transfer (µm)\n(pozitif = transfer daha iyi)")
axd.set_ylabel("Tekrar sayısı")
axd.set_title(f"Eşleştirilmiş RMSE farkı — kazanma oranı %{win_rate*100:.0f}\np={p_rmse:.2g}")
axd.grid(alpha=0.3)

fig2.tight_layout()
fig2.savefig("process_3/figures/fig21_steel_transfer_fewshot.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig21_steel_transfer_fewshot.png")

# ──────────────────────────────────────────────────────────────────────────────
# 10 NOKTAYI NASIL SEÇMELİ? — rastgeleye karşı iki akıllı seçim stratejisi
#
#   1) Kapsama-maksimize (farthest-point sampling): hız/pass uzayını en geniş
#      kaplayan 10 nokta seçiliyor (greedy max-min mesafe, normalize 2D uzayda).
#   2) En-büyük-hata (zero-shot residual): Silicon modelinin Steel'de en çok
#      yanıldığı 10 nokta seçiliyor — fine-tune'a en çok "düzeltme sinyali"
#      bunlar verir (aktif öğrenmedeki "en zor örnek" mantığı).
#
# Her ikisi de deterministik (rastgelelik yok), tek bir train/test bölünmesi.
# ──────────────────────────────────────────────────────────────────────────────
n_st = len(y_st)

def eval_fixed_split(train_idx):
    test_idx = np.setdiff1d(np.arange(n_st), train_idx)
    Xtr, ytr = X_st[train_idx], y_st[train_idx]
    Xte, yte = X_st[test_idx], y_st[test_idx]
    ds = lgb.Dataset(Xtr, label=ytr, free_raw_data=False)
    m_s = lgb.train(FEWSHOT_PARAMS, ds, num_boost_round=FEWSHOT_ROUNDS)
    m_t = lgb.train(FEWSHOT_PARAMS, ds, num_boost_round=FEWSHOT_ROUNDS, init_model=base_booster)
    p_s, p_t = m_s.predict(Xte), m_t.predict(Xte)
    return dict(
        r2_steel=r2_score(yte, p_s), r2_transfer=r2_score(yte, p_t),
        rmse_steel=np.sqrt(np.mean((p_s - yte) ** 2)), rmse_transfer=np.sqrt(np.mean((p_t - yte) ** 2)),
    )

feat2d_norm = (X_st[:, :2] - X_st[:, :2].min(0)) / (X_st[:, :2].max(0) - X_st[:, :2].min(0))
centroid = feat2d_norm.mean(0)
sel = [int(np.argmax(np.linalg.norm(feat2d_norm - centroid, axis=1)))]
for _ in range(FEWSHOT_N_TRAIN - 1):
    dists = np.min(np.linalg.norm(feat2d_norm[:, None, :] - feat2d_norm[None, sel, :], axis=2), axis=1)
    dists[sel] = -1
    sel.append(int(np.argmax(dists)))
coverage_idx = np.array(sel)

pred_zero_all = base_booster.predict(X_st)
residual_idx = np.argsort(-np.abs(pred_zero_all - y_st))[:FEWSHOT_N_TRAIN]

strategy_rows = [{"Strateji": "Rastgele (200 tekrar ortalaması)",
                   "R² steel-only": round(fs_r2_steel.mean(), 4), "R² transfer": round(fs_r2_transfer.mean(), 4),
                   "RMSE steel-only (µm)": round(fs_rmse_steel.mean(), 3),
                   "RMSE transfer (µm)": round(fs_rmse_transfer.mean(), 3)}]
for name, idx in [("Kapsama-maksimize (farthest-point)", coverage_idx),
                   ("En-büyük-hata (zero-shot residual)", residual_idx)]:
    r = eval_fixed_split(idx)
    strategy_rows.append({"Strateji": name, "R² steel-only": round(r["r2_steel"], 4),
                           "R² transfer": round(r["r2_transfer"], 4),
                           "RMSE steel-only (µm)": round(r["rmse_steel"], 3),
                           "RMSE transfer (µm)": round(r["rmse_transfer"], 3)})

strategy_df = pd.DataFrame(strategy_rows)
print("\n10-nokta seçim stratejisi karşılaştırması:")
print(strategy_df.to_string(index=False))
strategy_df.to_csv("results/steel_transfer_selection_strategy.csv", index=False)
print("Kaydedildi: results/steel_transfer_selection_strategy.csv")

fig3, ax3 = plt.subplots(figsize=(9, 5))
x = np.arange(len(strategy_df))
w = 0.35
YMIN = -1.5  # "en-büyük-hata" stratejisindeki steel-only (R²=-22) ekseni bozmasın diye kırpılıyor
vals_s = strategy_df["R² steel-only"].values
vals_t = strategy_df["R² transfer"].values
bars_s = ax3.bar(x - w/2, np.clip(vals_s, YMIN, None), w, label="Steel-only", color="#e07326")
bars_t = ax3.bar(x + w/2, np.clip(vals_t, YMIN, None), w, label="Transfer", color="#1f8f7f")
for bar, v in zip(bars_s, vals_s):
    if v < YMIN:
        ax3.text(bar.get_x() + bar.get_width()/2, YMIN + 0.08, f"R²={v:.1f}\n(ekseni aştı)",
                  ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
ax3.axhline(0, color="black", lw=0.8)
ax3.set_ylim(YMIN, 1.0)
ax3.set_xticks(x); ax3.set_xticklabels(strategy_df["Strateji"], rotation=12, ha="right", fontsize=8)
ax3.set_ylabel("R² (test)")
ax3.set_title("10-nokta seçim stratejisine göre steel-only vs transfer")
ax3.legend(); ax3.grid(alpha=0.3, axis="y")
fig3.tight_layout()
fig3.savefig("process_3/figures/fig22_steel_transfer_selection_strategy.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: process_3/figures/fig22_steel_transfer_selection_strategy.png")

print("\nTamamlandı.")
