#!/usr/bin/env python3
"""
Aşama C (C1 + C2) — Silicon→Steel NN tabanlı transfer: birleşik tablo ve figürler
=================================================================================
    python scripts/fig_process4_transfer_nn.py

C1: results/transfer_nn_comparison.csv  (tüm yaklaşımlar tek tabloda)
C2: process_4/figures/fig25..fig29 (+ _en)  — her figürün TR ve EN versiyonu

Hiçbir model yeniden eğitilmez. Sayılar mevcut results/*.csv dosyalarından gelir;
nokta-bazlı tahminlerden metrik gerekirse transfer_common.metrics() kullanılır.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transfer_common import metrics, N_LIST, MEASUREMENT_TOLERANCE_UM  # noqa: E402

R = "results"
OUT = "process_4/figures"
os.makedirs(OUT, exist_ok=True)

# Ön-kayıtlı eşikler (process_4/processdiary_4.md, K3): tam-veri kolu
K3_R2, K3_ADJ_R2 = 0.807, 0.822
K3_NS = [6, 8, 12, 16]  # az-örnek kontrol noktaları

# Okabe-Ito (renk körlüğü dostu)
C_LGB, C_LGB_SO = "#D55E00", "#E69F00"
C_TAB = "#009E73"
C_MT, C_MT_SO = "#0072B2", "#56B4E9"
C_GREY = "#7f7f7f"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False,
})


# ══════════════════════════════════════════════════════════════════════════════
# C1 — Birleşik tablo
# ══════════════════════════════════════════════════════════════════════════════
def build_table():
    rows = []

    def add(yaklasim, malzeme, varyant, r2, rmse, adj_r2, adj_rmse, tanim, gecerli, kaynak, not_=""):
        rows.append(dict(yaklasim=yaklasim, malzeme=malzeme, varyant=varyant, r2=r2, rmse_um=rmse,
                         adj_r2=adj_r2, adj_rmse_um=adj_rmse, r2_tanimi=tanim,
                         silicon_r2_gecerli=gecerli, kaynak_dosya=kaynak, notlar=not_))

    # LightGBM
    t = pd.read_csv(f"{R}/tolerance_accuracy_final.csv").iloc[0]
    add("LightGBM", "Silicon", "Tuned CV", t["CV R² (ham)"], t["CV RMSE (µm)"],
        t["Tolerans-düzeltilmiş R²"], t["Tolerans-düzeltilmiş RMSE (µm)"], "fold-ortalama", "",
        "tolerance_accuracy_final.csv",
        "r2 ve rmse fold-ortalama; adj_r2/adj_rmse pooled OOF (kaynakta öyle üretilmiş)")
    lg = pd.read_csv(f"{R}/steel_transfer_comparison.csv")
    for (_, r), v in zip(lg.iterrows(), ["Zero-shot", "Steel-only", "Transfer (continued boosting)"]):
        add("LightGBM", "Steel", v, r["R²"], r["RMSE (µm)"], r["Tolerans-düzeltilmiş R²"],
            r["Tolerans-düzeltilmiş RMSE (µm)"], "pooled", "", "steel_transfer_comparison.csv")

    # TabPFN
    s = pd.read_csv(f"{R}/tabpfn_silicon_cv.csv").set_index("fold").loc["mean"]
    add("TabPFN", "Silicon", "CV (5 fold)", s["r2"], s["rmse"], s["adj_r2"], s["adj_rmse"],
        "fold-ortalama", "", "tabpfn_silicon_cv.csv")
    tp = pd.read_csv(f"{R}/tabpfn_steel_transfer.csv")
    for (_, r), v in zip(tp.iterrows(), ["Zero-shot", "Steel-only", "Joint (Silicon+Steel context)"]):
        add("TabPFN", "Steel", v, r["r2"], r["rmse"], r["adj_r2"], r["adj_rmse"], "pooled", "",
            "tabpfn_steel_transfer.csv")

    # Multi-task NN
    mt = pd.read_csv(f"{R}/mtnn_steel_transfer.csv")
    names = ["V1 Steel-only", "V2 Pretrain->FT", "V3 Joint", "V4a Joint+zayif FT", "V4b Joint+guclu FT"]
    for (_, r), v in zip(mt.iterrows(), names):
        ok = bool(r["silicon_r2_valid"])
        note = ("silicon_r2_gecerli yalnız Silicon R²'si için geçerlilik bayrağıdır; Steel R²'yi etkilemez"
                + ("" if ok else "; Silicon R² tanım gereği GEÇERSİZ, kıyaslarda kullanılmamalı"))
        add("Multi-task NN", "Silicon", v, r["silicon_cv_r2"], r["silicon_cv_rmse"], r["silicon_cv_adj_r2"],
            r["silicon_cv_adj_rmse"], "fold-ortalama", ok, "mtnn_steel_transfer.csv", note)
        add("Multi-task NN", "Steel", v, r["steel_cv_r2"], r["steel_cv_rmse"], r["steel_cv_adj_r2"],
            r["steel_cv_adj_rmse"], "pooled", ok, "mtnn_steel_transfer.csv", note)

    df = pd.DataFrame(rows)
    # sıra: yaklaşım -> malzeme (Silicon önce) mantığı eklenme sırasıyla korunur, Steel önce istenirse değil
    df.to_csv(f"{R}/transfer_nn_comparison.csv", index=False)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Az-örnek (few-shot) veri: n × rep başına R²/RMSE, üç yöntem
# ══════════════════════════════════════════════════════════════════════════════
def load_fewshot():
    lg = pd.read_csv(f"{R}/lightgbm_fewshot_raw.csv")
    mt = pd.read_csv(f"{R}/mtnn_fewshot_raw.csv")
    tp = pd.read_csv(f"{R}/tabpfn_predictions.csv")
    recs = []
    for (n, rep), g in tp.groupby(["n", "rep"]):
        so = metrics(g["measured_um"], g["pred_steelonly_um"])
        jo = metrics(g["measured_um"], g["pred_joint_um"])
        recs.append(dict(n=n, rep=rep, r2_tab_steelonly=so["r2"], r2_tab_joint=jo["r2"],
                         rmse_tab_steelonly=so["rmse"], rmse_tab_joint=jo["rmse"]))
    tp_raw = pd.DataFrame(recs)
    df = lg.merge(mt, on=["n", "rep"]).merge(tp_raw, on=["n", "rep"])
    assert len(df) == len(lg) == 650, len(df)

    # Doğrulama: TabPFN agregatı ve t-test p-değeri kayıtlı CSV ile uyuşmalı
    ref = pd.read_csv(f"{R}/tabpfn_steel_fewshot.csv").set_index("n")
    chk = df.groupby("n")["r2_tab_joint"].mean()
    assert np.allclose(chk, ref.loc[chk.index, "tabpfn_joint_r2_mean"], atol=1e-6), "TabPFN R² uyuşmuyor"
    for n, g in df.groupby("n"):
        p = stats.ttest_rel(g["rmse_tab_joint"], g["rmse_transfer"]).pvalue
        assert np.isclose(p, ref.loc[n, "rmse_ttest_p"], rtol=1e-4, atol=1e-12), (n, p)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Metinler (TR / EN)
# ══════════════════════════════════════════════════════════════════════════════
T = {
    "tr": dict(
        n_axis="Eğitimdeki Steel örnek sayısı n (azalan →)", r2_axis="R² (test, 50 tekrar ortalaması)",
        l_lgb="LightGBM transfer", l_lgb_so="LightGBM steel-only", l_tab="TabPFN joint",
        l_mt="MTNN joint", l_mt_so="MTNN steel-only",
        f25_title="Öğrenme eğrisi: n≥12'de LightGBM önde; n≤10'da NN/TabPFN öne geçiyor (MTNN n=6 hariç)",
        k3="K3 kontrol noktası", band="±1 std bandı", clip="Y ekseni kesildi: MTNN joint bandı n=6 ve n=4'te eksen dışına taşıyor (n=6 std = 1.45)",
        f26_title="Tam veri (Steel, 44 nokta): ham ve tolerans-düzeltilmiş R²",
        raw="Ham R²", adj="Tolerans-düzeltilmiş R² (±0.8 µm)", ref_lbl="LightGBM steel-only: 0.807 / 0.822 (K3 eşikleri)",
        f26_y="R² (pooled OOF)", zero="Zero-shot", so="Steel-only", tr_="Transfer", joint="Joint",
        f27_title="Tam veri OOF tahmini vs ölçüm (Steel)", meas="Ölçülen derinlik (µm)", pred="Tahmin (µm)",
        tolband="±0.8 µm ölçüm toleransı", ideal="İdeal (y=x)",
        f27_a="MTNN V2 pretrain→FT", f27_b="LightGBM steel-only",
        f28_title="NN joint vs LightGBM transfer: eşleştirilmiş RMSE testi (50 tekrar)",
        p_axis="p-değeri (eşleştirilmiş t-testi, log)", win_axis="NN'in kazanma oranı\n(RMSE < LightGBM)",
        sig_nn="NN anlamlı iyi (p<0.05)", sig_lgb="LightGBM anlamlı iyi (p<0.05)", ns="Anlamlı fark yok",
        thr="p = 0.05", half="%50", mt_vs="MTNN joint vs LightGBM transfer", tab_vs="TabPFN joint vs LightGBM transfer",
        f29_title="NN'lerin fiziksel kusurları: ıraksayan koşular ve negatif derinlik tahmini",
        scat_lgb="LightGBM transfer", scat_mt="MTNN joint", ok="Normal tahmin",
        neg="Negatif derinlik tahmini", div="Iraksayan koşu (R² < −1)", zero_l="Derinlik = 0",
        f29_bar="Negatif derinlik tahmini oranı", f29_pct="Tahminlerin %'si (16.100 tahmin)",
        bar_sub="(etiket: oran, ıraksayan koşu / 650)", min_="min",
        m_lgb="LGBM\ntransfer", m_lgb_so="LGBM\nsteel-only", m_mt="MTNN\njoint", m_mt_so="MTNN\nsteel-only",
        worst="en kötü: n={n}, rep={rep}\nR²={r2:.2f}, tahmin {pr:.0f} µm",
    ),
    "en": dict(
        n_axis="Steel training samples n (decreasing →)", r2_axis="R² (test, mean of 50 repeats)",
        l_lgb="LightGBM transfer", l_lgb_so="LightGBM steel-only", l_tab="TabPFN joint",
        l_mt="MTNN joint", l_mt_so="MTNN steel-only",
        f25_title="Learning curve: LightGBM leads at n≥12; NN/TabPFN lead at n≤10 (MTNN excepted at n=6)",
        k3="K3 checkpoint", band="±1 std band", clip="Y-axis truncated: the MTNN joint band extends beyond the axis at n=6 and n=4 (n=6 std = 1.45)",
        f26_title="Full data (Steel, 44 points): raw and tolerance-adjusted R²",
        raw="Raw R²", adj="Tolerance-adjusted R² (±0.8 µm)", ref_lbl="LightGBM steel-only: 0.807 / 0.822 (K3 thresholds)",
        f26_y="R² (pooled OOF)", zero="Zero-shot", so="Steel-only", tr_="Transfer", joint="Joint",
        f27_title="Full-data OOF prediction vs measurement (Steel)", meas="Measured depth (µm)", pred="Predicted (µm)",
        tolband="±0.8 µm measurement tolerance", ideal="Ideal (y=x)",
        f27_a="MTNN V2 pretrain→FT", f27_b="LightGBM steel-only",
        f28_title="NN joint vs LightGBM transfer: paired RMSE test (50 repeats)",
        p_axis="p-value (paired t-test, log)", win_axis="NN win rate\n(RMSE < LightGBM)",
        sig_nn="NN significantly better (p<0.05)", sig_lgb="LightGBM significantly better (p<0.05)", ns="No significant difference",
        thr="p = 0.05", half="50%", mt_vs="MTNN joint vs LightGBM transfer", tab_vs="TabPFN joint vs LightGBM transfer",
        f29_title="Physical flaws of the NNs: diverging runs and negative-depth predictions",
        scat_lgb="LightGBM transfer", scat_mt="MTNN joint", ok="Normal prediction",
        neg="Negative-depth prediction", div="Diverged run (R² < −1)", zero_l="Depth = 0",
        f29_bar="Share of negative-depth predictions", f29_pct="% of predictions (16,100 each)",
        bar_sub="(label: share, diverged runs / 650)", min_="min",
        m_lgb="LGBM\ntransfer", m_lgb_so="LGBM\nsteel-only", m_mt="MTNN\njoint", m_mt_so="MTNN\nsteel-only",
        worst="worst: n={n}, rep={rep}\nR²={r2:.2f}, predicted {pr:.0f} µm",
    ),
}


def save(fig, name, lang):
    suffix = "_en" if lang == "en" else ""
    path = f"{OUT}/{name}{suffix}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Kaydedildi:", path)


# ── fig25 ─────────────────────────────────────────────────────────────────────
def fig25(df, lang):
    t = T[lang]
    g = df.groupby("n")
    ns = sorted(df["n"].unique(), reverse=True)
    series = [  # (kolon, etiket, renk, marker, ls, bant?)
        ("r2_transfer", t["l_lgb"], C_LGB, "o", "-", True),
        ("r2_steel", t["l_lgb_so"], C_LGB_SO, "s", "--", False),
        ("r2_tab_joint", t["l_tab"], C_TAB, "^", "-", False),
        ("r2_joint", t["l_mt"], C_MT, "D", "-", True),
        ("r2_steelonly", t["l_mt_so"], C_MT_SO, "v", "--", False),
    ]
    fig, ax = plt.subplots(figsize=(12, 7.2))
    ymin, ymax = -0.6, 1.0
    for n in K3_NS:
        ax.axvline(n, color=C_GREY, ls=":", lw=1.4, zorder=0)
    for col, lab, c, mk, ls, band in series:
        m = g[col].mean().loc[ns]
        s = g[col].std().loc[ns]
        if band:
            ax.fill_between(ns, m - s, m + s, color=c, alpha=0.15, lw=0)
        ax.plot(ns, m, ls, marker=mk, color=c, lw=2.4, ms=7, label=lab)
    ax.set_xlim(max(ns) + 1, min(ns) - 1)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(ns)
    ax.set_xlabel(t["n_axis"]); ax.set_ylabel(t["r2_axis"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(t["f25_title"], pad=34)
    for n in K3_NS:  # etiketler eksen üstünde, verinin dışında
        ax.annotate(f"K3\nn={n}", (n, ymax), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=11, color="#444444")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(color=C_LGB, alpha=0.3), Patch(color=C_MT, alpha=0.3), Line2D([], [], color=C_GREY, ls=":", lw=1.4)]
    labels += [f"{t['l_lgb']} {t['band']}", f"{t['l_mt']} {t['band']}", t["k3"]]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.text(0.01, -0.02, t["clip"], fontsize=10.5, color="#555555", ha="left")
    fig.tight_layout()
    save(fig, "fig25_process4_learning_curve", lang)


# ── fig26 ─────────────────────────────────────────────────────────────────────
def fig26(tab, lang):
    t = T[lang]
    st = tab[tab["malzeme"] == "Steel"].reset_index(drop=True)
    labels = [
        ("LightGBM", f"LightGBM\n{t['zero']}", C_LGB), ("LightGBM", f"LightGBM\n{t['so']}", C_LGB),
        ("LightGBM", f"LightGBM\n{t['tr_']}", C_LGB),
        ("TabPFN", f"TabPFN\n{t['zero']}", C_TAB), ("TabPFN", f"TabPFN\n{t['so']}", C_TAB),
        ("TabPFN", f"TabPFN\n{t['joint']}", C_TAB),
        ("MT", "MTNN\nV1 " + t["so"], C_MT), ("MT", "MTNN\nV2 pretrain→FT", C_MT), ("MT", "MTNN\nV3 " + t["joint"], C_MT),
        ("MT", "MTNN\nV4a weak FT" if lang == "en" else "MTNN\nV4a zayıf FT", C_MT),
        ("MT", "MTNN\nV4b strong FT" if lang == "en" else "MTNN\nV4b güçlü FT", C_MT),
    ]
    assert len(st) == len(labels)
    x = np.arange(len(st)); w = 0.38
    fig, ax = plt.subplots(figsize=(15, 7.5))
    for i, (_, lab, c) in enumerate(labels):
        ax.bar(i - w / 2, st.loc[i, "r2"], w, color=c, alpha=0.95)
        ax.bar(i + w / 2, st.loc[i, "adj_r2"], w, color=c, alpha=0.5, hatch="///", edgecolor="white")
        for dx, v in ((-w / 2, st.loc[i, "r2"]), (w / 2, st.loc[i, "adj_r2"])):
            ax.text(i + dx, (v - 0.025) if v >= 0 else (v - 0.015), f"{v:.3f}", ha="center",
                    va="top", fontsize=11, rotation=90, color="black",
                    bbox=dict(fc="white", ec="none", pad=1, alpha=0.8))
    ax.axhline(K3_R2, color="black", ls="--", lw=1.6)
    ax.axhline(K3_ADJ_R2, color="black", ls=":", lw=1.6)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in labels], fontsize=11)
    ax.set_ylim(-0.45, 1.25)
    ax.set_ylabel(t["f26_y"]); ax.set_title(t["f26_title"])
    ax.grid(axis="x", alpha=0)
    ax.legend([Patch(facecolor=C_GREY, alpha=0.95), Patch(facecolor=C_GREY, alpha=0.5, hatch="///", edgecolor="white"),
               Line2D([], [], color="black", ls="--", lw=1.6), Line2D([], [], color="black", ls=":", lw=1.6)],
              [t["raw"], t["adj"], f"{t['ref_lbl'].split(':')[0]} / K3: R² ≥ {K3_R2}",
               f"{t['ref_lbl'].split(':')[0]} / K3: adj. R² ≥ {K3_ADJ_R2}" if lang == "en"
               else f"{t['ref_lbl'].split(':')[0]} / K3: düz. R² ≥ {K3_ADJ_R2}"],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "fig26_process4_fulldata_comparison", lang)


# ── fig27 ─────────────────────────────────────────────────────────────────────
def fig27(lang):
    t = T[lang]
    mp = pd.read_csv(f"{R}/mtnn_steel_transfer_predictions.csv")
    mp = mp[(mp["variant"] == "2) NN pretrain->fine-tune") & (mp["material"] == "Steel")]
    lp = pd.read_csv(f"{R}/steel_transfer_predictions.csv")
    panels = [(t["f27_a"], mp["measured_um"].values, mp["pred_um"].values, C_MT),
              (t["f27_b"], lp["measured_um"].values, lp["pred_steelonly_um"].values, C_LGB)]
    hi = 125
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), sharex=True, sharey=True)
    xs = np.array([0, hi])
    for ax, (title, y, p, c) in zip(axes, panels):
        m = metrics(y, p)
        ax.fill_between(xs, xs - MEASUREMENT_TOLERANCE_UM, xs + MEASUREMENT_TOLERANCE_UM, color=C_GREY, alpha=0.35, lw=0,
                        label=t["tolband"])
        ax.plot(xs, xs, color="black", lw=1.2, label=t["ideal"])
        ax.scatter(y, p, s=60, color=c, edgecolor="white", lw=0.8, zorder=3)
        ax.set_title(f"{title}\nR² = {m['r2']:.4f}, RMSE = {m['rmse']:.2f} µm")
        ax.set_xlabel(t["meas"]); ax.set_xlim(-3, hi); ax.set_ylim(-3, hi)
        ax.set_aspect("equal")
    axes[0].set_ylabel(t["pred"])
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.suptitle(t["f27_title"], fontsize=16, y=1.02)
    fig.tight_layout()
    save(fig, "fig27_process4_pred_vs_measured", lang)


# ── fig28 ─────────────────────────────────────────────────────────────────────
def fig28(df, lang):
    t = T[lang]
    ns = sorted(df["n"].unique(), reverse=True)
    pairs = [(t["mt_vs"], "rmse_joint"), (t["tab_vs"], "rmse_tab_joint")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), sharex=True)
    col = {"nn": C_MT, "lgb": C_LGB, "ns": C_GREY}
    for j, (title, c_nn) in enumerate(pairs):
        axp, axw = axes[0, j], axes[1, j]
        for i, n in enumerate(ns):
            g = df[df["n"] == n]
            p = stats.ttest_rel(g[c_nn], g["rmse_transfer"]).pvalue
            win = float((g[c_nn] < g["rmse_transfer"]).mean())
            nn_better = g[c_nn].mean() < g["rmse_transfer"].mean()
            k = "ns" if p >= 0.05 else ("nn" if nn_better else "lgb")
            axp.scatter(i, p, s=120, color=col[k], zorder=3, marker="o" if k != "ns" else "X")
            axw.bar(i, win, color=col[k], width=0.7)
            axw.text(i, win + 0.025, f"{win:.0%}", ha="center", fontsize=10.5,
                     bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85), zorder=5)
        axp.set_yscale("log"); axp.set_ylim(1e-40, 100)
        axp.set_yticks([1e-40, 1e-30, 1e-20, 1e-10, 1e-3, 1])
        axp.axhline(0.05, color="black", ls="--", lw=1.4)
        axp.annotate(t["thr"], (1.01, 0.05), xycoords=("axes fraction", "data"), ha="left", va="center",
                     fontsize=11, annotation_clip=False)
        axp.set_title(title)
        axw.axhline(0.5, color="black", ls="--", lw=1.4)
        axw.set_ylim(0, 1.12)
        axw.set_xticks(range(len(ns))); axw.set_xticklabels(ns)
        axw.set_xlabel("n")
    axes[0, 0].set_ylabel(t["p_axis"]); axes[1, 0].set_ylabel(t["win_axis"])
    axes[1, 0].set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axes[1, 1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    for a in axes[1]:
        a.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    fig.suptitle(t["f28_title"], fontsize=16)
    fig.legend([Line2D([], [], marker="o", ls="", color=C_MT, ms=10), Line2D([], [], marker="o", ls="", color=C_LGB, ms=10),
                Line2D([], [], marker="X", ls="", color=C_GREY, ms=10)],
               [t["sig_nn"], t["sig_lgb"], t["ns"]], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, "fig28_process4_stat_comparison", lang)


# ── fig29 ─────────────────────────────────────────────────────────────────────
def fig29(df, lang):
    t = T[lang]
    lp = pd.read_csv(f"{R}/lightgbm_fewshot_raw_predictions.csv")
    mp = pd.read_csv(f"{R}/mtnn_fewshot_predictions.csv")
    # her yöntemin kendi R²'sine göre ıraksayan koşular
    div_runs = {"lgb": set(map(tuple, df.loc[df["r2_transfer"] < -1, ["n", "rep"]].values)),
                "lgb_so": set(map(tuple, df.loc[df["r2_steel"] < -1, ["n", "rep"]].values)),
                "mt": set(map(tuple, df.loc[df["r2_joint"] < -1, ["n", "rep"]].values)),
                "mt_so": set(map(tuple, df.loc[df["r2_steelonly"] < -1, ["n", "rep"]].values))}
    worst = df.loc[df["r2_joint"].idxmin()]
    wp = mp[(mp["n"] == worst["n"]) & (mp["rep"] == worst["rep"])]["pred_joint_um"].max()

    fig = plt.figure(figsize=(17, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.28)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax1, sharey=ax1); ax3 = fig.add_subplot(gs[2])
    for ax, d, col, key, title, c in ((ax1, lp, "pred_transfer_um", "lgb", t["scat_lgb"], C_LGB),
                                      (ax2, mp, "pred_joint_um", "mt", t["scat_mt"], C_MT)):
        keys = list(zip(d["n"], d["rep"]))
        isdiv = np.array([k in div_runs[key] for k in keys])
        neg = (d[col].values < 0)
        ok = ~isdiv & ~neg
        ax.scatter(d["measured_um"][ok], d[col][ok], s=8, color=c, alpha=0.3, lw=0, label=t["ok"], rasterized=True)
        if (isdiv & ~neg).any():
            ax.scatter(d["measured_um"][isdiv & ~neg], d[col][isdiv & ~neg], s=26, marker="^", color="#CC79A7",
                       edgecolor="black", lw=0.5, label=t["div"], zorder=3)
        ax.scatter(d["measured_um"][neg], d[col][neg], s=34, marker="X", color="#D00000", edgecolor="black", lw=0.5,
                   label=f"{t['neg']} (n={int(neg.sum())}, {t['min_']} {d[col].min():.0f} µm)", zorder=4)
        ax.axhline(0, color="black", lw=1.2)
        ax.set_title(f"{title}")
        ax.set_xlabel(t["meas"])
        ax.legend(loc="upper left", fontsize=11, markerscale=1.4, frameon=True, framealpha=0.95)
    ax1.set_ylabel(t["pred"])
    ax2.annotate(t["worst"].format(n=int(worst["n"]), rep=int(worst["rep"]), r2=worst["r2_joint"], pr=wp),
                 (mp.loc[(mp["n"] == worst["n"]) & (mp["rep"] == worst["rep"]) & (mp["pred_joint_um"] == wp), "measured_um"].iloc[0], wp),
                 xytext=(0.30, 0.50), textcoords="axes fraction", fontsize=11,
                 bbox=dict(fc="white", ec="black", pad=3),
                 arrowprops=dict(arrowstyle="->", color="black"))
    ymax = max(lp["pred_transfer_um"].max(), wp)
    ax1.set_ylim(-80, ymax * 1.45)

    names = [t["m_lgb_so"], t["m_lgb"], t["m_mt_so"], t["m_mt"]]
    negs = [(lp["pred_steel_um"] < 0).mean(), (lp["pred_transfer_um"] < 0).mean(),
            (mp["pred_steelonly_um"] < 0).mean(), (mp["pred_joint_um"] < 0).mean()]
    ndiv = [len(div_runs["lgb_so"]), len(div_runs["lgb"]), len(div_runs["mt_so"]), len(div_runs["mt"])]
    cols = [C_LGB_SO, C_LGB, C_MT_SO, C_MT]
    xb = np.arange(4)
    ax3.bar(xb, np.array(negs) * 100, color=cols, width=0.65)
    for i, (v, d_) in enumerate(zip(negs, ndiv)):
        ax3.text(i, v * 100 + 0.02, f"{v * 100:.2f}%\n{d_}/650", ha="center", va="bottom", fontsize=12)
    ax3.set_xticks(xb); ax3.set_xticklabels(names)
    ax3.set_ylim(0, max(negs) * 100 * 1.35)
    ax3.set_ylabel(t["f29_pct"].replace("% of predictions","share of predictions").replace("Tahminlerin %'si","Tahmin oranı")); ax3.set_title(t["f29_bar"] + "\n" + t["bar_sub"], fontsize=13)
    ax3.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=1))
    ax3.grid(axis="x", alpha=0)
    fig.suptitle(t["f29_title"], fontsize=16, y=1.02)
    save(fig, "fig29_process4_nn_physical_flaws", lang)
    return negs, ndiv


def main():
    tab = build_table()
    print(f"Tablo: {len(tab)} satır -> {R}/transfer_nn_comparison.csv")
    df = load_fewshot()
    for lang in ("tr", "en"):
        fig25(df, lang); fig26(tab, lang); fig27(lang); fig28(df, lang)
        negs, ndiv = fig29(df, lang)
    print("negatif oranlari [lgb_so, lgb_tr, mt_so, mt_joint]:", negs, "iraksak:", ndiv)
    g = df.groupby("n")[["r2_transfer", "r2_joint", "r2_tab_joint", "r2_steelonly", "r2_steel"]].mean().round(3)
    print(g.sort_index(ascending=False))


if __name__ == "__main__":
    main()
