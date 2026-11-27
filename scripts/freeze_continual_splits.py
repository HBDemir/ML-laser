#!/usr/bin/env python3
"""
Continual-learning Split Dondurma (Si → Steel → Al → Ti) — plan adım 2
===========================================================================
    python3 scripts/freeze_continual_splits.py

Veri: tc.METADATA_FILES_3MAT_V2 (Steel v2; 21072026 ve 25112026 YOK).
Bölme birimi GRUP (bkz. continual_common.py) — bir grubun tüm noktaları (tüm
pass'ler) aynı bölmede ve aynı rotasyonda. Seed = 20261127.

Tasarım:
  - Her malzemede grupların ~%25'i SABİT TEST (en yakın tamsayı, .5 yukarı:
    Si 32/126, Steel 5/20, Al 4/16, Ti 6/22), kalanı DEV.
  - Stratum = baskın güç × baskın hız terzili (grup başına: en çok nokta içeren
    (güç, hız) çifti, eşitlikte küçük olan; hız terzili malzeme içi gruplar
    üzerinden). Test sayısı önce güç seviyelerine, sonra hız terzillerine
    (hiyerarşik, en büyük kalan yöntemiyle) paylaştırılır; en altta seed'li rastgele.
  - Dev içinde 3 grup-bazlı valid rotasyonu (valid_rot ∈ {0,1,2}): her grup tam
    bir rotasyonda valid. Stratum içinde karıştırılıp kayan ofsetle dağıtılır.
  - Replay tamponu: Silicon dev'den 64 nokta, güç > hız-bini (terzil) > pass-bini
    (≤5 / 10–15 / ≥20) hiyerarşik stratified, sabit seed.

Çıktılar (results/): continual_splits.csv (ETİKET YOK), continual_test_labels.csv,
continual_dev_labels.csv, continual_replay_buffer.csv. İki koşu bayt-aynıdır.
Konsola derinlik İSTATİSTİĞİ yazılmaz.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import continual_common as cc  # noqa: E402

SEED = 20261127
TEST_FRAC = 0.25
N_ROT = 3
REPLAY_N = 64
OUT_FILES = ["continual_splits.csv", "continual_test_labels.csv",
             "continual_dev_labels.csv", "continual_replay_buffer.csv"]


def tertile_bins(x):
    """Değerleri (mevcut dağılımın) terzillerine ayır -> 0/1/2. Tekrarlı değerlerde
    kesim noktaları aynı kalabilir; bu durumda daha az dolu bin oluşur (sorun değil)."""
    x = np.asarray(x, dtype=float)
    cuts = np.quantile(x, [1 / 3, 2 / 3])
    return np.searchsorted(cuts, x, side="right")


def proportional_pick(strata, n_pick, rng):
    """strata: Series(birim -> etiket demeti, örn. (güç, hız_bin)). n_pick birimi
    HİYERARŞİK ve orantılı seçer: önce ilk etiket düzeyine (güç) en büyük kalan
    yöntemiyle paylaştırır (eşitlik seed'li rastgele), sonra her paya düşen sayıyı
    kalan düzeylere aynı şekilde böler; en altta rastgele seçer. Düz (çarpım)
    stratumlama küçük malzemelerde (Al: 16 grup) güç seviyelerini kaçırdığı için
    güç en üst düzeyde tutulur. Seçilenlerin sıralı listesini döndürür."""
    if n_pick == 0:
        return []
    if len(next(iter(strata))) == 0:
        return sorted(rng.choice(sorted(strata.index), size=n_pick, replace=False))
    head = strata.map(lambda t: t[0])
    labels = sorted(head.unique())
    sizes = np.array([(head == l).sum() for l in labels])
    quota = n_pick * sizes / sizes.sum()
    take = np.floor(quota).astype(int)
    tie = rng.random(len(labels))
    order = sorted(range(len(labels)), key=lambda i: (-(quota[i] - take[i]), tie[i]))
    for i in order[:n_pick - take.sum()]:
        take[i] += 1
    assert (take <= sizes).all() and take.sum() == n_pick
    picked = []
    for l, t in zip(labels, take):
        sub = strata[head == l].map(lambda t_: t_[1:])
        picked += proportional_pick(sub, int(t), rng)
    return sorted(picked)


def group_table(pts_mat):
    """Grup başına baskın güç/hız + nokta sayısı + stratum."""
    rows = []
    for g, d in pts_mat.groupby("group_id"):
        c = d.groupby(["power", "scan_speed"]).size().reset_index(name="n")
        c = c.sort_values(["n", "power", "scan_speed"], ascending=[False, True, True]).iloc[0]
        rows.append((g, c["power"], int(c["scan_speed"]), len(d)))
    gt = pd.DataFrame(rows, columns=["group_id", "dom_power", "dom_speed", "n_points"]).set_index("group_id")
    gt["speed_bin"] = tertile_bins(gt["dom_speed"])
    gt["stratum"] = list(zip(gt["dom_power"], gt["speed_bin"]))
    return gt


def split_material(pts_mat, mi):
    """-> {group_id: (split, valid_rot|None)}"""
    rng = np.random.default_rng([SEED, mi])
    gt = group_table(pts_mat)
    n_test = int(np.floor(TEST_FRAC * len(gt) + 0.5))
    test = set(proportional_pick(gt["stratum"], n_test, rng))
    assign = {g: ("test", None) for g in test}

    dev = gt.loc[[g for g in gt.index if g not in test]]
    counter = 0
    for s in sorted(dev["stratum"].unique()):
        members = sorted(dev.index[dev["stratum"] == s])
        for g in rng.permutation(members):
            assign[g] = ("dev", counter % N_ROT)
            counter += 1
    assert len(assign) == len(gt)
    return assign


def build_replay(dev_si):
    """Silicon dev'den REPLAY_N nokta: güç × hız-bini × pass-bini stratified."""
    rng = np.random.default_rng([SEED, 99])
    d = dev_si.set_index("point_id")
    sb = pd.Series(tertile_bins(d["scan_speed"]), index=d.index)
    pb = pd.Series(np.where(d["pass_count"] <= 5, 0, np.where(d["pass_count"] <= 15, 1, 2)), index=d.index)
    strata = pd.Series(list(zip(d["power"], sb, pb)), index=d.index)
    return proportional_pick(strata, REPLAY_N, rng)


def make_outputs():
    """-> (splits, test_labels, dev_labels, replay) DataFrame'leri."""
    pts = cc.load_points()
    parts = []
    for mi, mat in enumerate(cc.MATERIALS):
        pm = pts[pts["material"] == mat].copy()
        a = split_material(pm, mi)
        pm["split"] = pm["group_id"].map(lambda g: a[g][0])
        pm["valid_rot"] = pd.array(pm["group_id"].map(lambda g: a[g][1]), dtype="Int64")
        parts.append(pm)
    pts = pd.concat(parts, ignore_index=True)

    splits = pts.drop(columns="depth_um")
    splits = splits[cc.ID_COLS + ["split", "valid_rot"] + cc.ALL_FEATURE_COLS]
    test_lab = pts.loc[pts["split"] == "test", ["point_id", "depth_um"]]
    dev_lab = pts.loc[pts["split"] == "dev", ["point_id", "depth_um"]]
    dev_si = pts[(pts["material"] == cc.REF_MATERIAL) & (pts["split"] == "dev")]
    replay = pd.DataFrame({"point_id": build_replay(dev_si)})
    return splits, test_lab, dev_lab, replay


def write_all(out_dir):
    outs = make_outputs()
    for name, df in zip(OUT_FILES, outs):
        df.to_csv(os.path.join(out_dir, name), index=False)
    return outs


def print_report(splits):
    print("MALZEME BAŞINA GRUP / NOKTA SAYILARI")
    print(f"{'malzeme':<17}{'grup':>6}{'nokta':>7}{'test g/n':>11}{'dev g/n':>10}   dev rotasyon (grup/nokta)")
    for mat in cc.MATERIALS:
        m = splits[splits["material"] == mat]
        t, d = m[m["split"] == "test"], m[m["split"] == "dev"]
        rot = "  ".join(f"r{r}:{d[d.valid_rot == r]['group_id'].nunique()}/{(d.valid_rot == r).sum()}"
                        for r in range(N_ROT))
        print(f"{mat:<17}{m['group_id'].nunique():>6}{len(m):>7}"
              f"{t['group_id'].nunique():>6}/{len(t):<4}{d['group_id'].nunique():>5}/{len(d):<4}   {rot}")
    print("\nBÖLME DENGESİ (güç seviyeleri nokta sayısı | hız aralığı mm/s | pass aralığı)")
    print(f"{'malzeme':<17}{'bölme':<9}{'nokta':>6}  {'güç (W: nokta)':<34}{'hız':<14}{'pass'}")
    for mat in cc.MATERIALS:
        m = splits[splits["material"] == mat]
        views = [("test", m[m["split"] == "test"]), ("dev", m[m["split"] == "dev"])]
        views += [(f"valid r{r}", m[m["valid_rot"] == r]) for r in range(N_ROT)]
        for name, d in views:
            pw = " ".join(f"{p:g}:{n}" for p, n in d["power"].value_counts().sort_index().items())
            print(f"{mat:<17}{name:<9}{len(d):>6}  {pw:<34}"
                  f"{d['scan_speed'].min()}-{d['scan_speed'].max():<8}"
                  f"{d['pass_count'].min()}-{d['pass_count'].max()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()
    splits, test_lab, dev_lab, replay = write_all(a.out_dir)
    print_report(splits)
    print(f"\nReplay tamponu: {len(replay)} Silicon dev noktası")
    for name, df in zip(OUT_FILES, (splits, test_lab, dev_lab, replay)):
        print(f"Kaydedildi: {a.out_dir}/{name} ({len(df)} satır)")
    print("\nTamamlandı.")
