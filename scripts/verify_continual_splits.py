#!/usr/bin/env python3
"""
Doğrulama — Dondurulmuş Continual-learning Split'leri (plan adım 3)
===========================================================================
    python3 scripts/verify_continual_splits.py

results/continual_*.csv dosyalarını, kaynak veriden bağımsız kurallara karşı
denetler. Herhangi bir kontrol başarısız olursa sys.exit(1). Uyarılar (güç
seviyesi temsili) başarısızlık sayılmaz, ayrıca raporlanır.
Hiçbir results/ dosyasını yazmaz/üzerine yazmaz.
"""

import glob
import os
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import transfer_common as tc  # noqa: E402
import continual_common as cc  # noqa: E402
import freeze_continual_splits as fz  # noqa: E402

RES = "results"
failures, warnings_ = [], []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def read(name):
    return pd.read_csv(os.path.join(RES, name))


sp = read("continual_splits.csv")
# round_trip: CSV'deki float'ı bit-düzeyinde geri okumak için (etiket karşılaştırması)
test_lab = pd.read_csv(os.path.join(RES, "continual_test_labels.csv"), float_precision="round_trip")
dev_lab = pd.read_csv(os.path.join(RES, "continual_dev_labels.csv"), float_precision="round_trip")
replay = read("continual_replay_buffer.csv")
test_m, dev_m = sp["split"] == "test", sp["split"] == "dev"

print("1) YENİDEN ÜRETİM (geçici dizinde üretip bayt karşılaştır)")
with tempfile.TemporaryDirectory() as tmp:
    fz.write_all(tmp)
    for name in fz.OUT_FILES:
        same = open(os.path.join(tmp, name), "rb").read() == open(os.path.join(RES, name), "rb").read()
        check(f"{name} bayt-aynı", same)

print("\n2) GRUP BÜTÜNLÜĞÜ")
check("point_id benzersiz (her nokta tam bir kez)", sp["point_id"].is_unique)
check("split ∈ {test, dev}", set(sp["split"]) == {"test", "dev"})
g = sp.groupby("group_id")
check("grup tek malzemede", (g["material"].nunique() == 1).all())
check("grup tek bölmede (tüm pass'ler)", (g["split"].nunique() == 1).all())
check("grup tek rotasyonda", (g["valid_rot"].nunique(dropna=False) == 1).all())
check("test/dev grup kesişimi 0", not set(sp.loc[test_m, "group_id"]) & set(sp.loc[dev_m, "group_id"]))
check("valid_rot: test boş, dev ∈ {0,1,2}",
      sp.loc[test_m, "valid_rot"].isna().all() and set(sp.loc[dev_m, "valid_rot"].astype(int)) == {0, 1, 2})
rot_sets = [set(sp.loc[dev_m & (sp["valid_rot"] == r), "group_id"]) for r in range(3)]
check("rotasyonlar arası grup kesişimi 0 ve birleşim = dev grupları",
      not (rot_sets[0] & rot_sets[1] or rot_sets[0] & rot_sets[2] or rot_sets[1] & rot_sets[2])
      and set().union(*rot_sets) == set(sp.loc[dev_m, "group_id"]))

print("\n3) SAYILAR")
for mat in cc.MATERIALS:
    m = sp[sp["material"] == mat]
    n_t = int(np.floor(fz.TEST_FRAC * cc.EXPECTED_GROUPS[mat] + 0.5))
    check(f"{mat}: {cc.EXPECTED_POINTS[mat]} nokta / {cc.EXPECTED_GROUPS[mat]} grup / {n_t} test grubu",
          len(m) == cc.EXPECTED_POINTS[mat] and m["group_id"].nunique() == cc.EXPECTED_GROUPS[mat]
          and m.loc[m["split"] == "test", "group_id"].nunique() == n_t,
          f"{len(m)} / {m['group_id'].nunique()} / {m.loc[m['split'] == 'test', 'group_id'].nunique()}")

print("\n4) KAYNAK VERİ VE SIZINTI")
excluded = ["21072026_metadata.xlsx", "25112026_metadata.xlsx"]
check("kullanılan liste 21072026/25112026 içermiyor",
      not set(excluded) & set(tc.METADATA_FILES_3MAT_V2))
raw = tc.load_raw_all(tc.METADATA_FILES_3MAT_V2)
key = ["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"]
for f in excluded:
    d = pd.read_excel(f"{tc.METADATA_DIR}/{f}")
    d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)", "Sample date", "Sample no"]]
    d.columns = key + ["depth_um"]
    num = {c: float for c in key[1:] + ["depth_um"]}
    hit = d.astype(num).merge(raw.astype(num), on=key + ["depth_um"]).shape[0]
    check(f"{f} kaynaklı ham satır yok (anahtar+derinlik eşleşmesi)", hit == 0, f"{hit} eşleşme")
check("splits.csv'de derinlik sütunu yok", not any("depth" in c.lower() for c in sp.columns), str(list(sp.columns[:5])))
check("test etiket point_id kümesi = test noktaları",
      set(test_lab["point_id"]) == set(sp.loc[test_m, "point_id"]) and test_lab["point_id"].is_unique)
check("dev etiket point_id kümesi = dev noktaları",
      set(dev_lab["point_id"]) == set(sp.loc[dev_m, "point_id"]) and dev_lab["point_id"].is_unique)
check("etiketler sonlu", np.isfinite(test_lab["depth_um"]).all() and np.isfinite(dev_lab["depth_um"]).all())
pts = cc.load_points()
lab = pd.concat([test_lab, dev_lab]).set_index("point_id")["depth_um"]
check("etiketler kaynak build_df derinlikleriyle aynı",
      np.array_equal(pts["depth_um"].values, lab.loc[pts["point_id"]].values))
check("splits.csv özellikleri load_points ile aynı",
      np.allclose(sp[cc.ALL_FEATURE_COLS].values, pts.set_index("point_id").loc[sp["point_id"], cc.ALL_FEATURE_COLS].values))

print("\n5) REPLAY TAMPONU")
rp = sp.set_index("point_id").loc[replay["point_id"]]
check("64 benzersiz nokta", len(replay) == fz.REPLAY_N and replay["point_id"].is_unique)
check("hepsi Silicon dev", (rp["material"] == cc.REF_MATERIAL).all() and (rp["split"] == "dev").all())

print("\n6) MALZEME ÖZELLİK VEKTÖRÜ")
si = sp[sp["material"] == cc.REF_MATERIAL]
check("Silicon p vektörü (4) ve ham 7 özellik tam 0", (si[cc.PROP_COLS + cc.RAWPROP_COLS] == 0).all().all())
check("diğer malzemelerde p sabit ve sıfır değil",
      all(sp[sp["material"] == m][cc.PROP_COLS].nunique().max() == 1
          and (sp[sp["material"] == m][cc.PROP_COLS].iloc[0] != 0).any() for m in cc.MATERIALS[1:]))

print("\n7) ESKİ transfer_splits_*.csv GIT HEAD İLE AYNI")
old = sorted(glob.glob(os.path.join(RES, "transfer_splits_*.csv")))
r = subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--"] + old)
untracked = subprocess.run(["git", "ls-files", "--error-unmatch"] + old, capture_output=True).returncode
check(f"{len(old)} dosya değişmemiş ve izleniyor", r.returncode == 0 and untracked == 0 and len(old) > 0)

print("\n8) UYARI: HER BÖLMEDE HER GÜÇ SEVİYESİ TEMSİL EDİLİYOR MU")
for mat in cc.MATERIALS:
    m = sp[sp["material"] == mat]
    levels = sorted(m["power"].unique())
    views = [("test", m[m["split"] == "test"]), ("dev", m[m["split"] == "dev"])]
    views += [(f"valid r{r}", m[m["valid_rot"] == r]) for r in range(3)]
    for name, d in views:
        miss = [float(p) for p in levels if p not in set(d["power"])]
        if miss:
            msg = f"{mat} / {name}: eksik güç seviyeleri {miss}"
            warnings_.append(msg)
            print(f"  [UYARI] {msg}")
if not warnings_:
    print("  (uyarı yok)")

print("\n9) KAPSAMA: TEST ÖZELLİK ARALIKLARI / DEV ARALIĞI (test noktalarının dev [min,max] içindeki payı)")
cols = ["power", "scan_speed", "pass_count", "log_zeta", "log_fo"]
print(f"  {'malzeme':<17}{'özellik':<11}{'dev min':>10}{'dev maks':>10}{'test min':>10}{'test maks':>10}{'içeride':>10}")
for mat in cc.MATERIALS:
    m = sp[sp["material"] == mat]
    d, t = m[m["split"] == "dev"], m[m["split"] == "test"]
    for c in cols:
        lo, hi = d[c].min(), d[c].max()
        ins = int(((t[c] >= lo) & (t[c] <= hi)).sum())
        print(f"  {mat:<17}{c:<11}{lo:>10.4g}{hi:>10.4g}{t[c].min():>10.4g}{t[c].max():>10.4g}"
              f"{ins:>6}/{len(t):<3}" + ("" if ins == len(t) else "  (DIŞARIDA)"))

print("\n" + "=" * 78)
if failures:
    print(f"SONUÇ: {len(failures)} KONTROL BAŞARISIZ -> {failures}")
    sys.exit(1)
print(f"SONUÇ: TÜM KONTROLLER GEÇTİ ({len(warnings_)} uyarı).")
