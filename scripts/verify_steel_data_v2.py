#!/usr/bin/env python3
"""
Steel veri listesi v2 doğrulaması (21072026 -> 17072026)
================================================================================
    python3 scripts/verify_steel_data_v2.py

Kontroller:
  (a) v1 load_raw_all() çıktısı değişmedi (Silicon/Steel/Titanium satır sayıları;
      Titanium için YALNIZ tasarım kolonları — derinliğe bakılmaz).
  (b) v2 Steel = 60 nokta, hepsi 1.45 W, 20 hız x 3 pass tam ızgara.
  (c) v2 Silicon, v1 ile birebir aynı.
  (d) v2 Titanium tasarımı, v1 ile aynı.
  (e) Anlamlı kontroller: hız<600 Steel noktaları v1 ile birebir (derinlik dahil);
      v2 Steel ham satırlarında dedup çakışması yok ve 17072026'nın tüm Steel
      satırları v2'de; 17072026 ile 21072026'nın 600-950 pass 10 satırları AYNI
      numuneler (makine kontrolü); v2'de 600-950 pass 10 ortalaması 17072026 ile
      eşleşiyor, v1'dekinden (21072026) farklı.
  (a)-(d)'nin bir kısmı SANITY'dir (tanım gereği geçer); (e) gerçek kontrollerdir.

Model eğitmez, dosya yazmaz. Çıkış kodu: hepsi geçerse 0, değilse 1.
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
import transfer_common as tc  # noqa: E402

SI, ST, TI = "Silicon Wafer", "Stainless Steel", "Titanium"
DESIGN = ["power", "scan_speed", "pass_count"]
failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def titanium_design(raw):
    """Yalnız tasarım kolonları; derinlik kapsam dışında kalır."""
    return (tc.build_df(raw, TI)[DESIGN].sort_values(DESIGN).reset_index(drop=True))


v1 = tc.load_raw_all()
v1_explicit = tc.load_raw_all(tc.METADATA_FILES)
v2 = tc.load_raw_all(tc.METADATA_FILES_V2)

print("(a) v1 değişmedi")
check("load_raw_all() == load_raw_all(METADATA_FILES)", v1.equals(v1_explicit))
check("v1 dosya listesi 21072026 içeriyor, 17072026 içermiyor",
      "21072026_metadata.xlsx" in tc.METADATA_FILES and "17072026_metadata.xlsx" not in tc.METADATA_FILES)
n_si, n_st, n_ti = (len(tc.build_df(v1, m)) for m in (SI, ST, TI))
check("v1 nokta sayıları Silicon 597 / Steel 44 / Titanium 63",
      (n_si, n_st, n_ti) == (597, 44, 63), f"{n_si}/{n_st}/{n_ti}")

print("(b) v2 Steel")
st2 = tc.build_df(v2, ST)
check("60 nokta", len(st2) == 60, str(len(st2)))
check("hepsi 1.45 W", bool((st2["power"] == 1.45).all()), str(sorted(st2["power"].unique())))
speeds, passes = sorted(st2["scan_speed"].unique()), sorted(st2["pass_count"].unique())
grid = set(zip(st2["scan_speed"], st2["pass_count"]))
full = len(speeds) == 20 and passes == [1, 5, 10] and all((s, p) in grid for s in speeds for p in passes)
check("20 hız x 3 pass tam ızgara", full, f"{len(speeds)} hız, pass={passes}")
raw_st2 = v2[v2["material"] == ST]
check("21072026 satırı yok",
      "21072026_metadata.xlsx" not in tc.METADATA_FILES_V2
      and len(pd.read_excel(f"{tc.METADATA_DIR}/21072026_metadata.xlsx").merge(
          raw_st2, left_on=["Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)", "Sample date", "Sample no"],
          right_on=["power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"])) == 0)

print("(c) v2 Silicon == v1 Silicon")
a, b = tc.build_df(v1, SI), tc.build_df(v2, SI)
check("Silicon birebir aynı", a.equals(b), f"{len(a)} vs {len(b)}")

print("(d) v2 Titanium tasarımı == v1")
check("Titanium tasarımı aynı", titanium_design(v1).equals(titanium_design(v2)))

print("(e) anlamlı kontroller")
KEY = ["sample_date", "sample_no", "scan_speed", "pass_count"]


def read_file(f):
    d = pd.read_excel(f"{tc.METADATA_DIR}/{f}")
    d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
           "Sample date", "Sample no"]].copy()
    d.columns = ["material", "power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"]
    return d


st1 = tc.build_df(v1, ST)
lo1 = st1[st1["scan_speed"] < 600].sort_values(DESIGN).reset_index(drop=True)
lo2 = st2[st2["scan_speed"] < 600].sort_values(DESIGN).reset_index(drop=True)
check("(i) hız<600 Steel: 36 nokta, v1 ile birebir (derinlik dahil)",
      len(lo2) == 36 and lo1.equals(lo2), f"v1={len(lo1)} v2={len(lo2)}")

concat2 = pd.concat([read_file(f) for f in tc.METADATA_FILES_V2], ignore_index=True)
steel_cat = concat2[concat2["material"] == ST]
dedup_key = ["power", "scan_speed", "pass_count", "sample_date", "sample_no"]
n_dup = int(steel_cat.duplicated(subset=dedup_key).sum())
check("(ii) v2 Steel ham satırlarında dedup çakışması 0", n_dup == 0, f"{n_dup} çakışma")
f17 = read_file("17072026_metadata.xlsx")
f17_st = f17[f17["material"] == ST]
merged = f17_st.merge(raw_st2, on=dedup_key + ["depth_um"], how="left", indicator=True)
check("(ii) 17072026'nın 24 Steel satırı v2'de duruyor",
      len(f17_st) == 24 and bool((merged["_merge"] == "both").all()),
      f"{len(f17_st)} satır, {int((merged['_merge'] == 'both').sum())} eşleşti")

f21 = read_file("21072026_metadata.xlsx")
f21_st = f21[(f21["material"] == ST) & f21["scan_speed"].between(600, 950) & (f21["pass_count"] == 10)]
f17_p10 = f17_st[f17_st["pass_count"] == 10]
k17 = set(map(tuple, f17_p10[KEY].values.tolist()))
k21 = set(map(tuple, f21_st[KEY].values.tolist()))
check("(iii) 17072026 ile 21072026 (600-950, pass 10) aynı numuneler (date, no, hız, pass)",
      len(k17) > 0 and k17 == k21,
      f"17072026={len(k17)} anahtar, 21072026={len(k21)}, ortak={len(k17 & k21)}; "
      f"tarih/no={sorted({(str(a), b) for a, b, _, _ in k17})}")

def mean_hi(raw):
    d = raw[(raw["material"] == ST) & raw["scan_speed"].between(600, 950) & (raw["pass_count"] == 10)]
    return d["depth_um"].mean()


m17, m21 = f17_p10["depth_um"].mean(), f21_st["depth_um"].mean()
m_v2, m_v1 = mean_hi(v2), mean_hi(v1)
check("(iv) v2 600-950 pass 10 ortalaması ~19.8 ve 17072026 ile eşleşiyor, v1'den (~87.5) farklı",
      abs(m_v2 - m17) < 1e-9 and abs(m_v2 - 19.8) < 0.5 and abs(m_v1 - 87.5) < 0.5 and abs(m_v2 - m_v1) > 50,
      f"v2={m_v2:.2f} 17072026={m17:.2f} v1={m_v1:.2f} 21072026={m21:.2f}")

print()
if failures:
    print(f"FAIL: {len(failures)} kontrol geçmedi: {failures}")
    sys.exit(1)
print("PASS: tüm kontroller geçti")
