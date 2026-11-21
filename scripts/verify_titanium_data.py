#!/usr/bin/env python3
"""
Titanyum verisinin doğrulanması + regresyon testi (process_6 Aşama 0)
================================================================================
    python3 scripts/verify_titanium_data.py

İKİ İŞ YAPAR:

1) REGRESYON TESTİ (asıl amaç): `16112026_metadata.xlsx`'in METADATA_FILES'a
   eklenmesinin Silicon ve Steel çerçevelerini DEĞİŞTİRMEDİĞİNİ kanıtlar.
   Titanyum satırları `build_df(material)` ile filtrelenir ve dedup anahtarı
   (material, power, scan_speed, pass_count, sample_date, sample_no) çakışmaz —
   ama bu bir iddia, her koşuda ölçülerek doğrulanır. Geçmezse process_4/5'teki
   tüm benchmark'lar (Silicon 597 nokta / Steel 44 nokta) geçersiz olurdu.

2) VERİ DENETİMİ: Titanyum çerçevesinin yapısını, eksik/tekrar durumunu ve diğer
   iki malzemeyle örtüşmesini raporlar.

Bu script HİÇBİR MODEL EĞİTMEZ ve hiçbir tahmin üretmez — Titanyum ön-kayıtlı bir
hold-out'tur (bkz. process_6/processdiary_6.md). Yalnız okur ve ekrana yazar;
results/ altına dosya yazmaz.

Çıkış kodu: tüm testler geçerse 0, biri geçmezse 1.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transfer_common as tc  # noqa: E402

TITANIUM_FILE = "16112026_metadata.xlsx"
SI, ST, TI = "Silicon Wafer", "Stainless Steel", "Titanium"
EXPECT = {SI: 597, ST: 44, TI: 63}

failures = []


def check(name, ok, detail=""):
    print(f"  [{'GEÇTİ' if ok else 'GEÇMEDİ'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def load_with(files):
    """load_raw_all'ı verilen dosya listesiyle çalıştır (modülü kalıcı değiştirmeden)."""
    saved = tc.METADATA_FILES
    try:
        tc.METADATA_FILES = files
        return tc.load_raw_all()
    finally:
        tc.METADATA_FILES = saved


print(__doc__.split("=" * 80)[0].strip())
print("=" * 78)

# ──────────────────────────────────────────────────────────────────────────────
print("\n1) REGRESYON TESTİ — Titanyum eklenmesi Silicon/Steel'i bozuyor mu?")
check(f"{TITANIUM_FILE} METADATA_FILES içinde", TITANIUM_FILE in tc.METADATA_FILES)
check("METADATA_FILES_PRE_TITANIUM bir dosya eksik",
      len(tc.METADATA_FILES) - len(tc.METADATA_FILES_PRE_TITANIUM) == 1)

before = load_with(tc.METADATA_FILES_PRE_TITANIUM)
after = load_with(tc.METADATA_FILES)

for mat in (SI, ST):
    b, a = tc.build_df(before, mat), tc.build_df(after, mat)
    check(f"{mat}: çerçeve bit-bit aynı", b.equals(a),
          f"{len(b)} -> {len(a)} satır")
    # equals() dtype'a da duyarlı; sayısal eşitliği ayrıca ve açıkça ölç.
    if b.shape == a.shape:
        num = b.select_dtypes("number")
        check(f"{mat}: maks |fark| = 0", float((num - a[num.columns]).abs().max().max()) == 0.0)

check("Titanyum ÖNCESİNDE veri setinde yoktu", TI not in set(before["material"]))
check("yeni malzeme yalnızca Titanyum", set(after["material"]) - set(before["material"]) == {TI})

# ──────────────────────────────────────────────────────────────────────────────
print("\n2) VERİ DENETİMİ — Titanyum çerçevesi")
raw_ti = after[after["material"] == TI]
ti = tc.build_df(after, TI)

check(f"beklenen satır sayısı ({EXPECT[TI]})", len(ti) == EXPECT[TI], f"{len(ti)} nokta")
check("ham satır = benzersiz koşul (ortalama alınan tekrar yok)", len(raw_ti) == len(ti),
      f"ham {len(raw_ti)} / benzersiz {len(ti)}")
check("eksik değer yok", not raw_ti.isna().any().any())
check("derinlik pozitif", bool((ti["depth_um"] > 0).all()),
      f"{ti['depth_um'].min():.1f}–{ti['depth_um'].max():.1f} µm")
check("tek güç seviyesi 1.45 W", sorted(ti["power"].unique()) == [1.45])
check("pass seviyeleri {1,5,10}", sorted(ti["pass_count"].unique()) == [1, 5, 10])
check("hız aralığı Silicon'un içinde (ekstrapolasyon yok)",
      bool(ti["scan_speed"].min() >= tc.build_df(after, SI)["scan_speed"].min()
           and ti["scan_speed"].max() <= tc.build_df(after, SI)["scan_speed"].max()))

for mat in (SI, ST):
    d = tc.build_df(after, mat)
    check(f"{mat}: beklenen nokta sayısı ({EXPECT[mat]})", len(d) == EXPECT[mat], f"{len(d)}")

# ──────────────────────────────────────────────────────────────────────────────
print("\n3) ÖRTÜŞME — Titanyum ile diğer malzemelerin ortak (güç, hız, pass) noktaları")
for mat, lbl in ((ST, "Steel"), (SI, "Silicon")):
    other = tc.build_df(after, mat)
    common = ti.merge(other, on=["power", "scan_speed", "pass_count"], suffixes=("_ti", "_o"))
    print(f"  {lbl:8}: {len(common):>3}/{len(ti)} nokta birebir çakışıyor")
st_df = tc.build_df(after, ST)
out = ti[~ti["scan_speed"].isin(st_df["scan_speed"])]
print(f"  Steel ızgarası dışındaki Ti hızları: {sorted(out['scan_speed'].unique())}")

print("\n4) MALZEME ÖZETİ")
print(f"  {'malzeme':<16}{'n':>5}{'derinlik (µm)':>22}{'ortalama':>10}")
for mat in (SI, ST, TI):
    d = tc.build_df(after, mat)
    print(f"  {mat:<16}{len(d):>5}{f'{d.depth_um.min():.1f} – {d.depth_um.max():.1f}':>22}"
          f"{d.depth_um.mean():>10.1f}")

print("\n" + "=" * 78)
if failures:
    print(f"SONUÇ: {len(failures)} TEST GEÇMEDİ -> {failures}")
    sys.exit(1)
print("SONUÇ: TÜM TESTLER GEÇTİ. Titanyum veri hattına güvenle eklendi;")
print("       Silicon (597) ve Steel (44) benchmark'ları etkilenmedi.")
