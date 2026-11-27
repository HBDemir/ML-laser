#!/usr/bin/env python3
"""
3-malzemeli (Silicon + Steel + Alüminyum) veri listesi doğrulaması
================================================================================
    .venv-tabpfn/bin/python scripts/verify_3mat_data.py

Kontroller:
  (a) METADATA_FILES_3MAT_V1 yüklemesinde Silicon, Steel, Titanium(YALNIZ tasarım)
      build_df'leri v1 ile; 3MAT_V2'de v2 ile bit-bit aynı.
  (b) Alüminyum: 64 nokta, güç {1.45, 1.65, 1.85}, NaN yok, dedup çakışması 0.
  (c) 25112026_metadata.xlsx hiçbir listede yok.
  (d) titanium_zeroshot.training_frames() ile (model eğitmeden, tahmin üretmeden)
      n_train: 3mat-v1 = 597+44+64 = 705, 3mat-v2 = 597+60+64 = 721.

Model eğitmez, dosya yazmaz, Titanyum derinliğine bakmaz.
Çıkış kodu: hepsi geçerse 0, değilse 1.
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
import transfer_common as tc  # noqa: E402
import titanium_zeroshot as tz  # noqa: E402

SI, ST, TI, AL = tz.SI, tz.ST, tz.TI, tz.AL
DESIGN = ["power", "scan_speed", "pass_count"]
failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def same_frame(a, b):
    return a.reset_index(drop=True).equals(b.reset_index(drop=True))


pairs = {"v1": (tc.METADATA_FILES, tc.METADATA_FILES_3MAT_V1),
         "v2": (tc.METADATA_FILES_V2, tc.METADATA_FILES_3MAT_V2)}
raws = {}
print("(a) 2mat çıktıları 3mat listesiyle değişmiyor")
for ver, (base, three) in pairs.items():
    rb, r3 = tc.load_raw_all(base), tc.load_raw_all(three)
    raws[ver] = r3
    check(f"{ver}: 3mat listesi = eski liste + [{tc.AL_FILE}]", three == base + [tc.AL_FILE])
    for m in (SI, ST):
        check(f"{ver}: {m} build_df bit-bit aynı", same_frame(tc.build_df(rb, m), tc.build_df(r3, m)))
    check(f"{ver}: Titanium tasarımı aynı (derinliğe bakılmadı)",
          same_frame(tc.build_df(rb, TI)[DESIGN], tc.build_df(r3, TI)[DESIGN]))

print("(b) Alüminyum")
for ver, r3 in raws.items():
    al = tc.build_df(r3, AL)
    check(f"{ver}: 64 nokta", len(al) == 64, str(len(al)))
    check(f"{ver}: güç {{1.45, 1.65, 1.85}}", set(al["power"].unique()) == {1.45, 1.65, 1.85},
          str(sorted(al["power"].unique())))
    check(f"{ver}: NaN yok", not al.isna().any().any())
al_file = pd.read_excel(f"{tc.METADATA_DIR}/{tc.AL_FILE}")
check("Al dosyasında yalnız 'Aluminium' malzemesi", set(al_file["Material"].unique()) == {AL},
      str(sorted(al_file["Material"].unique())))
raw_al = raws["v1"][raws["v1"]["material"] == AL]
check("dedup çakışması 0 (ham satır sayısı korunuyor)", len(raw_al) == len(al_file),
      f"{len(raw_al)} / {len(al_file)}")

print("(c) 25112026 hiçbir listede yok")
all_lists = {"METADATA_FILES": tc.METADATA_FILES, "METADATA_FILES_V2": tc.METADATA_FILES_V2,
             "3MAT_V1": tc.METADATA_FILES_3MAT_V1, "3MAT_V2": tc.METADATA_FILES_3MAT_V2}
for name, lst in all_lists.items():
    check(f"{name}: 25112026_metadata.xlsx yok", "25112026_metadata.xlsx" not in lst)

print("(d) eğitim çerçevesi n_train (tahmin üretilmeden)")
for ver, expect in (("v1", (597, 44, 64)), ("v2", (597, 60, 64))):
    fr = tz.training_frames(raws[ver], "3mat")
    got = tuple(len(d) for d in fr.values())
    check(f"3mat-{ver}: {'+'.join(map(str, expect))} = {sum(expect)}",
          got == expect and sum(got) == sum(expect) and list(fr) == [SI, ST, AL], f"{got} = {sum(got)}")
    check(f"3mat-{ver}: eğitimde Titanium yok", TI not in fr)

print()
if failures:
    print(f"FAIL — {len(failures)} kontrol başarısız: {failures}")
    sys.exit(1)
print("PASS — tüm kontroller geçti")
