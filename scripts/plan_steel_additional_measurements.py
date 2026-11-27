#!/usr/bin/env python3
"""
Steel için ek ölçüm planı (process_6 eki)
================================================================================
    python3 scripts/plan_steel_additional_measurements.py

Steel'in mevcut 44 noktasında üç boşluk ölçüldü. Her grubun gerekçesi:

GRUP A — pass=10 / hız>=600 ANOMALİSİ + aynı hızlarda eksik pass 1 ve 5.
  Steel o bölgede ort. 87.5 µm gösteriyor; aynı Steel'in pass=10 / hız<600
  ortalaması 29.8 µm. Hız ARTARKEN derinlik 3 kat ARTIYOR — birim uzunluğa düşen
  enerji azaldığı için fiziğe ters. Titanyum aynı noktalarda düşüşü koruyor
  (ort. 34.0 µm), yani bağımsız bir karşı-kanıt var. Bu 8 nokta Steel'in %18'i
  VE en derin noktaları, dolayısıyla modele orantısız etki ediyor.
  pass 1 ve 5 hiç ölçülmediği için anomalinin sistematik mi yalnız pass=10'a mı
  özgü olduğu da bilinmiyor; bu grup ikisini birden çözüyor.

GRUP B — Titanyum'un ÜST ζ boşluğu.
  Titanyum'un 6 noktası (hız 10 ve 50) eğitim ζ aralığının ÜSTÜNDE kalıyor;
  ağaç modeli orada sınır yaprağına kilitlenir. Eğitim tavanı Steel'den geliyor
  (log ζ = -9.47); Titanyum -8.54'e çıkıyor.
  KISIT (23.11.2026, laboratuvar): galvo hızı yalnız 10–3000 mm/s. Steel 1.45 W /
  10 mm/s zaten ölçülmüş (tavanın kendisi), bu yüzden tavanı yükseltmenin tek yolu
  güç: 1.85 W / 10 mm/s -> log ζ = -9.23. Titanyum'un hız-50 noktaları (-9.35)
  kapanır, hız-10 noktaları (-8.54) AÇIK KALIR — bu, sonuçla birlikte raporlanır.
  (v1 planındaki 1.5/2.5/5 mm/s önerileri bu aralığın dışında olduğu için çıkarıldı.)

GRUP C — güç ekseni.
  Steel ve Titanyum yalnız 1.45 W'ta ölçülmüş; Silicon 4 güçte. ζ'nın güçle
  doğrusallığı şu an YALNIZ Silicon'da sınanmış durumda. 1.45 W'ta zaten ölçülmüş
  hızlarda 1.85 W tekrarı, eşli bir P-doğrusallığı testi verir. Aynı hızlarda
  1.65 W ara gücü eklendi (23.11.2026): iki güçle yalnız orantı sınanır, üç güçle
  eğrilik de görülür. 1.6 W yerine 1.65 W: Silicon'da 1.65 W 10–2900 mm/s'de
  167 nokta, 1.6 W yalnız 500+ mm/s'de 90 nokta — eşli karşılaştırma 1.65'te.
  Kısıt: yalnız laboratuvarda zaten kullanılan güçler (1.45/1.6/1.65/1.85 W).
  SINIRLAMA: 1.45 W referansı ESKİ seanstan, 1.65/1.85 W yeni seansta ölçülecek.
  Seanslar arası sistematik kayma (odak, kalibrasyon, numune partisi) güç
  etkisiyle karışır ve "eğrilik" gibi görünebilir.

Çıktı: results/steel_additional_measurement_plan.csv
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
import material_properties as mp  # noqa: E402
import transfer_common as tc  # noqa: E402

ST, SI, TI = "Stainless Steel", "Silicon Wafer", "Titanium"
PASSES = [1, 5, 10]
SPEED_MIN_MMS, SPEED_MAX_MMS = 10, 3000   # galvo sınırı (laboratuvar, 23.11.2026)

GROUPS = [
    ("A", 1.45, [600, 650, 700, 750, 800, 850, 900, 950],
     "anomali tekrarı (pass=10) + eksik pass 1/5"),
    ("B", 1.85, [10], "üst ζ boşluğu — en yavaş hız (10 mm/s) + en yüksek güç"),
    ("C", 1.85, [50, 200, 500], "güç ekseni — 1.45 W ile eşli P-doğrusallığı"),
    ("C", 1.65, [50, 200, 500], "güç ekseni — ara güç (eğrilik testi)"),
]
for _g, _P, _speeds, _w in GROUPS:
    if not all(SPEED_MIN_MMS <= v <= SPEED_MAX_MMS for v in _speeds):
        raise ValueError(f"Grup {_g}: hız {SPEED_MIN_MMS}-{SPEED_MAX_MMS} mm/s dışında: {_speeds}")


def main():
    raw = tc.load_raw_all()
    st, si = tc.build_df(raw, ST), tc.build_df(raw, SI)
    ti = tc.build_df(raw, TI).drop(columns="depth_um")
    lz = lambda m, d: np.log(mp.zeta(m, d["scan_speed"].values, d["power"].values))
    tr_max = float(max(lz(SI, si).max(), lz(ST, st).max()))
    ti_max = float(lz(TI, ti).max())

    rows = []
    for grp, P, speeds, why in GROUPS:
        for v in speeds:
            l = float(np.log(mp.zeta(ST, v, P)))
            exists = bool(((st.scan_speed == v) & (st.power == P)).any())
            for p in PASSES:
                has = bool(((st.scan_speed == v) & (st.power == P)
                            & (st.pass_count == p)).any())
                rows.append(dict(
                    grup=grp, power_W=P, scan_speed_mms=v, pass_count=p,
                    zeta_um=round(float(mp.zeta(ST, v, P)) * 1e6, 2), log_zeta=round(l, 3),
                    durum="TEKRAR (mevcut değer şüpheli)" if has else
                          ("yeni pass (hız var)" if exists else "yeni nokta"),
                    zeta_tavanini_asiyor=bool(l > tr_max),
                    gerekce=why))
    df = pd.DataFrame(rows)
    df.insert(0, "sira", range(1, len(df) + 1))
    df.to_csv("results/steel_additional_measurement_plan.csv", index=False)

    print(f"Mevcut Steel: {len(st)} nokta, yalnız {sorted(st.power.unique())} W")
    print(f"Eğitim log ζ tavanı: {tr_max:.3f} (Steel'den)   Titanyum maks: {ti_max:.3f}")
    print(f"Kapatılması gereken boşluk: {ti_max - tr_max:.3f} log ζ birimi\n")
    print(f"{'='*96}\nEK ÖLÇÜM PLANI — {len(df)} nokta, {df.groupby(['power_W','scan_speed_mms']).ngroups} numune\n{'='*96}")
    for grp in ["A", "B", "C"]:
        s = df[df.grup == grp]
        print(f"\nGRUP {grp} — {' / '.join(s.gerekce.unique())}"
              f"  ({len(s)} nokta, {s.groupby(['power_W','scan_speed_mms']).ngroups} numune)")
        t = (s.groupby(["power_W", "scan_speed_mms"])
             .agg(zeta_um=("zeta_um", "first"), log_zeta=("log_zeta", "first"),
                  pass_=("pass_count", lambda x: sorted(x)),
                  tavani_asiyor=("zeta_tavanini_asiyor", "first"),
                  durum=("durum", lambda x: x.value_counts().index[0]))
             .reset_index())
        print(t.to_string(index=False))

    n_new_ceiling = int(df[df.zeta_tavanini_asiyor].groupby(['power_W','scan_speed_mms']).ngroups)
    print(f"\nζ TAVANI: {n_new_ceiling} numune mevcut eğitim tavanının ÜSTÜNDE ζ üretiyor")
    best = df[df.zeta_tavanini_asiyor].log_zeta.max() if n_new_ceiling else None
    if best is not None:
        print(f"  en yüksek ulaşılan log ζ = {best:.3f}  (Titanyum'un maksimumu {ti_max:.3f})")
        print(f"  -> Titanyum'un üst boşluğu {'TAMAMEN' if best >= ti_max else 'KISMEN'} kapanıyor")
    print("\nKaydedildi: results/steel_additional_measurement_plan.csv")


if __name__ == "__main__":
    main()
