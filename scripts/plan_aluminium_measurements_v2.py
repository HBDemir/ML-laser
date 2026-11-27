#!/usr/bin/env python3
"""
Alüminyum ölçüm planı v2 — ζ-eşleşmeli tasarım (üçüncü EĞİTİM malzemesi)
================================================================================
    python3 scripts/plan_aluminium_measurements_v2.py

NEDEN v2 — v1 (`plan_aluminium_measurements.py`, Bölüm 20) GEÇERSİZ:
  v1, Alüminyum'u üçüncü ve TEST malzemesi varsayıp (log hız, pass) uzayında
  kapsama-maksimize sıralama yapıyordu. İkisi de değişti:
   1. Üçüncü malzeme Titanyum oldu (21.11.2026) ve TEST malzemesi O (process_6).
      Alüminyum artık üçüncü EĞİTİM malzemesidir.
   2. Fiziksel model (log hız, pass) uzayında değil **log ζ** uzayında çalışıyor.
  v1 bu yüzden 950 mm/s'e kadar yüksek hızlara ağırlık veriyordu; aşağıda
  gösterildiği gibi Alüminyum'da 330 mm/s üstü Titanyum'un ζ aralığının ALTINA
  düşer ve Titanyum testine katkı vermez.

ALÜMİNYUM'UN ASIL KATKISI NE DEĞİL: ζ-uzayı kapsaması. Silicon'un 597 noktası
ζ aralığını zaten dolduruyor (Titanyum noktalarının eğitim çapalarına medyan
uzaklığı 0.0016). Alüminyum eklemek bu kapsamayı anlamlı biçimde iyileştirmiyor.

ALÜMİNYUM'UN ASIL KATKISI NE: **ζ'nın malzemeden bağımsızlığını sınamak.**
ζ hipotezi şudur: "aynı ζ ve aynı pass -> aynı derinlik, malzeme ne olursa olsun."
İki malzemeyle bu sınanamaz (her ζ değeri tek bir malzemeye ait olabilir).
Alüminyum, Silicon/Steel ile AYNI ζ değerlerine denk gelen hızlarda ölçülürse,
hipotez doğrudan test edilebilir hale gelir — ve Alüminyum bu test için ideal
adaydır, çünkü soğurması (%8) ve H_v'si dört malzemenin de en düşüğü, yani
"aynı ζ"ya tamamen farklı bir fizikten geliyor.

TASARIM ÖLÇÜTÜ:
  Her aday hız için üç şey ölçülür:
   (a) Alüminyum'un log ζ'sı Titanyum'un log ζ aralığında mı,
   (b) Silicon'da aynı ζ'ya |Δlog ζ| < 0.05 içinde kaç nokta var,
   (c) Steel'de aynı ζ'ya kaç nokta var.
  (b) ve (c) birlikte sağlanan hızlar en değerlidir: üç/dört malzeme aynı ζ'da
  buluşur. Hızlar bu ölçüte göre önceliklendirilir, pass seviyeleri dengelenir.

GÜÇ KOLLARI (10 ve 45 mm/s'de, 1.45 W ana kolla eşli):
  1.85 W -> ζ'nın güçle ORANTISI; 1.65 W -> üç güçle EĞRİLİK testi (23.11.2026).
  1.6 W değil 1.65 W: Silicon'da 1.65 W 10–2900 mm/s'de 167 nokta, 1.6 W yalnız
  500+ mm/s'de 90 nokta. Yalnız laboratuvarda zaten kullanılan güçler seçildi.
  Galvo hız sınırı 10–3000 mm/s (laboratuvar, 23.11.2026).

Çıktı: results/aluminium_measurement_plan_v2.csv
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

AL, SI, ST, TI = "Aluminium", "Silicon Wafer", "Stainless Steel", "Titanium"
MATCH_TOL = 0.05          # |Δ log ζ| eşleşme toleransı
PASSES = [1, 5, 10]       # Steel ve Titanyum ile ORTAK pass seviyeleri
PASS_INSURANCE = 20       # ölçülebilirlik sigortası (A=%8, sığ kalma riski)
SPEED_MIN_MMS, SPEED_MAX_MMS = 10, 3000   # galvo sınırı (laboratuvar, 23.11.2026)


def main():
    raw = tc.load_raw_all()
    si, st = tc.build_df(raw, SI), tc.build_df(raw, ST)
    ti = tc.build_df(raw, TI).drop(columns="depth_um")   # derinlik OKUNMUYOR
    lz = lambda m, d: np.log(mp.zeta(m, d["scan_speed"].values, d["power"].values))
    lz_ti, lz_si, lz_st = lz(TI, ti), lz(SI, si), lz(ST, st)

    # Alüminyum'un erişebildiği aralık (ζ ∝ P/sqrt(v), kayıp-baskın rejim)
    cand_speeds = [10, 15, 20, 30, 45, 65, 100, 150, 220, 330, 500, 750]
    rows = []
    for P in (1.45, 1.85):
        for v in cand_speeds:
            l = float(np.log(mp.zeta(AL, v, P)))
            rows.append(dict(
                power=P, scan_speed=v, zeta_um=round(float(mp.zeta(AL, v, P)) * 1e6, 2),
                log_zeta=round(l, 3),
                ti_araliginda=bool(lz_ti.min() <= l <= lz_ti.max()),
                si_esi=int((np.abs(lz_si - l) < MATCH_TOL).sum()),
                st_esi=int((np.abs(lz_st - l) < MATCH_TOL).sum())))
    c = pd.DataFrame(rows)
    # Öncelik: Ti aralığında VE her iki eğitim malzemesinde eşi olanlar en üstte.
    c["uc_malzeme_kesisimi"] = c.ti_araliginda & (c.si_esi > 0) & (c.st_esi > 0)
    c["oncelik"] = np.where(c.uc_malzeme_kesisimi, 1,
                            np.where(c.ti_araliginda & (c.si_esi > 0), 2,
                                     np.where(c.ti_araliginda, 3, 4)))

    print(f"ALÜMİNYUM'UN ERİŞEBİLDİĞİ ζ ARALIĞI")
    lo, hi = float(np.log(mp.zeta(AL, max(cand_speeds), 1.45))), float(np.log(mp.zeta(AL, min(cand_speeds), 1.85)))
    print(f"  Alüminyum : [{lo:.2f}, {hi:.2f}]")
    print(f"  Titanyum  : [{lz_ti.min():.2f}, {lz_ti.max():.2f}]  medyan {np.median(lz_ti):.2f}")
    n_in = int(((lz_ti >= lo) & (lz_ti <= hi)).sum())
    print(f"  -> Titanyum'un {n_in}/{len(lz_ti)} noktası Alüminyum'un erişebildiği aralıkta.")
    print(f"  -> {int((lz_ti > hi).sum())} nokta Alüminyum'un ÜSTÜNDE: o bölgenin kapsaması")
    print(f"     Steel/Silicon'dan gelmek zorunda (Al'un A/H_v'si Ti'nin "
          f"{(mp.PROPERTIES[TI]['A']/mp.enthalpy_of_removal(TI))/(mp.PROPERTIES[AL]['A']/mp.enthalpy_of_removal(AL)):.1f}x altında).\n")

    print("ADAY HIZLARIN DEĞERLENDİRMESİ (1.45 W; ζ-eşi = |Δlog ζ| < 0.05 nokta sayısı)")
    show = c[c.power == 1.45][["scan_speed", "zeta_um", "log_zeta", "ti_araliginda",
                               "si_esi", "st_esi", "uc_malzeme_kesisimi"]]
    print(show.to_string(index=False))

    # ── PLAN ────────────────────────────────────────────────────────────────
    # 1.45 W ana kol: Ti aralığında ve Silicon'da eşi olan hızlar (öncelik 1-2).
    main_speeds = (c[(c.power == 1.45) & (c.oncelik <= 2)]
                   .sort_values(["oncelik", "scan_speed"]).scan_speed.tolist())
    # 1.85 W yan kol: ζ'nın güçle doğrusallığını Alüminyum'da sınar + ζ'yı yukarı taşır.
    aux_speeds = [10, 45]

    plan = []
    # Erken iptal: A=%8, sığ kalma riski. En derin (yavaş+çok pass) ve en sığ uç.
    plan += [(1.45, 10, 10, "erken iptal: en derin uç"),
             (1.45, 10, 1, "erken iptal: tek geçiş ölçülebilir mi"),
             (1.45, max(main_speeds), 1, "erken iptal: en sığ uç")]
    for p in PASSES:                        # ana kol, pass dengeli
        for v in main_speeds:
            if (1.45, v, p) not in [(a, b, cc) for a, b, cc, _ in plan]:
                plan.append((1.45, v, p, "ana kol (1.45 W, Steel/Ti ile eşli)"))
    for v in [10, 20, 45, 100]:             # sigorta
        plan.append((1.45, v, PASS_INSURANCE, "pass-20 sigortası (ölçülebilirlik)"))
    for p in PASSES:                        # 1.85 W yan kol
        for v in aux_speeds:
            plan.append((1.85, v, p, "1.85 W kolu (ζ'nın P-doğrusallığı)"))
    # 1.65 W ara güç (23.11.2026): 1.45/1.65/1.85 üçlüsü eğriliği de gösterir.
    # 1.6 W değil 1.65 W: Silicon'da 1.65 W 10 mm/s'ye iniyor, 1.6 W yalnız 500+.
    for p in PASSES:
        for v in aux_speeds:
            plan.append((1.65, v, p, "1.65 W ara güç (P-eğrilik testi)"))

    df = pd.DataFrame(plan, columns=["power_W", "scan_speed_mms", "pass_count", "gerekce"])
    bad = df[(df.scan_speed_mms < SPEED_MIN_MMS) | (df.scan_speed_mms > SPEED_MAX_MMS)]
    if len(bad):
        raise ValueError(f"Hız {SPEED_MIN_MMS}-{SPEED_MAX_MMS} mm/s dışında: {sorted(set(bad.scan_speed_mms))}")
    df.insert(0, "sira", range(1, len(df) + 1))
    df["zeta_um"] = [round(float(mp.zeta(AL, v, P)) * 1e6, 2)
                     for P, v in zip(df.power_W, df.scan_speed_mms)]
    df["log_zeta"] = [round(float(np.log(mp.zeta(AL, v, P))), 3)
                      for P, v in zip(df.power_W, df.scan_speed_mms)]
    df.to_csv("results/aluminium_measurement_plan_v2.csv", index=False)

    print(f"\n{'='*78}\nÖNERİLEN ÖLÇÜM PLANI — {len(df)} nokta\n{'='*78}")
    print(df[["sira", "power_W", "scan_speed_mms", "pass_count", "zeta_um", "gerekce"]]
          .to_string(index=False))

    print("\nBÜTÇE KADEMELERİ:")
    for k, note in [(3, "yalnız erken iptal kontrolü"),
                    (len(main_speeds) + 3, "ana kolun pass=1 taraması (+ erken iptal)"),
                    (3 + len(main_speeds) * len(PASSES), "ANA KOL TAM (önerilen asgari)"),
                    (len(df), "tam plan (sigorta + 1.85 W ve 1.65 W kolları dahil)")]:
        s = df.head(min(k, len(df)))
        print(f"  ilk {min(k,len(df)):>2} nokta — {note}")
        print(f"       hız {sorted(set(s.scan_speed_mms))}")
        print(f"       pass {dict(s.pass_count.value_counts().sort_index())}  "
              f"güç {dict(s.power_W.value_counts().sort_index())}")
    print("\nKaydedildi: results/aluminium_measurement_plan_v2.csv")


if __name__ == "__main__":
    main()
