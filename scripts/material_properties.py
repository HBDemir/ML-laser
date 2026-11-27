#!/usr/bin/env python3
"""
Malzeme optik/termal özellikleri ve fiziksel skalerler (process_6 Aşama 2)
================================================================================
    python3 scripts/material_properties.py        # öz-denetim + ekstrapolasyon kaydı

Ön-kayıt: process_6/processdiary_6.md §4. Formüller ve BİRİMLER yalnız burada
tanımlanır; başka hiçbir script'te tekrar edilmez.

Kaynak: "Optical-Thermal Properties of Processed Materials.xlsx" (Sheet1).
Değerler oradan ELLE buraya kopyalandı (Excel'i her koşuda parse etmek yerine),
ÇÜNKÜ Excel'in düzeni iki ayrı blok + birleşik hücreler içeriyor ve otomatik parse
kırılgan olurdu. `python3 scripts/material_properties.py` koşturulduğunda değerler
Excel'e karşı yeniden doğrulanır (`--no-excel` ile atlanabilir).

FİZİKSEL SKALERLER (ön-kayıt §4'te dondurulmuş):

    H_v = ρ · ( Cp · (Tm − T₀) + Lf )                [J/m³]   T₀ = 293 K
    L_th = sqrt( α · d / v )                          [m]      bekleme süresi τ = d/v
    ζ    = A · P / ( v · max(d, L_th) · H_v )         [m]      BİRİNCİL
    ζ_ham= A · P / ( v · d · H_v )                    [m]      ısı kaybı terimi YOK
    Fo   = α / ( v · d )                              [1]

Birim dönüşümleri (tek yer): Tm °C→K, Lf kJ/kg→J/kg, hız mm/s→m/s, spot µm→m.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX = os.path.join(ROOT, "Optical-Thermal Properties of Processed Materials.xlsx")

T0_K = 293.0          # ortam sıcaklığı
SPOT_M = 15e-6        # spot çapı d: tüm malzemelerde 15 µm (metadata'da sabit)

# ──────────────────────────────────────────────────────────────────────────────
# ÖZELLİKLER — anahtarlar metadata'daki "Material" değerleriyle BİREBİR aynı.
# Lf burada J/kg (Excel kJ/kg veriyor), Tm °C (dönüşüm Hv içinde).
# ──────────────────────────────────────────────────────────────────────────────
PROPERTIES = {
    "Stainless Steel": dict(
        excel_label="Stainless Steel 316L",
        A=0.32, R=0.68, k=16.0, Cp=500.0, rho=8000.0, Tm_C=1385.0,
        Lf=290e3, alpha=4e-6,
    ),
    "Titanium": dict(
        excel_label="Titanium Ti-6Al-4V ELI (Grade 23)",
        A=0.45, R=0.55, k=6.7, Cp=526.0, rho=4430.0, Tm_C=1660.0,
        Lf=286e3, alpha=2.88e-6,
    ),
    "Silicon Wafer": dict(
        excel_label="Silicon Wafer (CZ-Si)",
        A=0.69, R=0.31, k=149.0, Cp=710.0, rho=2330.0, Tm_C=1414.0,
        Lf=1800e3, alpha=9.01e-5,
    ),
    # Değerler c1ebfe9'dan beri sabit (Al verisi gelmeden önce). Veri: 24112026 (64 nokta),
    # processdiary_6 §10. TRAIN_MATERIALS bilerek 2 malzeme kaldı (2mat tanımı).
    "Aluminium": dict(
        excel_label="Aluminium (AlMg3)",
        A=0.08, R=0.92, k=130.0, Cp=900.0, rho=2660.0, Tm_C=620.0,
        Lf=400e3, alpha=5.43e-5,
    ),
}

TRAIN_MATERIALS = ["Silicon Wafer", "Stainless Steel"]   # ön-kayıt: eğitim kümesi
HELD_OUT = "Titanium"

# Z6 negatif kontrolünün ham kolon sırası (ön-kayıt §4).
RAW_PROPERTY_COLS = ["A", "k", "Cp", "rho", "Tm_C", "Lf", "alpha"]


def enthalpy_of_removal(mat):
    """H_v [J/m³] — birim hacmi eritip kaldırmak için gereken entalpi."""
    p = PROPERTIES[mat]
    return p["rho"] * (p["Cp"] * (p["Tm_C"] + 273.15 - T0_K) + p["Lf"])


def thermal_length(mat, speed_mms):
    """L_th = sqrt(α·d/v) [m] — bekleme süresi boyunca ısıl difüzyon uzunluğu."""
    v = np.asarray(speed_mms, dtype=float) / 1000.0          # mm/s -> m/s
    return np.sqrt(PROPERTIES[mat]["alpha"] * SPOT_M / v)


def zeta(mat, speed_mms, power_w, heat_loss=True):
    """ζ [m] — geçiş başına doğal derinlik ölçeği. heat_loss=False -> ζ_ham."""
    v = np.asarray(speed_mms, dtype=float) / 1000.0
    P = np.asarray(power_w, dtype=float)
    width = np.maximum(SPOT_M, thermal_length(mat, speed_mms)) if heat_loss else SPOT_M
    return PROPERTIES[mat]["A"] * P / (v * width * enthalpy_of_removal(mat))


def fourier(mat, speed_mms):
    """Fo = α/(v·d) — boyutsuz ısı kaybı sayısı."""
    v = np.asarray(speed_mms, dtype=float) / 1000.0
    return PROPERTIES[mat]["alpha"] / (v * SPOT_M)


def features_zeta(mat, speed_mms, pass_count, power_w, heat_loss=True):
    """Z4 / Z7 özellikleri: [log(ζ), pass]."""
    return np.column_stack([np.log(zeta(mat, speed_mms, power_w, heat_loss)),
                            np.asarray(pass_count, dtype=float)])


def features_zeta_fo(mat, speed_mms, pass_count, power_w):
    """Z5 özellikleri: [log(ζ), log(Fo), pass]."""
    return np.column_stack([np.log(zeta(mat, speed_mms, power_w)),
                            np.log(fourier(mat, speed_mms)),
                            np.asarray(pass_count, dtype=float)])


def features_raw_props(mat, speed_mms, pass_count, power_w):
    """Z6 (negatif kontrol): [log(hız), pass, güç, A, k, Cp, ρ, Tm, Lf, α]."""
    n = len(np.atleast_1d(speed_mms))
    base = np.column_stack([np.log(np.asarray(speed_mms, dtype=float)),
                            np.asarray(pass_count, dtype=float),
                            np.asarray(power_w, dtype=float)])
    props = np.tile([PROPERTIES[mat][c] for c in RAW_PROPERTY_COLS], (n, 1))
    return np.hstack([base, props])


# ──────────────────────────────────────────────────────────────────────────────
# ÖZ-DENETİM
# ──────────────────────────────────────────────────────────────────────────────
def _parse_excel():
    """Excel'deki iki bloğu oku -> {excel_label: {alan: değer}}. Kırılgan olduğu
    için yalnız doğrulamada kullanılır, üretim yolunda DEĞİL."""
    d = pd.read_excel(XLSX, sheet_name="Sheet1", header=None)

    def pct(x):
        return float(str(x).replace("~", "").replace("%", "").split()[0].rstrip("³⁴")) / 100.0

    out = {}
    for i in range(len(d)):                                   # optik blok
        lab = str(d.iat[i, 0])
        if lab in {p["excel_label"] for p in PROPERTIES.values()}:
            out[lab] = dict(R=pct(d.iat[i, 2]), A=pct(d.iat[i, 3]))

    hdr = next(i for i in range(len(d)) if str(d.iat[i, 1]) == "Property (Unit)")
    cols = {str(d.iat[hdr, c]): c for c in range(2, d.shape[1])}
    rows = {"Thermal Conductivity (k) (W/m-K)": "k", "Specific Heat (Cp) (J/kg-K)": "Cp",
            "Density (rho) (kg/m3)": "rho", "Melting Point (Tm) (C)": "Tm_C",
            "Latent Heat of Fusion (Lf) (kJ/kg)": "Lf", "Thermal Diffusivity (m2/s)": "alpha"}
    for i in range(hdr + 1, len(d)):
        key = rows.get(str(d.iat[i, 1]))
        if key:
            for lab, c in cols.items():
                match = [L for L in out if L.split("(")[0].strip() in lab
                         or lab.split("(")[0].strip() in L]
                if len(match) != 1:
                    raise ValueError(
                        f"Excel ısıl blok başlığı '{lab}' {len(match)} malzemeye eşleşti "
                        f"({match}); tam olarak 1 olmalı. Sessizce atlanırsa denetim "
                        f"sahte 'GEÇTİ' verir.")
                out[match[0]][key] = float(d.iat[i, c])
    return out


def self_check(check_excel=True):
    fails = []

    def chk(name, ok, detail=""):
        print(f"  [{'GEÇTİ' if ok else 'GEÇMEDİ'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            fails.append(name)

    print("1) FİZİKSEL TUTARLILIK")
    for m, p in PROPERTIES.items():
        calc = p["k"] / (p["rho"] * p["Cp"])
        err = abs(calc - p["alpha"]) / p["alpha"]
        # Tolerans %2: Excel'in α'ları k/(ρ·Cp) ile %0.2 içinde uyuşuyor, dolayısıyla
        # %2 gevşek ama elle yapılmış bir yuvarlama hatasını (ör. 2.88e-6 -> 3e-6,
        # %4.2) yakalamaya yeter. Eski %10 eşiği böyle bir hatayı KAÇIRMIŞTI.
        chk(f"{m}: α = k/(ρ·Cp)", err < 0.02, f"hesap {calc:.3e} vs tablo {p['alpha']:.3e} (%{err*100:.2f})")
    for m, p in PROPERTIES.items():
        chk(f"{m}: A + R = 1", abs(p["A"] + p["R"] - 1.0) < 0.02, f"{p['A']+p['R']:.2f}")
    for m in PROPERTIES:
        chk(f"{m}: H_v > 0", enthalpy_of_removal(m) > 0, f"{enthalpy_of_removal(m):.3e} J/m³")

    if check_excel:
        print("\n2) EXCEL İLE KARŞILAŞTIRMA (elle kopyalanan değerler doğru mu)")
        try:
            ex = _parse_excel()
            for m, p in PROPERTIES.items():
                lab = p["excel_label"]
                if lab not in ex:
                    chk(f"{m}: Excel'de bulundu", False, lab)
                    continue
                fields = ["A", "R", "k", "Cp", "rho", "Tm_C", "Lf", "alpha"]
                # Eksik alan SESSİZCE ATLANMAZ: parse edilemeyen alan hatadır.
                missing = [f for f in fields if f not in ex[lab]]
                # Tolerans BAĞIL olmak ZORUNDA. Mutlak eşik kullanılırsa α (~1e-6)
                # tamamen eşiğin altında kalır ve kolon fiilen hiç test edilmez —
                # bu hata bir kez yapıldı ve Ti α'sının 2.88e-6 yerine 3e-6 yazılmasını
                # (%4.2) "GEÇTİ" göstererek sakladı.
                bad = []
                for f in fields:
                    if f in missing:
                        continue
                    mine = p[f] / 1e3 if f == "Lf" else p[f]     # Lf: J/kg -> kJ/kg
                    theirs = ex[lab][f]
                    rel = abs(mine - theirs) / max(abs(theirs), 1e-30)
                    if rel > 1e-6:
                        bad.append(f"{f}: kod {mine!r} vs Excel {theirs!r} (bağıl {rel:.2e})")
                chk(f"{m}: tüm alanlar Excel ile aynı", not bad and not missing,
                    "; ".join(bad + [f"PARSE EDİLEMEYEN ALAN: {missing}"] if missing else bad))
        except Exception as e:                                      # noqa: BLE001
            chk("Excel parse edildi", False, f"{type(e).__name__}: {e}")

    print("\n3) ÖLÇEK SAĞLAMASI (1.45 W, 100 mm/s, tek geçiş)")
    for m in PROPERTIES:
        z = float(zeta(m, 100, 1.45)) * 1e6
        zr = float(zeta(m, 100, 1.45, heat_loss=False)) * 1e6
        lth = float(thermal_length(m, 100)) * 1e6
        print(f"   {m:17} ζ={z:7.2f} µm   ζ_ham={zr:7.2f} µm   L_th={lth:6.2f} µm"
              f"   {'(kayıp baskın)' if lth > SPOT_M*1e6 else '(spot baskın)'}")
        chk(f"{m}: ζ sonlu ve pozitif", np.isfinite(z) and z > 0)

    print("\n4) EKSTRAPOLASYON KAYDI — ön-kayıt §5 gereği ZORUNLU")
    print(f"   Eğitim: {TRAIN_MATERIALS}   Hold-out: {HELD_OUT}")
    rows, n_ex = [], 0
    derived = {"H_v": enthalpy_of_removal, "A/H_v": lambda m: PROPERTIES[m]["A"] / enthalpy_of_removal(m)}
    for key in RAW_PROPERTY_COLS:
        vals = [PROPERTIES[t][key] for t in TRAIN_MATERIALS]
        v = PROPERTIES[HELD_OUT][key]
        inside = min(vals) <= v <= max(vals)
        n_ex += not inside
        rows.append((key, min(vals), max(vals), v, "interpolasyon" if inside
                     else f"EKSTRAPOLASYON ({'altında' if v < min(vals) else 'üstünde'})"))
    for key, fn in derived.items():
        vals = [fn(t) for t in TRAIN_MATERIALS]
        v = fn(HELD_OUT)
        inside = min(vals) <= v <= max(vals)
        rows.append((key, min(vals), max(vals), v, "interpolasyon" if inside
                     else f"EKSTRAPOLASYON ({'altında' if v < min(vals) else 'üstünde'})"))
    print(f"   {'büyüklük':<8}{'eğitim min':>13}{'eğitim maks':>13}{'Titanyum':>13}   durum")
    for key, lo, hi, v, tag in rows:
        print(f"   {key:<8}{lo:>13.4g}{hi:>13.4g}{v:>13.4g}   {tag}")
    print(f"\n   {n_ex}/{len(RAW_PROPERTY_COLS)} ham özellik ekstrapolasyon.")
    print("   NOT: ζ'nin kullandığı birleşim A/H_v'nin durumu yukarıdaki son satırdadır;")
    print("        ham kolonların durumundan FARKLI olabilir ve sonuçla birlikte raporlanır.")

    print("\n5) SPOT ÇAPI VARSAYIMI")
    try:
        import transfer_common as tc
        spots = set()
        for f in tc.METADATA_FILES:
            spots |= set(pd.read_excel(f"{tc.METADATA_DIR}/{f}")["Spot size(micron)"].unique())
        chk("tüm metadata'da spot = 15 µm", spots == {15}, f"bulunan: {sorted(spots)}")
        chk("SPOT_M kodla uyumlu", abs(SPOT_M - 15e-6) < 1e-12)
    except Exception as e:                                          # noqa: BLE001
        chk("spot çapı metadata'dan doğrulandı", False, f"{type(e).__name__}: {e}")

    print("\n6) MODELİN GERÇEK ÖZELLİKLERİNDE KAPSAMA — ön-kayıt §5 gereği ZORUNLU")
    print("   Ağaç modeli eğitim aralığının DIŞINDA sabitlenir (sınır yaprağına kilitlenir),")
    print("   o yüzden ham özelliklerin değil, modele GİREN kolonların kapsaması belirleyici.")
    try:
        import numpy as _np
        import transfer_common as tc
        raw = tc.load_raw_all()
        def _cols(m):
            d = tc.build_df(raw, m)
            s, w = d["scan_speed"].values, d["power"].values
            return dict(log_zeta=_np.log(zeta(m, s, w)),
                        log_zeta_ham=_np.log(zeta(m, s, w, heat_loss=False)),
                        log_Fo=_np.log(fourier(m, s)))
        trc = [_cols(m) for m in TRAIN_MATERIALS]
        hoc = _cols(HELD_OUT)
        print(f"   {'kol (özellik)':<22}{'eğitim min':>12}{'eğitim maks':>12}"
              f"{'Ti min':>10}{'Ti maks':>10}{'içeride':>12}")
        for key, arms in [("log_zeta", "Z4 BİRİNCİL"), ("log_zeta_ham", "Z7"), ("log_Fo", "Z5")]:
            tr = _np.concatenate([c[key] for c in trc]); ho = hoc[key]
            lo, hi = tr.min(), tr.max()
            ins = int(((ho >= lo) & (ho <= hi)).sum())
            print(f"   {key + ' (' + arms + ')':<22}{lo:>12.3f}{hi:>12.3f}"
                  f"{ho.min():>10.3f}{ho.max():>10.3f}{ins:>7}/{len(ho)}"
                  f"  {'' if ins == len(ho) else f'({len(ho)-ins} DIŞARIDA)'}")
        print("   NOT: dışarıda kalan noktalarda tahmin fiilen sınır yaprağının sabit")
        print("        değeridir; T1-T4 yorumlanırken bu pay dikkate alınmalıdır.")
    except Exception as e:                                          # noqa: BLE001
        chk("kapsama kaydı üretildi", False, f"{type(e).__name__}: {e}")

    print("\n" + "=" * 78)
    if fails:
        print(f"SONUÇ: {len(fails)} DENETİM GEÇMEDİ -> {fails}")
        return 1
    print("SONUÇ: TÜM DENETİMLER GEÇTİ.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-excel", action="store_true", help="Excel karşılaştırmasını atla")
    a = ap.parse_args()
    print(__doc__.split("=" * 80)[0].strip())
    print("=" * 78)
    sys.exit(self_check(check_excel=not a.no_excel))
