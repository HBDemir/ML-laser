#!/usr/bin/env python3
"""
Ortak modül — Sıralı transfer + continual learning (Si → Steel → Al → Ti)
================================================================================
Plan adım 1: grup eşleme + türetilmiş özellikler. Model/eğitim kodu YOK.
Import edildiğinde yan etkisi yoktur; veri okumak için `load_points()` çağrılır
(repo kökünden, `transfer_common.METADATA_DIR` göreli yolu nedeniyle).

    import sys; sys.path.insert(0, "scripts")
    from continual_common import load_points

GRUP TANIMI (bölme sızıntısını önlemek için): aynı fiziksel numuneden gelen
noktalar AYNI bölmeye gitmeli. Steel/Al/Ti'de bir numune (Sample date + Sample no)
tek bir (güç, hız) çiftine karşılık gelir; Silicon'da bir numune birden fazla
(güç, hız) taşıyabilir. Genel çözüm: ham satırlarda numune ↔ (güç, hız) düğümleri
üzerinde union-find; bağlı bileşen = grup. Bir (güç, hız) çiftinin tüm pass'leri
aynı numunede olduğundan grup, o çiftin tüm pass noktalarını içerir.

MALZEME ÖZELLİK VEKTÖRÜ: p = log(özellik) − log(özellik_Silicon). Silicon'da
TAM 0 (aynı değerin logları farkı). Çıkarılan referans Silicon: sıralı akışın
ilk malzemesi.
"""

import numpy as np
import pandas as pd

import transfer_common as tc
import material_properties as mp

# Sıralı transfer sırası (kullanıcı kararı 27.11.2026) ve kimlik önekleri.
MATERIALS = ["Silicon Wafer", "Stainless Steel", "Aluminium", "Titanium"]
PREFIX = {"Silicon Wafer": "SI", "Stainless Steel": "ST", "Aluminium": "AL", "Titanium": "TI"}
REF_MATERIAL = "Silicon Wafer"

# Beklenen nokta ve grup sayıları (build_df, METADATA_FILES_3MAT_V2).
EXPECTED_POINTS = {"Silicon Wafer": 597, "Stainless Steel": 60, "Aluminium": 64, "Titanium": 63}
EXPECTED_GROUPS = {"Silicon Wafer": 126, "Stainless Steel": 20, "Aluminium": 16, "Titanium": 22}

# p vektörü: [A, H_v, alpha, Tm_K] ve ablasyon için 7 ham özellik.
PROP_COLS = ["p_A", "p_Hv", "p_alpha", "p_Tm"]
RAWPROP_COLS = [f"rp_{c}" for c in mp.RAW_PROPERTY_COLS]
FEATURE_COLS = ["power", "scan_speed", "pass_count", "log_zeta", "log_fo", "log_pass"]
ID_COLS = ["point_id", "material", "group_id"]
ALL_FEATURE_COLS = FEATURE_COLS + PROP_COLS + RAWPROP_COLS


def _property_values(mat):
    """{sütun: ham değer} — p vektörü için (Tm Kelvin'e çevrilir)."""
    p = mp.PROPERTIES[mat]
    return {"p_A": p["A"], "p_Hv": mp.enthalpy_of_removal(mat),
            "p_alpha": p["alpha"], "p_Tm": p["Tm_C"] + 273.15}


def _raw_property_values(mat):
    return {f"rp_{c}": mp.PROPERTIES[mat][c] for c in mp.RAW_PROPERTY_COLS}


def material_vectors(mat):
    """(p, rp) sözlükleri: log(özellik) − log(özellik_Silicon)."""
    out = {}
    for fn in (_property_values, _raw_property_values):
        cur, ref = fn(mat), fn(REF_MATERIAL)
        out.update({k: float(np.log(cur[k]) - np.log(ref[k])) for k in cur})
    return out


def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def assign_groups(raw_mat):
    """Tek malzemenin ham satırlarından {(power, scan_speed): bileşen_no}.
    Düğümler: ("S", sample_date, sample_no) ve ("P", power, scan_speed); her
    satır numune ↔ (güç, hız) kenarıdır. Bileşenler, en küçük (güç, hız)
    çiftine göre sıralanıp 0..n-1 numaralanır (deterministik)."""
    parent = {}
    for r in raw_mat.itertuples(index=False):
        s, p = ("S", int(r.sample_date), int(r.sample_no)), ("P", float(r.power), int(r.scan_speed))
        for n in (s, p):
            parent.setdefault(n, n)
        parent[_find(parent, s)] = _find(parent, p)

    pairs = sorted({n for n in parent if n[0] == "P"}, key=lambda n: (n[1], n[2]))
    comp_no, mapping = {}, {}
    for n in pairs:
        root = _find(parent, n)
        comp_no.setdefault(root, len(comp_no))
        mapping[(n[1], n[2])] = comp_no[root]

    # Tutarlılık: her numunenin tüm (güç, hız) çiftleri aynı bileşende olmalı.
    for r in raw_mat.itertuples(index=False):
        s = ("S", int(r.sample_date), int(r.sample_no))
        assert _find(parent, s) == _find(parent, ("P", float(r.power), int(r.scan_speed))), \
            "numune ile (güç,hız) farklı bileşende"
    sample_comps = {}
    for r in raw_mat.itertuples(index=False):
        sample_comps.setdefault((int(r.sample_date), int(r.sample_no)), set()).add(
            mapping[(float(r.power), int(r.scan_speed))])
    assert all(len(c) == 1 for c in sample_comps.values()), "bir numune birden fazla gruba düşüyor"
    return mapping


def load_points(files=None):
    """4 malzemenin build_df noktaları + group_id + türetilmiş özellikler.
    files=None -> tc.METADATA_FILES_3MAT_V2. depth_um dahil döner (bölme dosyası
    yazarken ayrılır). Sıralama: MATERIALS sırası, sonra (power, scan_speed, pass)."""
    raw_all = tc.load_raw_all(tc.METADATA_FILES_3MAT_V2 if files is None else files)
    frames = []
    for mat in MATERIALS:
        raw_mat = raw_all[raw_all["material"] == mat]
        mapping = assign_groups(raw_mat)
        df = tc.build_df(raw_all, mat)
        comp = np.array([mapping[(p, s)] for p, s in zip(df["power"], df["scan_speed"])])
        # (güç, hız) -> grup eşlemesi fonksiyon olduğundan bir nokta tek gruba düşer;
        # yine de açıkça doğrula: aynı (güç, hız)'nin tüm pass'leri aynı grupta.
        assert (df.assign(c=comp).groupby(["power", "scan_speed"])["c"].nunique() == 1).all()
        pre = PREFIX[mat]
        df.insert(0, "material", mat)
        df.insert(0, "group_id", [f"{pre}_G{c:03d}" for c in comp])
        df.insert(0, "point_id", [f"{pre}_p{p:g}_v{s}_n{n}" for p, s, n in
                                  zip(df["power"], df["scan_speed"], df["pass_count"])])
        s, w = df["scan_speed"].values, df["power"].values
        df["log_zeta"] = np.log(mp.zeta(mat, s, w, heat_loss=True))
        df["log_fo"] = np.log(mp.fourier(mat, s))
        df["log_pass"] = np.log(df["pass_count"].values.astype(float))
        for k, v in material_vectors(mat).items():
            df[k] = v
        frames.append(df)
    pts = pd.concat(frames, ignore_index=True)
    assert pts["point_id"].is_unique, "point_id benzersiz değil"
    assert pts.groupby("group_id")["material"].nunique().max() == 1
    return pts[ID_COLS + ALL_FEATURE_COLS + ["depth_um"]]
