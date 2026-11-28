#!/usr/bin/env python3
"""
Colab notebook'u için ham veri ihracı (notebooks/laser_nn_colab.ipynb girdileri)
================================================================================
    python3 scripts/export_colab_raw.py

Üretir:
  colab_nn/raw_points.csv          tc.METADATA_FILES_3MAT_V2'deki HAM satırlar
                                   (transfer_common.load_raw_all ile aynı dedup;
                                   21072026 ve 25112026 YOK)
  colab_nn/material_properties.csv malzeme özellikleri + SPOT_M, T0_K sabitleri
Her malzeme için build_df nokta sayısı beklenenle (597/60/64/63) karşılaştırılır.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import transfer_common as tc          # noqa: E402
import material_properties as mp      # noqa: E402

OUT = os.path.join(ROOT, "colab_nn")
EXPECTED = {"Silicon Wafer": 597, "Stainless Steel": 60, "Aluminium": 64, "Titanium": 63}
COLS = ["material", "power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"]


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for f in tc.METADATA_FILES_3MAT_V2:
        d = pd.read_excel(f"{tc.METADATA_DIR}/{f}")
        d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
               "Sample date", "Sample no"]].copy()
        d.columns = COLS
        d["source_file"] = f
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    # load_raw_all ile aynı dedup: "eski veri kazanır" (ilk satır tutulur)
    raw = raw.drop_duplicates(subset=["material", "power", "scan_speed", "pass_count",
                                      "sample_date", "sample_no"], keep="first")
    raw = raw.rename(columns={"power": "power_W", "scan_speed": "scan_speed_mms"})
    raw = raw[raw["material"].isin(EXPECTED)].reset_index(drop=True)
    assert not {"21072026_metadata.xlsx", "25112026_metadata.xlsx"} & set(raw["source_file"])
    raw.to_csv(os.path.join(OUT, "raw_points.csv"), index=False)

    # Kaynak doğrulama: ihraç edilen ham satırlardan build_df == tc.build_df
    ref = tc.load_raw_all(tc.METADATA_FILES_3MAT_V2)
    for m, n in EXPECTED.items():
        a = (raw[raw.material == m].groupby(["power_W", "scan_speed_mms", "pass_count"], as_index=False)
             .agg(depth_um=("depth_um", "mean")))
        b = tc.build_df(ref, m)
        assert len(a) == len(b) == n, (m, len(a), len(b), n)
        assert abs(a["depth_um"].values - b["depth_um"].values).max() < 1e-12
        print(f"{m:16} ham satır {int((raw.material == m).sum()):4d}  nokta {len(a):4d} (beklenen {n})")
    print(f"toplam ham satır: {len(raw)}")

    rows = []
    for m, p in mp.PROPERTIES.items():
        rows.append(dict(material=m, A=p["A"], R=p["R"], k=p["k"], Cp=p["Cp"], rho=p["rho"],
                         Tm_C=p["Tm_C"], Lf=p["Lf"], alpha=p["alpha"],
                         SPOT_M=mp.SPOT_M, T0_K=mp.T0_K))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "material_properties.csv"), index=False)
    print("yazıldı: colab_nn/raw_points.csv, colab_nn/material_properties.csv")


if __name__ == "__main__":
    main()
