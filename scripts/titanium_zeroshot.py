#!/usr/bin/env python3
"""
Titanyum zero-shot tahminleri — DONDURMA KOŞUSU (process_6 Aşama 3)
================================================================================
    python3 scripts/titanium_zeroshot.py

Ön-kayıt: process_6/processdiary_6.md §4 (kollar), §7 (dondurma protokolü).

BU SCRIPT KASITLI OLARAK HİÇBİR METRİK HESAPLAMAZ.
Ne R², ne RMSE, ne hata, ne artık. Titanyum'un ÖLÇÜLEN derinlikleri bu script'te
hiç okunmaz ve çıktı dosyasına hiç yazılmaz — çıktı saf tahmindir. Metrikler ayrı
bir script'te (`titanium_zeroshot_eval.py`), bu dosyanın çıktısı commit EDİLDİKTEN
sonra hesaplanır. Böylece "tahminleri ölçümü gördükten sonra ayarladık" iddiası
git geçmişiyle çürütülebilir olur.

Eğitim: Silicon (597 nokta, 4 güç seviyesi) + Steel (44 nokta) TAM VERİ.
Titanyum eğitimde hiç kullanılmaz; yalnız (güç, hız, pass) tasarımı okunur.
Hiperparametreler: transfer_common.FIXED_PARAMS / FIXED_ROUNDS — Steel verisine
bakılmadan seçilmişti, Titanyum'a da bakılmadan kullanılıyor. Hiçbir ayar yapılmaz.

KOLLAR (ön-kayıt §4):
  Z0a sabit: havuzlanmış (Silicon+Steel) eğitim derinliklerinin ortalaması
  Z0b sabit: Steel eğitim derinliklerinin ortalaması
  Z1  malzeme-kör, Silicon+Steel eğitimi, [log(hız), pass, güç]
  Z2  malzeme-kör, yalnız Silicon, [log(hız), pass, güç]
  Z3  malzeme-kör, yalnız Steel, [log(hız), pass, güç]
  Z4  BİRİNCİL — fizik, Silicon+Steel, [log(ζ), pass]
  Z5  fizik + Fo, Silicon+Steel, [log(ζ), log(Fo), pass]
  Z6  negatif kontrol — ham özellik kolonları
  Z7  ablasyon kontrolü — [log(ζ_ham), pass] (ısı kaybı terimi yok)

--train 3mat (processdiary_6 §10): havuz = Silicon+Steel+Aluminium (Z0a, Z1, Z4-Z7);
Z0b/Z2/Z3 aynı; YENİ Z3c = malzeme-kör, yalnız Aluminium, [log(hız), pass, güç].
Çıktılar results/titanium_zeroshot_3mat_{v1,v2}_*.csv. Varsayılan --train 2mat değişmez.

Çıktı: results/titanium_zeroshot_predictions.csv  (arm, point_index, power_W,
scan_speed_mms, pass_count, pred_um)  — ÖLÇÜM KOLONU YOK.
"""

import argparse
import hashlib
import os
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)                      # transfer_common göreli yol kullanıyor
import material_properties as mp  # noqa: E402
import transfer_common as tc  # noqa: E402

# v1 = dondurulmuş çıktılar (METADATA_FILES); v2 = düzeltilmiş Steel listesi
# (METADATA_FILES_V2, bkz. transfer_common) — AYRI dosyalara yazılır.
SI, ST, TI = "Silicon Wafer", "Stainless Steel", "Titanium"
AL = "Aluminium"
# --train 3mat: Alüminyum de eğitim havuzunda (processdiary_6 §10). Ek kol: Z3c.


def fit(X, y):
    return lgb.train(tc.FIXED_PARAMS, lgb.Dataset(X, label=y, free_raw_data=False),
                     num_boost_round=tc.FIXED_ROUNDS)


def titanium_design(raw):
    """Titanyum'un YALNIZ tasarımını döndürür (güç, hız, pass) — derinlik YOK.

    Ölçülen derinlik bu fonksiyonun yerel kapsamında kalır ve dışarı HİÇ çıkmaz.
    Bariyer bir `assert` değil bir kapsam sınırıdır: `python3 -O` altında da,
    ileride kod değişse de derinlik çağırana ulaşamaz.
    """
    ti = tc.build_df(raw, TI)                 # derinlik burada var
    design = ti.drop(columns="depth_um")      # ve burada bırakılıyor
    if "depth_um" in design.columns:
        raise AssertionError("depth_um düşürülemedi — dondurma iptal")
    return design


def paths(data_version, train="2mat"):
    tag = "" if data_version == "v1" else f"_{data_version}"
    if train == "3mat":
        tag = f"_3mat_{data_version}"
    return tuple(os.path.join(ROOT, f"results/titanium_zeroshot{tag}_{k}.csv")
                 for k in ("predictions", "coverage", "meta"))


def git_dirty_files():
    """Çalışma ağacındaki kirli dosyalar (git status --porcelain satırları).
    Çıktılar YAZILMADAN önce çağrılmalı — yoksa script kendi çıktısını kirli sayar."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        return [l for l in out.splitlines() if l.strip()]
    except Exception:                                               # noqa: BLE001
        return None


def metadata_files(data_version, train="2mat"):
    if train == "3mat":
        return tc.METADATA_FILES_3MAT_V1 if data_version == "v1" else tc.METADATA_FILES_3MAT_V2
    return tc.METADATA_FILES if data_version == "v1" else tc.METADATA_FILES_V2


def training_frames(raw, train="2mat"):
    """Eğitim çerçeveleri: {malzeme: build_df}, sıra = havuz sırası (Silicon, Steel[, Aluminium]).
    Model eğitmez, Titanyum'a dokunmaz — verify_3mat_data.py n_train kontrolü için de kullanır."""
    mats = [SI, ST] + ([AL] if train == "3mat" else [])
    return {m: tc.build_df(raw, m) for m in mats}


def main(data_version="v1", train="2mat"):
    OUT, COV, META = paths(data_version, train)
    dirty_at_start = git_dirty_files()   # çıktılar yazılmadan ÖNCE
    files = metadata_files(data_version, train)
    raw = tc.load_raw_all(files)
    frames = training_frames(raw, train)
    si, st = frames[SI], frames[ST]
    n_train = sum(len(d) for d in frames.values())
    ti_design = titanium_design(raw)
    print("Eğitim: " + " + ".join(f"{m.split()[0]} {len(d)}" for m, d in frames.items())
          + f" = {n_train} nokta")
    print(f"Hedef : Titanyum {len(ti_design)} nokta (yalnız tasarım; ölçüm OKUNMUYOR)")
    print(f"Hiperparametre: FIXED_PARAMS, {tc.FIXED_ROUNDS} round\n")

    y_si, y_st = si["depth_um"].values, st["depth_um"].values
    y_pool = np.concatenate([d["depth_um"].values for d in frames.values()])

    def mk(df):
        """Malzeme-kör özellikler: [log(hız), pass, güç]. Malzeme BİLEREK yok sayılır
        (Z1/Z2/Z3'ün tanımı bu — modele hangi malzeme olduğu söylenmez)."""
        return tc.make_features(df["scan_speed"].values, df["pass_count"].values, df["power"].values)

    Xsi, Xst = mk(si), mk(st)
    Xpool = np.vstack([mk(d) for d in frames.values()])
    Xti = mk(ti_design)

    # fizik tabanlı özellikler (malzeme ζ/Fo içinde taşınıyor)
    def phys(df, mat, kind):
        s, p, w = df["scan_speed"].values, df["pass_count"].values, df["power"].values
        if kind == "zeta":
            return mp.features_zeta(mat, s, p, w)
        if kind == "zeta_fo":
            return mp.features_zeta_fo(mat, s, p, w)
        if kind == "zeta_raw":
            return mp.features_zeta(mat, s, p, w, heat_loss=False)
        if kind == "props":
            return mp.features_raw_props(mat, s, p, w)
        raise ValueError(kind)

    def pool_phys(kind):
        return np.vstack([phys(d, m, kind) for m, d in frames.items()])

    n = len(ti_design)
    preds = {
        "Z0a": np.full(n, y_pool.mean()),
        "Z0b": np.full(n, y_st.mean()),
        "Z1": fit(Xpool, y_pool).predict(Xti),
        "Z2": fit(Xsi, y_si).predict(Xti),
        "Z3": fit(Xst, y_st).predict(Xti),
        "Z4": fit(pool_phys("zeta"), y_pool).predict(phys(ti_design, TI, "zeta")),
        "Z5": fit(pool_phys("zeta_fo"), y_pool).predict(phys(ti_design, TI, "zeta_fo")),
        "Z6": fit(pool_phys("props"), y_pool).predict(phys(ti_design, TI, "props")),
        "Z7": fit(pool_phys("zeta_raw"), y_pool).predict(phys(ti_design, TI, "zeta_raw")),
    }

    if train == "3mat":     # Z3c: malzeme-kör, yalnız Alüminyum (Z3'ün hemen ardına)
        al = frames[AL]
        z3c = fit(mk(al), al["depth_um"].values).predict(Xti)
        preds = {k2: v2 for k, v in preds.items()
                 for k2, v2 in ([(k, v), ("Z3c", z3c)] if k == "Z3" else [(k, v)])}

    rows = []
    train_lbl = "+".join(frames)
    for arm, pr in preds.items():
        d = ti_design.reset_index(drop=True)
        rows.append(pd.DataFrame(dict(
            arm=arm, train_materials=train_lbl, point_index=np.arange(n),
            power_W=d["power"].values, scan_speed_mms=d["scan_speed"].values,
            pass_count=d["pass_count"].values, pred_um=np.asarray(pr, dtype=float))))
    pd.concat(rows, ignore_index=True).to_csv(OUT, index=False)

    # ── KAPSAMA KAYDI (ön-kayıt §5; T1-T4'ten ÖNCE donar) ────────────────────
    # Ağaç modeli eğitim aralığının dışında sınır yaprağına kilitlenir, o yüzden
    # modele GİREN kolonların kapsaması sonucun yorumu için zorunlu.
    cov = []
    for key, fn, used_by in [
            ("log_zeta", lambda m, d: np.log(mp.zeta(m, d["scan_speed"].values, d["power"].values)), "Z4"),
            ("log_zeta_ham", lambda m, d: np.log(mp.zeta(m, d["scan_speed"].values, d["power"].values,
                                                         heat_loss=False)), "Z7"),
            ("log_Fo", lambda m, d: np.log(mp.fourier(m, d["scan_speed"].values)), "Z5")]:
        tr = np.concatenate([fn(m, d) for m, d in frames.items()])
        ho = fn(TI, ti_design)
        inside = int(((ho >= tr.min()) & (ho <= tr.max())).sum())
        cov.append(dict(feature=key, used_by=used_by, train_min=tr.min(), train_max=tr.max(),
                        titanium_min=ho.min(), titanium_max=ho.max(),
                        n_inside=inside, n_total=len(ho),
                        frac_inside=round(inside / len(ho), 4)))
    pd.DataFrame(cov).to_csv(COV, index=False)

    # ── PROVENANCE ───────────────────────────────────────────────────────────
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
    except Exception:                                               # noqa: BLE001
        sha = "bilinmiyor"
    meta = [("git_commit_at_run", sha), ("lightgbm", lgb.__version__),
            ("numpy", np.__version__), ("pandas", pd.__version__),
            ("python", sys.version.split()[0]),
            ("train_materials", train_lbl), ("n_train", n_train),
            ("n_titanium", n), ("fixed_rounds", tc.FIXED_ROUNDS),
            ("fixed_params", str(tc.FIXED_PARAMS)), ("spot_m", mp.SPOT_M), ("T0_K", mp.T0_K),
            ("metrics_computed", "HAYIR — ön-kayıt §7, metrikler ayrı script'te")]
    if data_version != "v1" or train == "3mat":     # 2mat-v1 meta formatı değişmez
        meta += [("data_version", data_version), ("metadata_files", ";".join(files))]
        if train == "3mat":
            meta += [("train", train)] + [(f"n_train:{m}", len(d)) for m, d in frames.items()]
        for f in files:
            with open(os.path.join(ROOT, tc.METADATA_DIR, f), "rb") as fh:
                meta.append((f"sha256:{f}", hashlib.sha256(fh.read()).hexdigest()))
        if dirty_at_start is None:
            meta.append(("git_dirty", "bilinmiyor"))
        else:
            meta.append(("git_dirty", bool(dirty_at_start)))
            meta.append(("git_dirty_files", ";".join(dirty_at_start)))
    pd.DataFrame(meta, columns=["key", "value"]).to_csv(META, index=False)

    print("Üretilen tahminler (yalnız tahmin dağılımı — ölçümle KARŞILAŞTIRILMADI):")
    print(f"  {'kol':<5}{'min':>9}{'medyan':>9}{'maks':>9}{'negatif':>9}")
    for arm, pr in preds.items():
        pr = np.asarray(pr, dtype=float)
        print(f"  {arm:<5}{pr.min():>9.2f}{np.median(pr):>9.2f}{pr.max():>9.2f}"
              f"{(pr < 0).sum():>6}/{n}")

    print("\nKapsama (modele giren kolonlar; aralık dışı = sınır yaprağı sabiti):")
    for c in cov:
        print(f"  {c['feature']:<14}({c['used_by']}) {c['n_inside']:>3}/{c['n_total']} içeride"
              f"  (%{c['frac_inside']*100:.0f})")

    print(f"\nYazıldı:\n  {OUT}\n  {COV}\n  {META}")
    print("\nMETRİK HESAPLANMADI. Sıradaki adım: bu üç dosyayı COMMIT et, sonra")
    print("T1-T4'ü ayrı bir script'te değerlendir.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Titanyum zero-shot DONDURMA koşusu")
    ap.add_argument("--force", action="store_true",
                    help="dondurulmuş çıktının üzerine yazmaya izin ver")
    ap.add_argument("--data", choices=["v1", "v2"], default="v1",
                    help="veri listesi: v1 (varsayılan, dondurulmuş) veya v2 (21072026 yerine 17072026)")
    ap.add_argument("--train", choices=["2mat", "3mat"], default="2mat",
                    help="eğitim havuzu: 2mat (Silicon+Steel, varsayılan) veya 3mat (+Alüminyum, ek kol Z3c)")
    a = ap.parse_args()
    out = paths(a.data, a.train)[0]
    if os.path.exists(out) and not a.force:
        sys.exit(f"DURDU: {out} zaten var (dondurulmuş kanıt dosyası).\n"
                 "Metrikler hesaplandıktan sonra üzerine yazmak kanıt değerini yok eder.\n"
                 "Bilerek yeniden üretmek için --force ver.")
    main(a.data, a.train)
