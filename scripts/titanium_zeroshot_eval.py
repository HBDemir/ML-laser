#!/usr/bin/env python3
"""
Titanyum zero-shot DEĞERLENDİRME — TEK SEFERLİK (process_6 Aşama 4)
================================================================================
    .venv-tabpfn/bin/python scripts/titanium_zeroshot_eval.py            # gerçek koşu
    .venv-tabpfn/bin/python scripts/titanium_zeroshot_eval.py --selftest # Ti OKUMADAN sınama

Ön-kayıt: process_6/processdiary_6.md §5 (T1-T4, metrikler, ekstrapolasyon kaydı),
§7 (dondurma protokolü), §9 (v1 BİRİNCİL, v2 BETİMLEYİCİ), §10 (3mat, K1/K2,
alt-küme analizi, Z3c).

Dört tahmin seti (2mat-v1, 2mat-v2, 3mat-v1, 3mat-v2) Titanyum'un ölçülen
derinliğine karşı TEK SEFERDE değerlendirilir. Bu script commit EDİLDİKTEN
sonra bir kez koşulur; çıktı dosyası varsa --force olmadan reddeder.

BÜTÜNLÜK KAPISI (ölçüm okunmadan ÖNCE; geçmezse çıkılır, Ti'ye dokunulmaz;
tüm kontroller yapılıp hepsi raporlanır, sonra durulur):
  0. (gerçek mod) `git status --porcelain` BOŞ olmalı (çalışma ağacı tamamen temiz).
  1. Bu script izlenen + commit'li + değişmemiş olmalı; ilk commit == son commit
     (aksi halde --force gerekir; meta'ya force=True yazılır).
  2. 12 girdi dosyası (4 set x predictions/coverage/meta) izlenen ve `git diff
     --quiet HEAD --` temiz olmalı.
  3. Dört predictions dosyasının her birinin SON commit'i, bu script'in İLK
     commit'inden ÖNCE olmalı (aynı commit de kabul edilmez).
  4. Z0b/Z2/Z3 pred_um: 3mat-v1 == 2mat-v1 ve 3mat-v2 == 2mat-v2 (malzeme-kör kollar).
Ti'ye bağlı OLMAYAN tüm durma noktaları (Al 64 nokta, 36/27 bölünmesi, ekstrapolasyon
tablosu, lightgbm importu, çıktı-var kontrolü) ölçüm okunmadan ÖNCE koşar.
--selftest: gerçek Ti yerine sentetik y_true; dosya YAZMAZ; adım 0, 1 (commit kısmı)
ve 3 atlanır.
"""

import argparse
import datetime
import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)                      # transfer_common göreli yol kullanıyor
import material_properties as mp  # noqa: E402
import transfer_common as tc  # noqa: E402

SCRIPT_REL = "scripts/titanium_zeroshot_eval.py"
SI, ST, TI, AL = "Silicon Wafer", "Stainless Steel", "Titanium", "Aluminium"
TI_FILE = "16112026_metadata.xlsx"

# Set adı -> (rol, tahmin dosyası öneki). Rol: §9.2 / §10.3 / §10.5.
SETS = {
    "2mat-v1": ("birincil", "titanium_zeroshot"),
    "2mat-v2": ("betimleyici", "titanium_zeroshot_v2"),
    "3mat-v1": ("birincil", "titanium_zeroshot_3mat_v1"),
    "3mat-v2": ("betimleyici", "titanium_zeroshot_3mat_v2"),
}
KINDS = ("predictions", "coverage", "meta")
INPUTS = {s: {k: f"results/{pre}_{k}.csv" for k in KINDS} for s, (_, pre) in SETS.items()}
OUTPUTS = {k: f"results/titanium_zeroshot_eval_{k}.csv"
           for k in ("metrics", "decisions", "subsets", "extrapolation", "meta")}

BLIND_2MAT = ("Z1", "Z2", "Z3")             # §5 T2: malzeme-kör kollar
BLIND_3MAT = ("Z1", "Z2", "Z3", "Z3c")      # §10.5 K2
MARGIN = 0.05                               # §5 T2 / §10.5 K1 eşiği
NEG_MAX = 0.05                              # §5 T3
N_TI = 63
EXPECTED_SPLIT = (36, 27)                   # §10.6: (içeride, dışarıda)
EQUAL_ARMS = ("Z0b", "Z2", "Z3")            # malzeme-kör kollar: 3mat == 2mat olmalı
EQUAL_TOL = 1e-9


# ── Karar kuralları (saf fonksiyonlar; --selftest eşik sınırlarını sınar) ──────
def diff(a, b):
    """a - b, kayan nokta gürültüsü eşik sınırını (örn. tam 0.05) bozmasın diye 12 hane."""
    return round(float(a) - float(b), 12)


def rule_t1(z4_r2):
    """§5 T1: Z4 R² > 0."""
    return z4_r2 > 0


def rule_t2(z4_r2, best_blind_r2):
    """§5 T2 / §10.5 K2: Z4 R² - max(malzeme-kör R²) >= 0.05."""
    return diff(z4_r2, best_blind_r2) >= MARGIN


def rule_t3(z4_adj_r2, z4_neg_frac):
    """§5 T3: Z4 tolerans-düzeltilmiş R² > 0 VE negatif tahmin oranı <= %5."""
    return z4_adj_r2 > 0 and z4_neg_frac <= NEG_MAX + 1e-12


def rule_t4(t1, t2, t3):
    """§5 T4 dalları. t3 None = değerlendirilmedi (T1 ve T2 birlikte geçmedi)."""
    if not t1:
        return "negatif bulgu: malzemeler arası zero-shot genelleme BAŞARILAMADI (Bölüm 17 sonucu Ti'de de doğrulandı)"
    if not t2:
        return "özellikler gerekli değil: malzeme-kör havuzlama kadar iyi ama daha iyi değil"
    if t3:
        return ("fiziksel-özellik tabanlı mimari DOĞRULANDI (üretim modeli LightGBM kalır) "
                "(§10: Alüminyum ile doğrulama turu artık uygulanamaz)")
    return "T1+T2 geçti, T3 geçmedi: kazanç 'KIRILGAN' (§5 T4 bu dalı AÇIKÇA tanımlamıyor)"


def rule_k1(delta):
    """§10.5 K1: Δ >= +0.05 iyileştiriyor; Δ <= -0.05 kötüleştiriyor; arası fark yok."""
    if delta >= MARGIN:
        return "iyileştiriyor"
    if delta <= -MARGIN:
        return "kötüleştiriyor"
    return "anlamlı fark yok"


# ── Git / bütünlük kapısı ─────────────────────────────────────────────────────
def git(*args, check=True):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} başarısız: {r.stderr.strip()}")
    return r


def tracked_and_clean(path):
    """İzlenen mi ve HEAD'e göre değişmemiş mi (`git diff --quiet HEAD --`)."""
    if git("ls-files", "--error-unmatch", path, check=False).returncode != 0:
        return False, "izlenmiyor"
    if git("diff", "--quiet", "HEAD", "--", path, check=False).returncode != 0:
        return False, "HEAD'e göre değişmiş"
    return True, ""


def integrity_gate(selftest, force):
    """Ölçüm okunmadan ÖNCE. Tüm kontroller yapılır, hepsi raporlanır, sonra SystemExit.
    Dönüş = (provenance sözlüğü, preds, design)."""
    prov = {"git_head": git("rev-parse", "HEAD").stdout.strip(), "force": bool(force) and not selftest}
    errors = []

    if not selftest:
        dirty = git("status", "--porcelain").stdout.strip()
        if dirty:
            errors.append("çalışma ağacı temiz değil (`git status --porcelain` boş olmalı):\n    "
                          + dirty.replace("\n", "\n    "))
        ok, why = tracked_and_clean(SCRIPT_REL)
        if not ok:
            errors.append(f"{SCRIPT_REL}: {why} (script commit edilmeden koşulamaz)")
        added = git("log", "--format=%H", "--diff-filter=A", "--", SCRIPT_REL).stdout.split()
        prov["script_first_commit"] = added[-1] if added else ""
        prov["script_last_commit"] = git("log", "--format=%H", "-1", "--", SCRIPT_REL).stdout.strip()
        prov["script_first_eq_last"] = prov["script_first_commit"] == prov["script_last_commit"]
        if not added:
            errors.append(f"{SCRIPT_REL}: commit geçmişi yok")
        elif not prov["script_first_eq_last"] and not force:
            errors.append(f"{SCRIPT_REL}: ilk commit {prov['script_first_commit'][:12]} != son commit "
                          f"{prov['script_last_commit'][:12]} (script commit'ten sonra değişmiş; --force gerekir)")

    for s, files in INPUTS.items():
        for k, f in files.items():
            ok, why = tracked_and_clean(f)
            if not ok:
                errors.append(f"{f}: {why}")

    print("Bütünlük kapısı — predictions dosyalarının son (metriksiz) commit'i:")
    first = prov.get("script_first_commit")
    for s, files in INPUTS.items():
        f = files["predictions"]
        last = git("log", "--format=%H", "-1", "--", f).stdout.strip()
        prov[f"pred_last_commit:{s}"] = last
        line = f"  {s:<8}{last[:12] or '(yok)'}"
        if not selftest and first:
            before = (last and last != first
                      and git("merge-base", "--is-ancestor", last, first, check=False).returncode == 0)
            line += "  script ilk commit'inden ÖNCE: " + ("EVET" if before else "HAYIR")
            if not before:
                errors.append(f"{f}: son commit {last[:12]} script'in ilk commit'inden "
                              f"({first[:12]}) ÖNCE değil")
        print(line)
    if not selftest:
        print(f"  script ilk commit : {prov.get('script_first_commit', '')[:12]}")
        print(f"  script son commit : {prov.get('script_last_commit', '')[:12]}")
    print(f"  HEAD              : {prov['git_head'][:12]}")

    preds, design = load_predictions()      # tahmin CSV'leri; ölçüm DEĞİL
    print("Malzeme-kör kol eşitliği (pred_um):")
    for s3, s2 in (("3mat-v1", "2mat-v1"), ("3mat-v2", "2mat-v2")):
        for arm in EQUAL_ARMS:
            dmax = float(np.abs(preds[s3][arm]["pred_um"].values - preds[s2][arm]["pred_um"].values).max())
            ok = dmax <= EQUAL_TOL
            print(f"  {s3} vs {s2} {arm}: max|Δ|={dmax:.3g}  {'EŞİT' if ok else 'EŞİT DEĞİL'}")
            if not ok:
                errors.append(f"{s3}/{arm} pred_um != {s2}/{arm} (max|Δ|={dmax:.3g} > {EQUAL_TOL})")

    if errors:
        sys.exit("DURDU — bütünlük kapısı GEÇMEDİ (ölçüm okunmadı):\n  " + "\n  ".join(errors))
    print("Bütünlük kapısı: " + ("SELFTEST — temiz-ağaç/commit-sırası/script kontrolü ATLANDI, girdi temizliği GEÇTİ"
                                  if selftest else "GEÇTİ") + "\n")
    return prov, preds, design


# ── Girdiler ──────────────────────────────────────────────────────────────────
def load_predictions():
    """{set: {arm: DataFrame(point_index sıralı)}}; her kol 63 satır, tasarım setler arası aynı."""
    out, design0 = {}, None
    for s, files in INPUTS.items():
        df = pd.read_csv(files["predictions"])
        out[s] = {}
        for arm, g in df.groupby("arm", sort=False):
            g = g.sort_values("point_index").reset_index(drop=True)
            if len(g) != N_TI or not (g["point_index"].values == np.arange(N_TI)).all():
                sys.exit(f"DURDU: {s}/{arm} point_index 0..{N_TI-1} değil ({len(g)} satır)")
            d = g[["power_W", "scan_speed_mms", "pass_count"]]
            if design0 is None:
                design0 = d
            elif not d.equals(design0):
                sys.exit(f"DURDU: {s}/{arm} tasarımı diğer kollardan farklı")
            out[s][arm] = g
    for s, arms in out.items():
        need = {"Z0a", "Z0b", "Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7"} | ({"Z3c"} if s.startswith("3mat") else set())
        if set(arms) != need:
            sys.exit(f"DURDU: {s} kol kümesi beklenenden farklı: {sorted(arms)}")
    return out, design0.reset_index(drop=True)


def align_measured(design, ti_df):
    """Ölçümü tahmin tasarımıyla (güç, hız, pass) üzerinden BİREBİR eşler; 63/63 değilse durur.
    Ayrıca point_index sırasının ölçüm çerçevesinin sırasıyla aynı olduğunu doğrular."""
    key = ["power", "scan_speed", "pass_count"]
    d = design.rename(columns={"power_W": "power", "scan_speed_mms": "scan_speed"})[key]
    if len(ti_df) != N_TI or ti_df.duplicated(key).any() or d.duplicated(key).any():
        raise SystemExit(f"DURDU: Ti çerçevesi {N_TI} benzersiz nokta değil ({len(ti_df)})")
    m = d.merge(ti_df[key + ["depth_um"]], on=key, how="left", validate="one_to_one")
    n_match = int(m["depth_um"].notna().sum())
    if n_match != N_TI:
        raise SystemExit(f"DURDU: eşleşme {n_match}/{N_TI}")
    if not ti_df[key].reset_index(drop=True).equals(d):
        raise SystemExit("DURDU: point_index sırası ölçüm çerçevesinin tasarım sırasıyla uyuşmuyor")
    return m["depth_um"].values.astype(float)


def load_measured(design):
    """GERÇEK Ti ölçümü — yalnız burada okunur; selftest'te ASLA çağrılmaz."""
    raw = tc.load_raw_all(tc.METADATA_FILES)
    return align_measured(design, tc.build_df(raw, TI))


def synthetic_measured(preds, design):
    """SELFTEST: sabit tohumlu sentetik y_true (Z1 ile Z4'ün karışımı + gürültü). Ti'ye dokunmaz."""
    rng = np.random.default_rng(20260101)
    base = 0.5 * preds["2mat-v1"]["Z1"]["pred_um"].values + 0.5 * preds["3mat-v1"]["Z4"]["pred_um"].values
    y = np.abs(base + rng.normal(0, 3.0, N_TI))
    ti_df = design.rename(columns={"power_W": "power", "scan_speed_mms": "scan_speed"}).copy()
    ti_df["depth_um"] = y
    return align_measured(design, ti_df)


# ── Hesaplar ──────────────────────────────────────────────────────────────────
def compute_metrics(preds, y):
    rows = []
    for s, (rol, _) in SETS.items():
        for arm, g in preds[s].items():
            p = g["pred_um"].values
            m = tc.metrics(y, p)
            rows.append(dict(set=s, rol=rol, arm=arm, n=len(y), **m, neg_frac=float((p < 0).mean())))
    return pd.DataFrame(rows)


def evaluate_set(mt, s, rol, blind):
    """§5 T1-T4 (veya §10.5 K2 için yalnız T2) tek set için. mt = metrik tablosu."""
    g = mt[mt["set"] == s].set_index("arm")
    z4, best = g.loc["Z4"], max(blind, key=lambda a: g.loc[a, "r2"])
    best_r2 = float(g.loc[best, "r2"])
    t1 = bool(rule_t1(z4["r2"]))
    t2 = bool(rule_t2(z4["r2"], best_r2))
    t3 = bool(rule_t3(z4["adj_r2"], z4["neg_frac"])) if (t1 and t2) else None
    base = dict(set=s, rol=rol)
    return [
        dict(base, kural="T1", degerler=f"Z4 r2={z4['r2']:.4f} (> 0)", sonuc="GEÇTİ" if t1 else "GEÇMEDİ"),
        dict(base, kural="T2", degerler=f"Z4 r2={z4['r2']:.4f}; en iyi malzeme-kör {best} r2={best_r2:.4f}; "
             f"fark={diff(z4['r2'], best_r2):+.4f} (>= {MARGIN})", sonuc="GEÇTİ" if t2 else "GEÇMEDİ"),
        dict(base, kural="T3", degerler=f"Z4 adj_r2={z4['adj_r2']:.4f} (> 0); negatif oran={z4['neg_frac']:.4f} (<= {NEG_MAX})",
             sonuc="DEĞERLENDİRİLMEDİ (T1 ve T2 birlikte geçmedi)" if t3 is None else ("GEÇTİ" if t3 else "GEÇMEDİ")),
        dict(base, kural="T4", degerler=f"T1={t1} T2={t2} T3={t3}", sonuc=rule_t4(t1, t2, t3)),
    ]


def k_decisions(mt):
    g = {s: mt[(mt["set"] == s) & (mt["arm"] == "Z4")].iloc[0] for s in SETS}
    rows = []
    for tag, rol, s3, s2 in [("K1", "birincil", "3mat-v1", "2mat-v1"),
                             ("K1", "betimleyici", "3mat-v2", "2mat-v2")]:
        a, b = float(g[s3]["r2"]), float(g[s2]["r2"])
        d = diff(a, b)
        note = " | NOT: iki R² de < 0 -> T1 geçmedi" if (a < 0 and b < 0) else ""
        rows.append(dict(set=f"{s3} - {s2}", rol=rol, kural=tag,
                         degerler=f"Z4 r2: {s3}={a:.4f}, {s2}={b:.4f}; Δ={d:+.4f} (eşik ±{MARGIN})",
                         sonuc=rule_k1(d) + note))
    rows += [r | {"kural": "K2"} for r in evaluate_set(mt, "3mat-v1", "betimleyici", BLIND_3MAT)
             if r["kural"] == "T2"]
    return rows


def subset_mask(design):
    """§10.6: Ti noktaları, 3mat-v1 eğitimindeki Al build_df noktalarının log ζ [min,max] aralığına göre.
    Ti ÖLÇÜMÜNE bağlı değil (yalnız tasarım); dönüş = (inside maskesi, lo, hi). Beklenmedikse durur."""
    files = [f for f in tc.METADATA_FILES_3MAT_V1 if f != TI_FILE]    # Ti dosyası gerekmez
    al = tc.build_df(tc.load_raw_all(files), AL)
    if len(al) != 64:
        sys.exit(f"DURDU: Al build_df {len(al)} nokta (beklenen 64)")
    lz_al = np.log(mp.zeta(AL, al["scan_speed"].values, al["power"].values))
    lo, hi = float(lz_al.min()), float(lz_al.max())
    lz_ti = np.log(mp.zeta(TI, design["scan_speed_mms"].values, design["power_W"].values))
    inside = (lz_ti >= lo) & (lz_ti <= hi)
    n_in, n_out = int(inside.sum()), int((~inside).sum())
    n_above, n_below = int((lz_ti > hi).sum()), int((lz_ti < lo).sum())
    print(f"Alt küme: Al log ζ aralığı [{lo:.3f}, {hi:.3f}]  Ti içeride/dışarıda = {n_in}/{n_out} "
          f"(üstte {n_above}, altta {n_below})")
    if (n_in, n_out) != EXPECTED_SPLIT:
        sys.exit(f"DURDU: alt küme sayıları beklenen {EXPECTED_SPLIT} ile uyuşmuyor: ({n_in}, {n_out}). "
                 "Karar verilmedi; raporla.")
    return inside, lo, hi


def subset_analysis(preds, y, mask_info):
    inside, lo, hi = mask_info
    rows = []
    for name, mask in [("içeride", inside), ("dışarıda", ~inside)]:
        r2_2 = tc.metrics(y[mask], preds["2mat-v1"]["Z4"]["pred_um"].values[mask])["r2"]
        r2_3 = tc.metrics(y[mask], preds["3mat-v1"]["Z4"]["pred_um"].values[mask])["r2"]
        rows.append(dict(alt_kume=name, n=int(mask.sum()), al_logzeta_min=lo, al_logzeta_max=hi,
                         z4_r2_2mat_v1=r2_2, z4_r2_3mat_v1=r2_3, delta=diff(r2_3, r2_2)))
    return pd.DataFrame(rows)


def extrapolation_table():
    """§5 + §10.6: Ti özelliklerinin eğitim malzemelerinin [min,max]'ına göre durumu.
    Türetilmiş: material_properties.self_check'teki H_v ve A/H_v (ζ'nin kullandığı birleşim)."""
    quantities = {c: (lambda m, c=c: mp.PROPERTIES[m][c]) for c in mp.RAW_PROPERTY_COLS}
    quantities["H_v"] = mp.enthalpy_of_removal
    quantities["A/H_v"] = lambda m: mp.PROPERTIES[m]["A"] / mp.enthalpy_of_removal(m)
    rows = []
    for label, mats in [("2mat (Silicon+Steel)", [SI, ST]), ("3mat (Silicon+Steel+Aluminium)", [SI, ST, AL])]:
        for q, fn in quantities.items():
            vals = [fn(m) for m in mats]
            lo, hi, v = min(vals), max(vals), fn(TI)
            status = "interpolasyon" if lo <= v <= hi else f"EKSTRAPOLASYON ({'altında' if v < lo else 'üstünde'})"
            rows.append(dict(egitim_kumesi=label, buyukluk=q, egitim_min=lo, egitim_max=hi,
                             titanyum=v, durum=status))
    return pd.DataFrame(rows)


def sha256(path):
    with open(os.path.join(ROOT, path), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ── Selftest: eşik mantığı ────────────────────────────────────────────────────
def threshold_selftest():
    print("Eşik mantığı sınaması (elle seçilmiş Δ değerleri):")
    cases = [(0.049, False, "anlamlı fark yok"), (0.05, True, "iyileştiriyor"),
             (-0.05, False, "kötüleştiriyor"), (-0.049, False, "anlamlı fark yok"),
             (0.0, False, "anlamlı fark yok")]
    bad = 0
    for dlt, t2_exp, k1_exp in cases:
        best = 0.3
        # T2: fark = Z4 - best; kayan nokta gürültüsü (0.3+0.05-0.3 != 0.05) kasıtlı dahil
        t2 = rule_t2(best + dlt, best)
        k1 = rule_k1(diff(best + dlt, best))
        ok = (t2 == t2_exp) and (k1 == k1_exp)
        bad += not ok
        print(f"  Δ={dlt:+.3f}  T2={t2!s:<5} (beklenen {t2_exp!s:<5})  K1={k1:<17} (beklenen {k1_exp})  "
              f"{'OK' if ok else 'HATA'}")
    for r2, exp in [(1e-9, True), (0.0, False), (-0.1, False)]:
        ok = rule_t1(r2) == exp
        bad += not ok
        print(f"  T1 r2={r2:+.0e} -> {rule_t1(r2)} {'OK' if ok else 'HATA'}")
    for adj, neg, exp in [(0.1, 0.05, True), (0.1, 0.0508, False), (0.0, 0.0, False), (0.1, 3 / 63, True), (0.1, 4 / 63, False)]:
        ok = rule_t3(adj, neg) == exp
        bad += not ok
        print(f"  T3 adj_r2={adj} neg={neg:.4f} -> {rule_t3(adj, neg)} {'OK' if ok else 'HATA'}")
    for combo, exp in [((False, False, None), "negatif"), ((True, False, None), "gerekli değil"),
                       ((True, True, True), "DOĞRULANDI"), ((True, True, False), "KIRILGAN")]:
        ok = exp in rule_t4(*combo)
        bad += not ok
        print(f"  T4 {combo} -> {'OK' if ok else 'HATA'}")
    # 63/63 eşleşme kapısı: bir satır eksikse durmalı
    try:
        d = pd.DataFrame(dict(power_W=[1.45] * 3, scan_speed_mms=[10, 50, 100], pass_count=[1, 1, 1]))
        align_measured(d, d.rename(columns={"power_W": "power", "scan_speed_mms": "scan_speed"}).assign(depth_um=1.0))
        print("  eşleşme kapısı: HATA (63 olmayan çerçeveyi kabul etti)")
        bad += 1
    except SystemExit:
        print("  eşleşme kapısı: 63 olmayan çerçeve reddedildi OK")
    if bad:
        sys.exit(f"SELFTEST BAŞARISIZ: {bad} eşik sınaması hatalı")
    print()


# ── Ana akış ──────────────────────────────────────────────────────────────────
def main(selftest, force):
    if selftest:
        print("=" * 70 + "\nSELFTEST — gerçek ölçüm değil (sentetik y_true; dosya YAZILMAZ)\n" + "=" * 70 + "\n")
        threshold_selftest()
    else:
        existing = [p for p in OUTPUTS.values() if os.path.exists(os.path.join(ROOT, p))]
        if existing and not force:
            sys.exit("DURDU: çıktı zaten var (tek seferlik değerlendirme): " + ", ".join(existing)
                     + "\nBilerek üzerine yazmak için --force ver.")
    prov, preds, design = integrity_gate(selftest, force)   # ölçüm HENÜZ okunmadı

    # Ti'ye bağlı OLMAYAN tüm durma noktaları — ölçüm okunmadan ÖNCE
    mask_info = subset_mask(design)
    ext = extrapolation_table()
    meta = []
    if not selftest:
        import lightgbm as lgb
        dep_files = ["scripts/transfer_common.py", "scripts/material_properties.py", SCRIPT_REL,
                     os.path.relpath(mp.XLSX, ROOT)]
        dep_files += [f"{tc.METADATA_DIR}/{f}"
                      for f in sorted(set(tc.METADATA_FILES_3MAT_V1) | set(tc.METADATA_FILES_3MAT_V2))]
        meta = [("git_head_at_eval", prov["git_head"]), ("script_first_commit", prov["script_first_commit"]),
                ("script_last_commit", prov["script_last_commit"]),
                ("script_first_eq_last", prov["script_first_eq_last"]), ("force", prov["force"]),
                ("python", sys.version.split()[0]), ("numpy", np.__version__), ("pandas", pd.__version__),
                ("lightgbm", lgb.__version__)]
        meta += [(k, v) for k, v in prov.items() if k.startswith("pred_last_commit:")]
        meta += [(f"sha256:{p}", sha256(p)) for files in INPUTS.values() for p in files.values()]
        meta += [(f"sha256:{p}", sha256(p)) for p in dep_files]

    # Ölçüm burada okunur; bundan sonra yalnız Ti'ye bağlı kontrol (eşleşme) kalır
    y = synthetic_measured(preds, design) if selftest else load_measured(design)
    print(f"Eşleşme: {N_TI}/{N_TI} nokta (güç, hız, pass) üzerinden birebir; point_index sırası uyuşuyor.\n")

    mt = compute_metrics(preds, y)
    dec = []
    for s in ("2mat-v1", "2mat-v2"):
        dec += evaluate_set(mt, s, SETS[s][0], BLIND_2MAT)
    dec += k_decisions(mt)
    dec = pd.DataFrame(dec)
    sub = subset_analysis(preds, y, mask_info)

    # alt küme Δ etiketsiz (§10.6: yalnız rapor); konsol özeti
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 120)
    show = ["set", "arm", "r2", "rmse", "mae", "median_ae", "adj_r2", "adj_rmse", "tol_accuracy", "neg_frac"]
    print("\nMETRİKLER (pooled, 63 Ti noktası)")
    for s, (rol, _) in SETS.items():
        print(f"\n[{s}] rol={rol}")
        print(mt[mt["set"] == s][show[1:]].round(4).to_string(index=False))
    print("\nKARAR KURALLARI")
    for _, r in dec.iterrows():
        print(f"  [{r['set']:<18}|{r['rol']:<11}] {r['kural']:<3} {r['degerler']}  =>  {r['sonuc']}")
    print("\nALT KÜME (Z4 r2, alt kümenin kendi ortalamasıyla)")
    print(sub.round(4).to_string(index=False))
    print("\nEKSTRAPOLASYON KAYDI")
    print(ext.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    if selftest:
        print("\nSELFTEST — gerçek ölçüm değil. Hiçbir dosya yazılmadı. Ti ölçümü okunmadı.")
        return

    meta.append(("utc_timestamp", datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")))
    out = {"metrics": mt, "decisions": dec, "subsets": sub, "extrapolation": ext,
           "meta": pd.DataFrame(meta, columns=["key", "value"])}
    for k, df in out.items():
        df.to_csv(os.path.join(ROOT, OUTPUTS[k]), index=False)
    print("\nYazıldı:\n  " + "\n  ".join(OUTPUTS.values()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Titanyum zero-shot TEK SEFERLİK değerlendirme")
    ap.add_argument("--selftest", action="store_true", help="sentetik y_true; dosya yazmaz; Ti okumaz")
    ap.add_argument("--force", action="store_true", help="var olan çıktıların üzerine yazmaya izin ver")
    a = ap.parse_args()
    main(a.selftest, a.force)
