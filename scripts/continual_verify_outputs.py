#!/usr/bin/env python3
"""
Plan adım 7 — Colab çıktı doğrulayıcı (select/ veya final/ klasörü)
================================================================================
    python scripts/continual_verify_outputs.py <select|final klasörü> [--phase select|final]
        [--splits results/continual_splits.csv] [--selection <commit'li selected_config.json>]
        [--payload-manifest <MANIFEST.sha256>] [--allow-dryrun] [--require-clean]

Kontroller (hepsi sonunda PASS/FAIL; herhangi biri başarısızsa exit 1):
  ortak : OUT_MANIFEST.sha256 sha'ları (eksik/fazla/bozuk dosya yok); beklenen dosya
          kümesi; payload MANIFEST (klasördeki PAYLOAD_MANIFEST.sha256 ya da
          --payload-manifest) ile env.json inputs_sha256 eşleşmesi; git_commit
          (repoda varsa var olduğu doğrulanır) ve git_dirty raporu; env.json'da
          torch/cihaz kaydı; script_sha256; NaN yok. `git show <git_commit>:scripts/
          continual_train.py` sha256'sı payload MANIFEST'teki continual_train.py ile eşleşir
          (dosya o commit'te yoksa FAIL; --allow-dryrun'da SKIP).
  select: valid_metrics.csv kolonları + beklenen satır sayısı (grid'den); train_log.csv
          kolonları; valid_metrics_seed.csv (satır = valid_metrics satırı x n_seeds, n_seed_diverged
          tutarlı); selected_config.json (mod, 7 kol x 3 adım, A_sel yeniden hesaplanıp eşleşir);
          n_seeds=10, rots=[0,1,2],
          tam epoch (aksi dry-run'dır: --allow-dryrun gerekir, çıktıda açıkça yazılır).
  final : predictions_final.csv kolonları, test point_id kümesi == continual_splits test
          kümesi, her (arm, step) tüm test noktalarını bir kez içerir, METRİK/etiket
          sütunu yok, NaN yok, seed_mean_pred > 0 (ana mod), seed_std >= 0;
          predictions_final_seed.csv (point_id, arm, step, seed, pred_um): satır = noktalar x
          22 (arm, step) x n_seeds, özet = seed tahminlerinin geometrik ortalaması / std;
          --selection ile env.json selection_sha256, inputs_sha256 ve A_sel eşleşmesi.

NOT: continual_train.py çıktıları git_commit KAYDETMEZ; iz, notebook'un çıktıya kopyaladığı
PAYLOAD_MANIFEST.sha256 üzerinden kurulur (inputs_sha256 == manifest sha'ları).
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
INPUT_MAP = {"continual_splits.csv": "points.csv", "continual_dev_labels.csv": "labels_dev.csv",
             "continual_replay_buffer.csv": "replay_buffer.csv"}
VALID_COLS = ["arm", "step", "config_id", "rot", "eval_material", "n", "r2", "rmse", "mae",
              "seed_std_mean", "diverged", "n_seed_diverged", "config"]
SEED_VALID_COLS = ["arm", "step", "config_id", "rot", "eval_material", "seed", "r2"]
LOG_COLS = ["arm", "step", "config_id", "rot", "epoch", "loss", "grad_norm", "lr", "epoch_grad_ratio"]
FINAL_COLS = ["point_id", "arm", "step", "seed_mean_pred", "seed_std"]
FINAL_SEED_COLS = ["point_id", "arm", "step", "seed", "pred_um"]
A_SEL_CANDIDATES = ["A1", "A2", "A3", "A4"]
A_SEL_TOL = 1e-12
DIVERGE_R2 = -1.0
EXTRA_OK = {"PAYLOAD_MANIFEST.sha256"}
SELECT_FILES = {"valid_metrics.csv", "valid_metrics_seed.csv", "train_log.csv", "selected_config.json", "env.json", "OUT_MANIFEST.sha256"}
FINAL_FILES = {"predictions_final.csv", "predictions_final_seed.csv", "env.json", "OUT_MANIFEST.sha256"}
METRIC_HINTS = ("r2", "rmse", "mae", "depth", "y_um", "tol", "true", "label")
N_SEEDS_FULL, ROTS_FULL = 10, [0, 1, 2]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Report:
    def __init__(self):
        self.fails, self.n = [], 0

    def check(self, ok, msg, detail=""):
        self.n += 1
        print(f"  [{'ok' if ok else 'FAIL'}] {msg}" + (f" — {detail}" if detail and not ok else ""))
        if not ok:
            self.fails.append(msg)
        return ok

    def info(self, msg):
        print(f"  [..] {msg}")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_manifest(path):
    meta, ent = {}, {}
    for line in open(path, encoding="utf-8").read().splitlines():
        if line.startswith("#"):
            k, _, v = line[1:].strip().partition("=")
            meta[k] = v
        elif line.strip():
            d, n = line.split("  ", 1)
            ent[n] = d
    return meta, ent


def check_out_manifest(rep, d, expected_files):
    mp = os.path.join(d, "OUT_MANIFEST.sha256")
    if not rep.check(os.path.isfile(mp), "OUT_MANIFEST.sha256 mevcut"):
        return
    ent = dict(reversed(l.split("  ", 1)) for l in open(mp, encoding="utf-8").read().splitlines() if l.strip())
    files = {n for n in os.listdir(d) if os.path.isfile(os.path.join(d, n))}
    rep.check(files - EXTRA_OK == expected_files, "dosya kümesi beklenenle aynı",
              f"fazla={sorted(files - EXTRA_OK - expected_files)} eksik={sorted(expected_files - files)}")
    rep.check(set(ent) == expected_files - {"OUT_MANIFEST.sha256"}, "OUT_MANIFEST girdileri tam")
    bad = [n for n, s in ent.items() if not os.path.isfile(os.path.join(d, n)) or sha256_file(os.path.join(d, n)) != s]
    rep.check(not bad, "OUT_MANIFEST sha256'ları eşleşiyor", f"bozuk: {bad}")


def check_script_in_commit(rep, meta, ent, commit, allow_dry):
    """git show <commit>:scripts/continual_train.py sha256 == payload MANIFEST continual_train.py."""
    want = ent.get("continual_train.py")
    r = subprocess.run(["git", "-C", ROOT, "show", f"{commit}:scripts/continual_train.py"], capture_output=True)
    if r.returncode != 0:
        msg = f"continual_train.py {commit[:10]} commit'inde yok (henüz commit'lenmemiş)"
        if allow_dry:
            rep.info(f"SKIP: {msg}")
        else:
            rep.check(False, "commit'teki continual_train.py == payload MANIFEST", msg)
        return
    got = hashlib.sha256(r.stdout).hexdigest()
    if got != want and allow_dry and meta.get("git_dirty") != "False":
        rep.info(f"SKIP: commit'teki continual_train.py payload'dakinden farklı (git_dirty=True, dry-run)")
        return
    rep.check(got == want, "commit'teki continual_train.py sha256 == payload MANIFEST continual_train.py",
              f"git={got[:16]} manifest={str(want)[:16]}")


def check_payload_link(rep, d, env, payload_manifest, require_clean, allow_dry=False):
    pm = payload_manifest or os.path.join(d, "PAYLOAD_MANIFEST.sha256")
    if not rep.check(os.path.isfile(pm), "payload MANIFEST bulundu", pm):
        return
    meta, ent = parse_manifest(pm)
    got = env.get("inputs_sha256", {})
    mism = [f for f, pn in INPUT_MAP.items() if got.get(f) != ent.get(pn)]
    rep.check(not mism, "env.json inputs_sha256 == payload MANIFEST sha'ları", f"uyuşmayan: {mism}")
    commit = meta.get("git_commit", "")
    rep.info(f"payload git_commit={commit} git_dirty={meta.get('git_dirty')} created_utc={meta.get('created_utc')} "
             f"torch(build)={meta.get('torch')}")
    r = subprocess.run(["git", "-C", ROOT, "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    if rep.check(bool(commit) and r.returncode == 0, "git_commit bu repoda mevcut", commit):
        check_script_in_commit(rep, meta, ent, commit, allow_dry)
    rep.check(env.get("script_sha256") == ent.get("continual_train.py"),
              "env.json script_sha256 == payload MANIFEST continual_train.py", str(env.get("script_sha256"))[:16])
    if require_clean:
        rep.check(meta.get("git_dirty") == "False", "payload git_dirty=False")
    elif meta.get("git_dirty") != "False":
        rep.info("UYARI: payload git_dirty=True (commit 3 için --require-clean kullan)")


def no_nan(rep, df, name, cols=None):
    cols = cols or list(df.columns)
    bad = [c for c in cols if df[c].isna().any()]
    rep.check(not bad, f"{name}: NaN yok", f"NaN'lı sütunlar: {bad}")


def arm_cfg_count(arm, grid):
    f, p = grid["finetune"], grid["pretrain"]
    if arm == "A5":
        return 1
    names = {"A4": ["lr", "epochs", "lam_rep", "alpha"], "A6": ["lr", "epochs", "ewc"]}.get(arm, ["lr", "epochs"])
    return int(np.prod([len(f[n]) for n in names]))


def recompute_a_sel(arms):
    """continual_train.select_a_sel ile AYNI kural (bağımsız yeniden yazım).
    Dönüş (arm|None, constraint_ok, cands); arm None = tüm adaylar ıraksadı."""
    def r2(x):
        return float(x) if x is not None and math.isfinite(x) else -1e18

    c = {}
    for a in A_SEL_CANDIDATES:
        r1, r2_ = arms[a]["1"], arms[a]["2"]
        c[a] = {"score": (r2(r1["valid_r2_mean"]) + r2(r2_["valid_r2_mean"])) / 2,
                "constraint_ok": bool(r1["constraint_ok"] and r2_["constraint_ok"]),
                "max_drop": max(r1["max_old_drop"], r2_["max_old_drop"]),
                "diverged": bool(r1["diverged"] or r2_["diverged"])}
    live = [a for a in A_SEL_CANDIDATES if not c[a]["diverged"]]
    if not live:
        return None, False, c
    ok = [a for a in live if c[a]["constraint_ok"]]
    pool, key, sign = (ok, "score", 1) if ok else (live, "max_drop", -1)
    best = pool[0]
    for a in pool[1:]:
        if sign * (c[a][key] - c[best][key]) > A_SEL_TOL:
            best = a
    return best, bool(ok), c


def check_a_sel(rep, a_sel, sel_arms, where):
    try:
        arm, ok, c = recompute_a_sel(sel_arms)
        good = (isinstance(a_sel, dict) and a_sel.get("arm") == arm and a_sel.get("constraint_ok") == ok
                and sorted(a_sel.get("candidates", {})) == A_SEL_CANDIDATES
                and all(abs(a_sel["candidates"][a]["score"] - c[a]["score"]) < 1e-9
                        and a_sel["candidates"][a]["constraint_ok"] == c[a]["constraint_ok"]
                        and a_sel["candidates"][a]["diverged"] == c[a]["diverged"]
                        and abs(a_sel["candidates"][a]["max_drop"] - c[a]["max_drop"]) < 1e-9 for a in c))
    except (KeyError, TypeError, ValueError) as e:
        rep.check(False, f"{where}: A_sel yeniden hesaplanamadı / karşılaştırılamadı", repr(e))
        return
    rep.check(good, f"{where}: A_sel kuralla yeniden hesaplananla aynı (A_sel={arm}, constraint_ok={ok})",
              str(a_sel)[:200])


def verify_select(rep, d, env, allow_dry):
    sel = read_json(os.path.join(d, "selected_config.json"))
    first_only = bool(env.get("first_cfg_only"))
    dry = first_only or env.get("epochs_override") is not None or sel["rots"] != ROTS_FULL or sel["n_seeds"] != N_SEEDS_FULL
    print(f"  [..] mod: {'DRY-RUN/SMOKE (kısaltılmış)' if dry else 'TAM'}  n_seeds={sel['n_seeds']} rots={sel['rots']} "
          f"epochs_override={sel['epochs_override']} first_cfg_only={first_only} ablasyon={sel['mode'] == 'ablation'}")
    if dry:
        rep.check(allow_dry, "dry-run çıktısı yalnız --allow-dryrun ile kabul edilir")
    rep.check(sel["mode"] == ("ablation" if env.get("ablation") else "main"),
              "selected_config modu env.json ablation ile uyumlu")
    rep.check(sel["inputs_sha256"] == env.get("inputs_sha256"), "selected_config inputs_sha256 == env.json")
    rep.check(sorted(sel["arms"]) == ARMS and all(sorted(sel["arms"][a]) == ["1", "2", "3"] for a in ARMS),
              "selected_config: 7 kol x 3 adım")
    check_a_sel(rep, sel.get("A_sel"), sel["arms"], "selected_config.json")
    vm = pd.read_csv(os.path.join(d, "valid_metrics.csv"))
    rep.check(list(vm.columns) == VALID_COLS, "valid_metrics.csv kolonları", str(list(vm.columns)))
    grid, n_rot = sel["grid"], len(sel["rots"])
    p = grid["pretrain"]
    n_pre = 1 if first_only else len(p["dropout"]) * len(p["wd"])
    exp = n_pre * n_rot                                   # pre: yalnız Si valid
    for a in ARMS:
        exp += (1 if first_only else arm_cfg_count(a, grid)) * n_rot * (2 + 3 + 4)
    rep.check(len(vm) == exp, f"valid_metrics.csv satır sayısı = {exp}", f"gerçek {len(vm)}")
    no_nan(rep, vm, "valid_metrics.csv", ["n", "r2", "rmse", "mae", "seed_std_mean", "diverged", "n_seed_diverged", "config"])
    vs = pd.read_csv(os.path.join(d, "valid_metrics_seed.csv"))
    rep.check(list(vs.columns) == SEED_VALID_COLS, "valid_metrics_seed.csv kolonları", str(list(vs.columns)))
    rep.check(len(vs) == len(vm) * sel["n_seeds"], f"valid_metrics_seed.csv satır sayısı = {len(vm)} x {sel['n_seeds']}",
              f"gerçek {len(vs)}")
    no_nan(rep, vs, "valid_metrics_seed.csv", ["arm", "step", "config_id", "rot", "eval_material", "seed"])
    gk = ["arm", "step", "config_id", "rot", "eval_material"]
    nd_seed = (~(vs["r2"] >= DIVERGE_R2)).groupby([vs[k] for k in gk]).sum()   # NaN da ıraksak sayılır
    nd_row = vm.set_index(gk)["n_seed_diverged"]
    rep.check(len(nd_seed) == len(nd_row) and (nd_seed.reindex(nd_row.index).values == nd_row.values).all(),
              "valid_metrics.n_seed_diverged == seed dosyasındaki (r2 < -1) sayısı")
    tl = pd.read_csv(os.path.join(d, "train_log.csv"))
    rep.check(list(tl.columns) == LOG_COLS and len(tl) > 0, "train_log.csv kolonları + boş değil")
    no_nan(rep, tl, "train_log.csv", [c for c in LOG_COLS if c != "epoch_grad_ratio"])
    # epoch_grad_ratio yalnız replay'li kolda (A4) tanımlıdır; diğerlerinde NaN tasarım gereği.
    a4 = tl["arm"] == "A4"
    rep.check(not tl.loc[a4 & (tl["step"] > 0), "epoch_grad_ratio"].isna().any()
              and tl.loc[~a4, "epoch_grad_ratio"].isna().all(), "train_log epoch_grad_ratio: yalnız A4'te dolu")
    rep.check(sorted(set(vm["arm"])) == sorted(["pre"] + ARMS), "valid_metrics tüm kolları içeriyor")
    nd = int(vm["diverged"].astype(str).str.lower().eq("true").sum())
    rep.info(f"ıraksayan satır sayısı: {nd}")


def verify_final(rep, d, env, splits_path, selection_path, allow_dry):
    pr = pd.read_csv(os.path.join(d, "predictions_final.csv"))
    rep.check(list(pr.columns) == FINAL_COLS, "predictions_final.csv kolonları", str(list(pr.columns)))
    rep.check(not [c for c in pr.columns if any(h in c.lower() for h in METRIC_HINTS)],
              "metrik/etiket sütunu yok")
    no_nan(rep, pr, "predictions_final.csv")
    sp = pd.read_csv(splits_path)
    test_ids = set(sp.loc[sp["split"] == "test", "point_id"])
    rep.check(set(pr["point_id"]) == test_ids, f"test point_id kümesi == continual_splits test kümesi ({len(test_ids)})",
              f"fazla={len(set(pr['point_id']) - test_ids)} eksik={len(test_ids - set(pr['point_id']))}")
    keys = [("pre", 0)] + [(a, s) for a in ARMS for s in (1, 2, 3)]
    g = pr.groupby(["arm", "step"])["point_id"]
    ok = (sorted(g.groups) == sorted(keys) and (g.count() == len(test_ids)).all() and (g.nunique() == len(test_ids)).all())
    rep.check(ok, f"{len(keys)} (arm, step) grubunun her biri tüm test noktalarını bir kez içerir")
    rep.check(len(pr) == len(keys) * len(test_ids), f"satır sayısı = {len(keys) * len(test_ids)}", f"gerçek {len(pr)}")
    if not env.get("ablation"):
        rep.check(bool((pr["seed_mean_pred"] > 0).all()), "seed_mean_pred > 0 (log hedef)")
    rep.check(bool((pr["seed_std"] >= 0).all()), "seed_std >= 0")
    ps = pd.read_csv(os.path.join(d, "predictions_final_seed.csv"))
    rep.check(list(ps.columns) == FINAL_SEED_COLS, "predictions_final_seed.csv kolonları", str(list(ps.columns)))
    k = env.get("n_seeds")
    rep.check(len(ps) == len(keys) * len(test_ids) * k, f"seed dosyası satır sayısı = {len(keys)} x {len(test_ids)} x {k}",
              f"gerçek {len(ps)}")
    no_nan(rep, ps, "predictions_final_seed.csv")
    rep.check(sorted(set(ps["seed"])) == list(range(k)), "seed dizinleri 0..n_seeds-1")
    if len(ps) == len(keys) * len(test_ids) * k and not ps.isna().any().any():
        gp = ps.groupby(["point_id", "arm", "step"])["pred_um"]
        agg = (np.exp(np.log(ps["pred_um"].clip(lower=1e-300)).groupby([ps[c] for c in ("point_id", "arm", "step")]).mean())
               if not env.get("ablation") else gp.mean())
        idx = pr.set_index(["point_id", "arm", "step"])
        sd = gp.std(ddof=0).reindex(idx.index)
        rep.check(np.allclose(agg.reindex(idx.index).values, idx["seed_mean_pred"].values, rtol=1e-6)
                  and np.allclose(sd.values, idx["seed_std"].values, rtol=1e-5, atol=1e-8),
                  "özet dosya == seed tahminlerinden (geometrik ortalama / std) yeniden hesaplanan")
    if not rep.check(selection_path is not None, "--selection (commit'li selected_config.json) verildi"):
        return
    sel = read_json(selection_path)
    rep.check(env.get("selection_sha256") == sha256_file(selection_path),
              "final env.json selection_sha256 == commit'li selected_config.json sha'sı")
    rep.check(env.get("inputs_sha256") == sel["inputs_sha256"], "final inputs_sha256 == seçim fazındaki")
    rep.check(env.get("n_seeds") == sel["n_seeds"], "n_seeds seçimle aynı")
    check_a_sel(rep, sel.get("A_sel"), sel["arms"], "commit'li selected_config.json")
    rep.check(env.get("A_sel") == json.loads(json.dumps(sel.get("A_sel"))), "final env.json A_sel == seçimdeki A_sel")
    dry = sel["epochs_override"] is not None or sel["n_seeds"] != N_SEEDS_FULL or sel["rots"] != ROTS_FULL
    print(f"  [..] mod: {'DRY-RUN (kısaltılmış seçimden)' if dry else 'TAM'}")
    if dry:
        rep.check(allow_dry, "dry-run çıktısı yalnız --allow-dryrun ile kabul edilir")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("out_dir", help="indirilen select/ veya final/ klasörü")
    ap.add_argument("--phase", choices=["select", "final"], help="verilmezse klasör adından/dosyalardan anlaşılır")
    ap.add_argument("--splits", default=os.path.join(ROOT, "results", "continual_splits.csv"))
    ap.add_argument("--selection", help="final: commit'li selected_config.json")
    ap.add_argument("--payload-manifest", help="varsayılan: <out_dir>/PAYLOAD_MANIFEST.sha256")
    ap.add_argument("--allow-dryrun", action="store_true", help="dry-run/kısaltılmış çıktıyı kabul et (satır sayısı grid+env'den uyarlanır)")
    ap.add_argument("--require-clean", action="store_true", help="payload git_dirty=False şart")
    args = ap.parse_args(argv)

    d = args.out_dir
    phase = args.phase or ("final" if os.path.isfile(os.path.join(d, "predictions_final.csv")) else "select")
    rep = Report()
    print(f"Doğrulama: {d} (faz={phase})")
    try:
        env_path = os.path.join(d, "env.json")
        if not rep.check(os.path.isfile(env_path), "env.json mevcut"):
            raise FileNotFoundError(env_path)
        env = read_json(env_path)
        check_out_manifest(rep, d, SELECT_FILES if phase == "select" else FINAL_FILES)
        rep.check(bool(env.get("torch")) and bool(env.get("device")), "env.json torch/cihaz kaydı",
                  f"torch={env.get('torch')} device={env.get('device')}")
        rep.info(f"torch={env.get('torch')} device={env.get('device')} cuda={env.get('cuda_device')} "
                 f"deterministic={env.get('deterministic_algorithms')} tf32={env.get('tf32_matmul')}")
        if env.get("g0_override"):
            rep.info("UYARI: G0 eşdeğerlik başarısızdı ve OVERRIDE ile devam edildi (env.json g0_override=true)")
        check_payload_link(rep, d, env, args.payload_manifest, args.require_clean, args.allow_dryrun)
        if phase == "select":
            verify_select(rep, d, env, args.allow_dryrun)
        else:
            verify_final(rep, d, env, args.splits, args.selection, args.allow_dryrun)
    except (FileNotFoundError, KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
        rep.check(False, f"doğrulama istisna ile kesildi: {type(e).__name__}: {e}")
    ok = not rep.fails
    print(f"\n{'PASS' if ok else 'FAIL'} ({rep.n - len(rep.fails)}/{rep.n} kontrol)")
    if not ok:
        print("Başarısız:", *rep.fails, sep="\n  - ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
