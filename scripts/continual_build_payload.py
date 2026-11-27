#!/usr/bin/env python3
"""
Plan adım 6 — Colab payload paketi (Si -> Steel -> Al -> Ti continual learning)
================================================================================
    .venv-tabpfn/bin/python scripts/continual_build_payload.py

Üretir (repo kökünde): colab_payload_continual/  ve  colab_payload_continual.zip
İçerik (düz klasör):
  points.csv            results/continual_splits.csv kopyası (etiketsiz)
  labels_dev.csv        results/continual_dev_labels.csv kopyası (YALNIZ dev)
  replay_buffer.csv     results/continual_replay_buffer.csv kopyası
  continual_train.py, continual_grid.json, test_continual_train.py
  smoke_reference.csv   yerelde `--phase smoke` (CPU) ile üretilen referans
  README.md             Colab adımları
  MANIFEST.sha256       dosya sha256'ları + git_commit/git_dirty/zaman/sürümler

TEST ETİKETİ payload'a GİRMEZ. Paket yazılmadan önce doğrulanır (ihlalde DUR):
  - dosya adı kümesi tam olarak yukarıdakidir (test etiket dosyası yok);
  - points.csv'de etiket/derinlik sütunu yok;
  - labels_dev ve replay point_id'leri test point_id'leriyle kesişmez;
  - test point_id'leri yalnız points.csv'de geçer (diğer dosyalarda hiç yok).

Determinizm: zip girdileri sıralı, sabit tarih (1980-01-01), sabit izinler. MANIFEST
yalnız oluşturma zamanı satırında (# created_utc) koşular arasında farklanır;
`--created-utc` ile sabitlenirse zip de bayt-aynıdır. Dosya sha'ları içerikten gelir.
"""

import argparse
import datetime
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SCR = os.path.join(ROOT, "scripts")
PAYLOAD_DIR = "colab_payload_continual"

# payload adı -> kaynak (repo köküne göre)
SOURCES = {
    "points.csv": "results/continual_splits.csv",
    "labels_dev.csv": "results/continual_dev_labels.csv",
    "replay_buffer.csv": "results/continual_replay_buffer.csv",
    "continual_train.py": "scripts/continual_train.py",
    "continual_grid.json": "scripts/continual_grid.json",
    "test_continual_train.py": "scripts/test_continual_train.py",
}
DIRTY_EXTRA = ["scripts/continual_build_payload.py", "notebooks/continual_colab.ipynb"]   # payload'a girmez, git_dirty'ye girer
GENERATED = ["smoke_reference.csv", "README.md"]
ALL_FILES = sorted(list(SOURCES) + GENERATED)          # MANIFEST hariç
TEST_LABELS = "results/continual_test_labels.csv"
LABEL_COL_HINTS = ("depth", "label", "y_um")
ZIP_DATE = (1980, 1, 1, 0, 0, 0)

README = """# Colab payload — Si -> Steel -> Al -> Ti continual learning

Test etiketi bu pakette YOK. Çalıştırma `notebooks/continual_colab.ipynb` ile yapılır.

## Adımlar (Colab)
1. Runtime > Change runtime type > GPU (T4 yeterli).
2. `colab_payload_continual.zip` dosyasını Google Drive'a yükle (örn. `MyDrive/continual/`).
3. Notebook'u aç; 3. hücrenin üstündeki `DRIVE_DIR` / `ZIP_NAME` değişkenlerini ayarla.
4. Hücreleri sırayla çalıştır: ortam -> torch pin -> Drive+zip -> MANIFEST doğrulama
   (uyuşmazlıkta durur) -> payload testleri -> smoke (CPU, ve GPU varsa CUDA)
   `smoke_reference.csv` ile karşılaştırma -> `--phase select`.
5. `--phase select` kesilirse aynı hücreyi tekrar çalıştır: ckpt (Drive) ile kaldığı
   yerden sürer. Çıktılar `DRIVE_DIR/continual_out/select/`; zip'lenip indirilir.
6. Yerelde: `python scripts/continual_verify_outputs.py <indirilen select klasörü>`.
7. SEÇİM commit'lendikten SONRA (commit 2) son hücreyi çalıştır: `--phase final
   --selection <commit'li selected_config.json>`; çıktı zip'i indirilir ve yerelde
   `continual_verify_outputs.py --selection <commit'li dosya>` ile doğrulanır.

## Dosyalar
points.csv (etiketsiz öznitelikler + bölme), labels_dev.csv (yalnız dev etiketleri),
replay_buffer.csv, continual_train.py (tek kaynak), continual_grid.json,
test_continual_train.py (transfer_common'a bağlı test payload'da atlanır),
smoke_reference.csv (yerel CPU referansı), MANIFEST.sha256.

Not: continual_train.py CSV'leri `continual_splits.csv`, `continual_dev_labels.csv`,
`continual_replay_buffer.csv` adlarıyla bekler; notebook bu adlarla bir çalışma
dizini (`work/results`) hazırlar (içerik/sha aynı).
"""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True, check=True).stdout


def git_info():
    commit = git("rev-parse", "HEAD").strip()
    # git_dirty: payload kaynak dosyaları + bu build script'i + notebook HEAD'den farklı/izlenmiyor mu.
    out = git("status", "--porcelain", "--", *SOURCES.values(), *DIRTY_EXTRA)
    return commit, bool(out.strip()), [l[3:] for l in out.splitlines()]


def check_no_test_labels(stage):
    """Payload klasörünü (stage) test etiketi açısından doğrula; ihlalde SystemExit."""
    errs = []
    names = sorted(os.listdir(stage))
    if names != sorted(ALL_FILES):
        errs.append(f"beklenmeyen dosya kümesi: {names}")
    if any("test_labels" in n or "continual_test" in n for n in names):
        errs.append("test etiket dosyası adı payload'da")
    pts = pd.read_csv(os.path.join(stage, "points.csv"))
    test_ids = set(pd.read_csv(os.path.join(ROOT, TEST_LABELS))["point_id"])
    split_test = set(pts.loc[pts["split"] == "test", "point_id"])
    if test_ids != split_test:
        errs.append("test etiket dosyasındaki point_id kümesi points.csv test kümesiyle farklı")
    bad = [c for c in pts.columns if any(h in c.lower() for h in LABEL_COL_HINTS)]
    if bad:
        errs.append(f"points.csv'de etiket benzeri sütun: {bad}")
    lab = pd.read_csv(os.path.join(stage, "labels_dev.csv"))
    rep = pd.read_csv(os.path.join(stage, "replay_buffer.csv"))
    for n, d in (("labels_dev", lab), ("replay_buffer", rep)):
        if set(d["point_id"]) & test_ids:
            errs.append(f"{n} test point_id içeriyor")
    if set(lab["point_id"]) != set(pts.loc[pts["split"] == "dev", "point_id"]):
        errs.append("labels_dev point_id kümesi points.csv dev kümesiyle aynı değil")
    for n in names:
        if n == "points.csv":
            continue
        txt = open(os.path.join(stage, n), encoding="utf-8").read()
        hit = [i for i in test_ids if i in txt]
        if hit:
            errs.append(f"{n} test point_id içeriyor (örn. {hit[:2]})")
    if errs:
        raise SystemExit("DUR — test etiketi/sızıntı denetimi başarısız:\n  " + "\n  ".join(errs))
    return len(test_ids)


def make_smoke_reference(dst):
    """Yerel CPU smoke -> dst. continual_train.py repodaki sürümden, results/ CSV'leriyle."""
    tmp = tempfile.mkdtemp()
    try:
        cmd = [sys.executable, os.path.join(SCR, "continual_train.py"), "--phase", "smoke",
               "--device", "cpu", "--data-dir", RES, "--out-dir", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            raise SystemExit(f"smoke referansı üretilemedi:\n{r.stdout}\n{r.stderr}")
        shutil.copyfile(os.path.join(tmp, "smoke", "smoke_valid_metrics.csv"), dst)
    finally:
        shutil.rmtree(tmp)


def write_manifest(stage, commit, dirty, dirty_files, created):
    lines = [f"# git_commit={commit}", f"# git_dirty={dirty}",
             f"# git_dirty_files={','.join(dirty_files)}", f"# created_utc={created}",
             f"# python={platform.python_version()}", f"# numpy={np.__version__}",
             f"# pandas={pd.__version__}", f"# torch={torch.__version__}"]
    lines += [f"{sha256_file(os.path.join(stage, n))}  {n}" for n in ALL_FILES]
    with open(os.path.join(stage, "MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def write_zip(stage, zip_path):
    names = sorted(os.listdir(stage))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n in names:
            zi = zipfile.ZipInfo(f"{PAYLOAD_DIR}/{n}", date_time=ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zi.create_system = 3
            with open(os.path.join(stage, n), "rb") as f:
                z.writestr(zi, f.read(), compresslevel=9)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out-dir", default=ROOT, help="colab_payload_continual/ ve .zip'in yazılacağı dizin")
    ap.add_argument("--created-utc", help="MANIFEST zaman damgası (test için sabitleme)")
    args = ap.parse_args(argv)

    for src in list(SOURCES.values()) + [TEST_LABELS]:
        if not os.path.isfile(os.path.join(ROOT, src)):
            raise SystemExit(f"kaynak yok: {src}")
    commit, dirty, dirty_files = git_info()
    created = args.created_utc or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out = os.path.abspath(args.out_dir)
    final_dir, zip_path = os.path.join(out, PAYLOAD_DIR), os.path.join(out, PAYLOAD_DIR + ".zip")
    stage = tempfile.mkdtemp(prefix="payload_stage_")
    try:
        for name, src in SOURCES.items():
            shutil.copyfile(os.path.join(ROOT, src), os.path.join(stage, name))
        make_smoke_reference(os.path.join(stage, "smoke_reference.csv"))
        with open(os.path.join(stage, "README.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(README)
        n_test = check_no_test_labels(stage)
        write_manifest(stage, commit, dirty, dirty_files, created)
        if os.path.isdir(final_dir):
            shutil.rmtree(final_dir)
        shutil.copytree(stage, final_dir)
        write_zip(final_dir, zip_path)
    finally:
        shutil.rmtree(stage)

    print(f"test-etiket denetimi: GEÇTİ ({n_test} test point_id yalnız points.csv'de)")
    print(f"git_commit={commit} git_dirty={dirty} {dirty_files}")
    tot = 0
    for n in sorted(os.listdir(final_dir)):
        sz = os.path.getsize(os.path.join(final_dir, n))
        tot += sz
        print(f"  {n:28s} {sz:>9d} B")
    print(f"klasör: {final_dir} ({tot} B)  zip: {zip_path} ({os.path.getsize(zip_path)} B, "
          f"sha256 {sha256_file(zip_path)[:16]})")


if __name__ == "__main__":
    main()
