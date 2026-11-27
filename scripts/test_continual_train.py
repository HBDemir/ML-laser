#!/usr/bin/env python3
"""
continual_train.py birim testleri. pytest varsa `pytest scripts/test_continual_train.py`,
yoksa düz çalıştırma: `python scripts/test_continual_train.py` (test_* fonksiyonlarını
sırayla koşar, hepsini çalıştırıp başarısızları sonda sayar; herhangi biri
başarısızsa çıkış kodu 1). Repo kökünden çalıştırılmalıdır (results/ CSV'leri).
"""

import ast
import json
import os
import shutil
import sys
import tempfile
import traceback
import types
import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import continual_train as ct  # noqa: E402

DATA = os.path.join(ROOT, "results")
SCRIPT = os.path.join(HERE, "continual_train.py")
DEV = torch.device("cpu")
ct.setup_determinism(0)

_cache = {}


def data():
    if "d" not in _cache:
        _cache["d"] = ct.load_data(DATA)
    return _cache["d"]


def fold(rot=0, ablation=False):
    key = ("f", rot, ablation)
    if key not in _cache:
        df, rep = data()
        _cache[key] = ct.Fold(df, rep, rot, ablation, DEV)
    return _cache[key]


def pretrained(K=2, epochs=10):
    if "pre" not in _cache:
        f = fold(0)
        cfg = {"dropout": 0.1, "wd": 1e-2, "lr": 1e-3, "epochs": epochs}
        _cache["pre"] = ct.fit_pretrain(cfg, f, 1, DEV, K)
    return ct.clone_params(_cache["pre"])


BASE = {"dropout": 0.1, "wd": 1e-2}


def test_film_p0_equals_no_film():
    g = torch.Generator().manual_seed(0)
    params = ct.init_params(3, 4, g, DEV)
    params["Wg"] = torch.randn(3, 4, ct.HIDDEN, generator=g)       # W sıfır DEĞİL
    params["Wb"] = torch.randn(3, 4, ct.HIDDEN, generator=g)
    x = torch.randn(3, 17, 3, generator=g)
    p0 = torch.zeros(17, 4)
    a = ct.forward(params, x, p0, None, film=True)
    b = ct.forward(params, x, p0, None, film=False)
    assert (a - b).abs().max().item() == 0.0
    # sıfır-init FiLM (p != 0) da çıktıyı değiştirmez
    params0 = ct.init_params(3, 4, torch.Generator().manual_seed(1), DEV)
    pn = torch.randn(17, 4, generator=g)
    assert (ct.forward(params0, x, pn, None, film=True) - ct.forward(params0, x, pn, None, film=False)).abs().max().item() == 0.0
    # p != 0 ve W != 0 ise çıktı DEĞİŞİR (testin kendisi anlamlı)
    assert (ct.forward(params, x, pn, None, film=True) - ct.forward(params, x, pn, None, film=False)).abs().max().item() > 1e-3


def test_zero_init_adapter_is_identity():
    g = torch.Generator().manual_seed(0)
    params = ct.init_params(3, 4, g, DEV)
    assert params["Wd"].abs().max() > 0 and params["Wu"].abs().max() == 0 and params["bu"].abs().max() == 0
    x, p = torch.randn(3, 11, 3, generator=g), torch.randn(11, 4, generator=g)
    masks = ct.Rng(DEV, 5).masks(3, 11, 0.1)
    for m in (None, masks):
        d = ct.forward(params, x, p, m, adapter=True) - ct.forward(params, x, p, m, adapter=False)
        assert d.abs().max().item() == 0.0


def test_frozen_params_unchanged():
    f, init = fold(0), pretrained()
    for arm, frozen in (("A2", ct.BODY + ct.ADAPT), ("A3", ct.BODY)):
        out = ct.fit_arm(arm, {"lr": 1e-3, "epochs": 15}, BASE, f, 1, init, 3, DEV, 2)
        for n in frozen:
            assert torch.equal(out[n], init[n]), f"{arm}: donuk {n} değişti"
        moved = [n for n in ct.ARM_NAMES[arm] if not torch.equal(out[n], init[n])]
        assert "W3" in moved and "Wg" in moved, f"{arm}: eğitilenler değişmedi"
    out = ct.fit_arm("A3", {"lr": 1e-3, "epochs": 15}, BASE, f, 1, init, 3, DEV, 2)
    assert not torch.equal(out["Wu"], init["Wu"])


def test_a4_equals_a1_when_regularizers_off():
    f, init = fold(0), pretrained()
    for step in (1, 2):   # step=2'de replay'e Steel de girer
        a1 = ct.fit_arm("A1", {"lr": 1e-3, "epochs": 15}, BASE, f, step, init, 11, DEV, 2)
        a4 = ct.fit_arm("A4", {"lr": 1e-3, "epochs": 15, "lam_rep": 0.0, "alpha": 0.0},
                        BASE, f, step, init, 11, DEV, 2)
        diff = max((a1[n] - a4[n]).abs().max().item() for n in a1)
        assert diff == 0.0, f"A4 != A1 (adım {step}), maks fark {diff}"
    a4b = ct.fit_arm("A4", {"lr": 1e-3, "epochs": 15, "lam_rep": 2.0, "alpha": 1e-2}, BASE, f, 1, init, 11, DEV, 2)
    assert max((a1[n] - a4b[n]).abs().max().item() for n in a1) > 1e-6   # kontrol: ceza etkili


class RecRng(ct.Rng):
    """Üretilen perm/maske akışını kaydeder (sıralı referansa aktarmak için)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.perm_log, self.mask_log, self.aux_log = [], [], []

    def perms(self, K, L):
        p = super().perms(K, L)
        self.perm_log.append(p.clone())
        return p

    def masks(self, K, rows, p, aux=False):
        m = super().masks(K, rows, p, aux)
        (self.aux_log if aux else self.mask_log).append((m[0].clone(), m[1].clone()))
        return m


def _ref_forward(P, x, p, m1, m2, adapter):
    """Tek model, baddbmm'siz düz matmul referansı."""
    h = F.silu(x @ P["W1"] + P["b1"])
    h = (1 + p @ P["Wg"]) * h + p @ P["Wb"]
    h = F.silu((h * m1) @ P["W2"] + P["b2"])
    if adapter:
        h = h + F.silu(h @ P["Wd"] + P["bd"]) @ P["Wu"] + P["bu"]
    return (h * m2 @ P["W3"] + P["b3"]).squeeze(-1)


def _ref_train(P0, names, new, rec, K_idx, *, epochs, lr, wd, adapter, batch, replay, lam_rep, alpha):
    P = {n: v.clone().requires_grad_(n in names) for n, v in P0.items()}
    anchor = {n: P0[n].clone() for n in ct.BODY}
    tr = [P[n] for n in names]
    opt = torch.optim.AdamW(tr, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X, Pp, Y = new
    N = X.shape[0]
    mini = batch is not None and N > batch
    pi, mi, ai = 0, 0, 0
    for _ in range(epochs):
        perm = rec.perm_log[pi][K_idx] if mini else None
        pi += 1 if mini else 0
        for i in (range(0, N, batch) if mini else [0]):
            idx = perm[i:i + batch] if mini else slice(None)
            x, p, y = X[idx], Pp[idx], Y[idx]
            m1, m2 = rec.mask_log[mi]
            mi += 1
            opt.zero_grad()
            loss = F.huber_loss(_ref_forward(P, x, p, m1[K_idx], m2[K_idx], adapter), y, delta=1.0)
            loss = loss + ct.FILM_L2 * ((P["Wg"] ** 2).sum() + (P["Wb"] ** 2).sum())
            if replay is not None:
                a1, a2 = rec.aux_log[ai]
                ai += 1
                Xr, Pr, Yr = replay
                loss = loss + lam_rep * F.huber_loss(_ref_forward(P, Xr, Pr, a1[K_idx], a2[K_idx], adapter), Yr, delta=1.0)
            loss = loss + alpha * sum(((P[n] - anchor[n]) ** 2).sum() for n in ct.BODY)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tr, ct.CLIP_NORM)
            opt.step()
        sched.step()
    return {n: v.detach() for n, v in P.items()}


def test_vectorized_equals_sequential():
    f, K = fold(0), 3
    g = torch.Generator().manual_seed(4)
    params = ct.init_params(K, f.dp, g, DEV)
    for n in ("Wg", "Wb", "Wu"):                       # sıfır-init'leri bozup tüm yolları etkinleştir
        params[n] = torch.randn_like(params[n], generator=g) * 0.1
    P0 = ct.clone_params(params)
    st, si = f.train[1], f.train[0]
    keep = torch.tensor(si["in_replay"])
    replay = (si["X"][keep], si["P"][keep], si["Y"][keep])
    hp = dict(epochs=25, lr=1e-3, wd=1e-2, dropout=0.1)
    names = ct.ALL_TRAIN + ct.ADAPT
    rec = RecRng(DEV, 9)
    anchor = {n: params[n].detach().clone() for n in ct.BODY}
    ct.train_models(params, names, ct.triple(st), rec, adapter=True, batch=16, replay=replay,
                    lam_rep=0.7, anchor=anchor, alpha=1e-2, **hp)
    assert len(rec.perm_log) == 25 and st["n"] > 16
    Xv, Pv = f.valid[1]["X"], f.valid[1]["P"]
    vec = ct.to_um(ct.predict_std(params, Xv, Pv, True), f)
    worst = 0.0
    for k in range(K):
        Pk = {n: v[k] for n, v in P0.items()}
        out = _ref_train(Pk, names, ct.triple(st), rec, k, adapter=True, batch=16, replay=replay,
                         lam_rep=0.7, alpha=1e-2, epochs=25, lr=1e-3, wd=1e-2)
        with torch.no_grad():
            p_ref = _ref_forward(out, Xv, Pv, torch.ones(1, ct.HIDDEN), torch.ones(1, ct.HIDDEN), True)
        ref = ct.to_um(p_ref.numpy()[None], f)[0]
        worst = max(worst, float(np.abs(ref - vec[k]).max()))
    assert worst <= 1e-4, f"vektörize vs sıralı maks fark {worst} µm"
    print(f"    (vektörize vs sıralı maks fark = {worst:.2e} µm)")


def test_metrics_equal_transfer_common():
    sys.path.insert(0, HERE)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        import transfer_common as tc
    except ImportError:   # Colab payload'ında transfer_common yok
        raise unittest.SkipTest("transfer_common yok (payload ortamı)")
    finally:
        os.chdir(cwd)
    rs = np.random.RandomState(0)
    for _ in range(5):
        y = rs.uniform(1, 40, 50)
        yp = y + rs.randn(50) * 3
        a, b = ct.metrics(y, yp), tc.metrics(y, yp)
        for k in ("r2", "rmse", "mae"):
            assert a[k] == b[k], (k, a[k], b[k])


def test_no_test_label_path():
    src = open(SCRIPT, encoding="utf-8").read()
    for bad in ("test_labels", "continual_test"):
        assert bad not in src, f"script'te '{bad}' geçiyor"
    # yalnız izinli import'lar (xlsx / transfer_common / material_properties yok)
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module.split(".")[0])
    allowed = {"os", "argparse", "hashlib", "itertools", "json", "math", "platform", "random", "shutil",
               "sys", "time", "numpy", "pandas", "torch"}
    assert mods <= allowed, mods - allowed
    # okunan CSV adları yalnız 3 payload dosyası
    csvs = {n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant)
            and isinstance(n.value, str) and n.value.endswith(".csv")}
    assert csvs <= {ct.SPLITS_FILE, ct.DEV_LABELS_FILE, ct.REPLAY_FILE, "valid_metrics.csv", "train_log.csv",
                    "predictions_final.csv", "smoke_valid_metrics.csv", "valid_metrics_seed.csv",
                    "predictions_final_seed.csv"}, csvs
    df, rep = data()
    test = df[df["split"] == "test"]
    assert len(test) > 0 and test["depth_um"].isna().all()
    assert df.loc[df["split"] == "dev", "depth_um"].notna().all()
    f = fold(0)
    assert f.test is None                                  # select/rotasyon fold'unda test yok
    assert all("y_um" not in t for t in fold(-1).test)     # final fold'unda test etiketsiz
    # etiket dosyasına test noktası sızarsa load_data durur
    tmp = tempfile.mkdtemp()
    try:
        for n in (ct.SPLITS_FILE, ct.DEV_LABELS_FILE, ct.REPLAY_FILE):
            shutil.copy(os.path.join(DATA, n), tmp)
        with open(os.path.join(tmp, ct.DEV_LABELS_FILE), "a") as fh:
            fh.write(f"{test['point_id'].iloc[0]},9.9\n")
        try:
            ct.load_data(tmp)
        except ValueError:
            pass
        else:
            raise AssertionError("test point_id etiket dosyasında kabul edildi")
    finally:
        shutil.rmtree(tmp)


def test_scaler_is_si_train_only():
    f = fold(0)
    X = f.train[0]["X"].numpy()
    assert np.allclose(X.mean(0), 0, atol=1e-5) and np.allclose(X.std(0), 1, atol=1e-4)
    assert abs(float(f.train[0]["Y"].mean())) < 1e-5 and abs(float(f.train[0]["Y"].std(unbiased=False)) - 1) < 1e-4
    # rotasyonun valid noktaları train'de yok
    assert not set(f.train[1]["ids"]) & set(f.valid[1]["ids"])


def test_grid_file_matches_default():
    with open(os.path.join(HERE, "continual_grid.json")) as fh:
        assert json.load(fh) == ct.DEFAULT_GRID
    for arm in ct.ARMS:
        assert len(ct.arm_configs(arm, ct.DEFAULT_GRID)) <= 16
    assert len(ct.arm_configs("A4", ct.DEFAULT_GRID)) == 16 and len(ct.pretrain_configs(ct.DEFAULT_GRID)) == 4


def test_predictions_positive_log_target():
    f, init = fold(-1), pretrained()
    out = ct.fit_arm("A1", {"lr": 1e-3, "epochs": 10}, BASE, f, 1, init, 2, DEV, 2)
    rows = ct.predict_test_rows(out, f, "A1", 1, False)
    mean = np.array([r["seed_mean_pred"] for r in rows])
    assert all(len(r["seed_preds"]) == 2 for r in rows)
    assert len(rows) == sum(t["n"] for t in f.test) and np.isfinite(mean).all() and (mean > 0).all()
    assert all(r["seed_std"] >= 0 for r in rows)


def _rec(r2, ok=True, drop=0.0, div=False):
    return {"valid_r2_mean": r2, "constraint_ok": ok, "max_old_drop": drop, "diverged": div}


def _arms(spec):
    """spec: {arm: ((r2_1, ok_1, drop_1), (r2_2, ok_2, drop_2))} -> select_a_sel girdisi."""
    return {a: {1: _rec(*v[0]), 2: _rec(*v[1]), 3: _rec(0.0)} for a, v in spec.items()}


def _cand(cid, new, old, rots=(0,)):
    """Adım 1 adayı: yeni malzeme (m=1) R2 = new (sayı ya da rot listesi), eski (Si) = old."""
    news = new if isinstance(new, list) else [new] * len(rots)
    return {"cid": cid, "cfg": {}, "r2": {r: {0: old, 1: n} for r, n in zip(rots, news)}}


def test_choose_constraint_and_fallbacks():
    rots, own = [0], {0: {0: 0.90}}
    # kısıt: yüksek new R2'li ama Si'yi 0.4 düşüren aday elenir (kısıtlı kol); kısıtsız kolda kazanır
    a, b = _cand("a", 0.80, 0.88), _cand("b", 0.95, 0.50)
    assert ct.choose([a, b], own, "A1", 1, rots)["cid"] == "a" and b["constraint_ok"] is False
    a, b = _cand("a", 0.80, 0.88), _cand("b", 0.95, 0.50)
    assert ct.choose([a, b], own, "A0", 1, rots)["cid"] == "b"
    # düşüş sınırın içinde (0.04 <= 0.05) kabul edilir
    c = _cand("c", 0.7, 0.86)
    assert ct.choose([c], own, "A1", 1, rots)["constraint_ok"] is True
    # kısıt sağlanamadı: en küçük max_drop (new R2 değil), constraint_ok False
    x, y = _cand("x", 0.99, 0.30), _cand("y", 0.60, 0.70)
    best = ct.choose([x, y], own, "A4", 1, rots)
    assert best["cid"] == "y" and best["constraint_ok"] is False


def test_choose_excludes_diverged():
    rots, own = [0, 1, 2], {0: {r: 0.9 for r in range(3)}}
    # d: bir rotasyonda ensemble R2 < -1; ortalaması (0.16) ok'tan (0.10) yüksek olsa da dışlanır
    d = _cand("d", [0.99, 0.99, -1.5], 0.9, rots)
    ok = _cand("ok", 0.10, 0.9, rots)
    best = ct.choose([d, ok], own, "A0", 1, rots)
    assert d["new_r2"] > ok["new_r2"] and best["cid"] == "ok" and d["diverged"] and not ok["diverged"]
    # hepsi ıraksak: en yüksek sonlu new R2
    d2 = _cand("d2", [-2.0, -2.0, -2.0], 0.9, rots)
    d3 = _cand("d3", [-1.5, -1.5, -1.5], 0.9, rots)
    assert ct.choose([d2, d3], own, "A0", 1, rots)["cid"] == "d3"


def test_a_sel_rule():
    good = lambda r1, r2: ((r1, True, 0.01), (r2, True, 0.02))
    # kısıt filtresi: A1 en yüksek skorlu ama Al adımında kısıtı bozmuş -> elenir
    arms = _arms({"A1": ((0.9, True, 0.0), (0.9, False, 0.20)), "A2": good(0.5, 0.6),
                  "A3": good(0.4, 0.5), "A4": good(0.55, 0.45)})
    r = ct.select_a_sel(arms)
    assert r["arm"] == "A2" and r["constraint_ok"] is True and abs(r["score"] - 0.55) < 1e-12
    assert r["candidates"]["A1"]["constraint_ok"] is False and abs(r["candidates"]["A1"]["max_drop"] - 0.20) < 1e-12
    # Ti adımı (3) katılmaz
    arms["A3"][3] = _rec(99.0)
    assert ct.select_a_sel(arms)["arm"] == "A2"
    # eşitlik (|fark| < 1e-12): A1 < A2 < A3 < A4 sırası
    tie = _arms({a: good(0.5, 0.5 + d) for a, d in (("A1", 0.0), ("A2", 5e-13), ("A3", 0.0), ("A4", 0.0))})
    assert ct.select_a_sel(tie)["arm"] == "A1"
    tie = _arms({"A1": good(0.1, 0.1), "A2": good(0.5, 0.5), "A3": good(0.5, 0.5 + 1e-13), "A4": good(0.5, 0.5)})
    assert ct.select_a_sel(tie)["arm"] == "A2"
    # eşik üstü fark eşitliği bozar
    tie["A4"] = {1: _rec(0.5, True), 2: _rec(0.5 + 1e-6, True), 3: _rec(0.0)}
    assert ct.select_a_sel(tie)["arm"] == "A4"
    # geri düşme: hiçbiri iki adımda kısıtı sağlamıyor -> en küçük max(drop), constraint_ok False
    bad = _arms({"A1": ((0.9, False, 0.30), (0.9, False, 0.10)), "A2": ((0.1, False, 0.08), (0.1, True, 0.02)),
                 "A3": ((0.5, False, 0.20), (0.5, False, 0.50)), "A4": ((0.5, True, 0.0), (0.5, False, 0.09))})
    r = ct.select_a_sel(bad)
    assert r["arm"] == "A2" and r["constraint_ok"] is False and abs(r["score"] - 0.1) < 1e-12
    # geri düşmede eşitlik de A1 < ... sırasına uyar
    eq = _arms({a: ((0.1, False, 0.2), (0.1, False, 0.1)) for a in ct.A_SEL_CANDIDATES})
    assert ct.select_a_sel(eq)["arm"] == "A1"
    # JSON'dan dönen (str anahtarlı) kayıtlar aynı sonucu verir
    j = json.loads(json.dumps({a: {str(s): v for s, v in d.items()} for a, d in bad.items()}))
    assert ct.select_a_sel(j)["arm"] == "A2"
    # ıraksama dışlama: A1 en yüksek skor + kısıt ok ama Al adımında ıraksamış -> aday olamaz
    div = _arms({"A1": good(0.9, 0.9), "A2": good(0.5, 0.6), "A3": good(0.4, 0.5), "A4": good(0.3, 0.3)})
    div["A1"][2] = _rec(0.9, True, 0.0, True)
    r = ct.select_a_sel(div)
    assert r["arm"] == "A2" and r["candidates"]["A1"]["diverged"] is True and r["candidates"]["A2"]["diverged"] is False
    # ıraksamış aday geri düşmede de seçilmez (A1 en küçük max_drop'a sahip olsa bile)
    fb = _arms({a: ((0.1, False, 0.3), (0.1, False, 0.3)) for a in ct.A_SEL_CANDIDATES})
    fb["A1"] = {1: _rec(0.1, False, 0.0, True), 2: _rec(0.1, False, 0.0), 3: _rec(0.0)}
    r = ct.select_a_sel(fb)
    assert r["arm"] == "A2" and r["constraint_ok"] is False
    # None skor -1e18'e eşlenir (çökmez, kaybeder)
    nn = _arms({"A1": good(0.5, 0.5), "A2": good(0.1, 0.1), "A3": good(0.1, 0.1), "A4": good(0.1, 0.1)})
    nn["A1"][1] = _rec(None, True)
    assert ct.select_a_sel(nn)["arm"] == "A2"
    # tüm adaylar ıraksadı: arm None + gerekçe (SystemExit değil)
    alld = _arms({a: good(0.5, 0.5) for a in ct.A_SEL_CANDIDATES})
    for a in alld:
        alld[a][1] = _rec(-3.0, True, 0.0, True)
    r = ct.select_a_sel(alld)
    assert r["arm"] is None and r["reason"] == "tüm adaylar ıraksadı" and r["constraint_ok"] is False
    assert all(c["diverged"] for c in r["candidates"].values())


def test_fisher_normalization_and_ensemble_geometric():
    f = fold(0)
    K = 3
    g = torch.Generator().manual_seed(7)
    params = ct.init_params(K, f.dp, g, DEV)
    for n in ("Wg", "Wb"):
        params[n] = torch.randn_like(params[n], generator=g) * 0.1
    small = tuple(t[:12] for t in ct.triple(f.train[0]))
    fi = ct.compute_fisher(params, ct.ALL_TRAIN, small)
    n_el = sum(fi[n][0].numel() for n in fi)
    for k in range(K):
        mean_k = sum(float(fi[n][k].sum()) for n in fi) / n_el
        assert abs(mean_k - 1.0) < 1e-4, (k, mean_k)
    assert all((v >= 0).all() for v in fi.values())
    # ensemble = exp(ortalama log) ve aritmetik ortalamadan farklı
    stub = types.SimpleNamespace(y_mean=1.0, y_std=0.5, log_target=True)
    z = np.array([[0.0, 1.0], [2.0, 3.0], [-1.0, 4.0]])
    mean, sd = ct.ensemble(z, stub)
    logs = z * 0.5 + 1.0
    assert np.allclose(mean, np.exp(logs.mean(0)), rtol=1e-12)
    assert not np.allclose(mean, np.exp(logs).mean(0), rtol=1e-3)
    assert np.allclose(sd, np.exp(logs).std(0), rtol=1e-12)


def _tiny_ctx(out, **kw):
    df, rep = data()
    base = dict(ablation=False, K=2, rots=[0], epochs_override=3, first_cfg_only=True, resume=False, verbose=False)
    base.update(kw)
    return ct.Ctx(df, rep, json.loads(json.dumps(ct.DEFAULT_GRID)), DEV, out, **base)


def test_fingerprint_depends_on_selection():
    tmp = tempfile.mkdtemp()
    try:
        a = _tiny_ctx(tmp, selection_sha="aaa", resume=True)
        b = _tiny_ctx(tmp, selection_sha="bbb", resume=True)
        assert a.fp != b.fp and a.fp == _tiny_ctx(tmp, selection_sha="aaa").fp
        assert a.script_sha == ct.sha256_file(SCRIPT)
        a.save_ck("x", {"v": 1})
        assert a.load_ck("x")["v"] == 1
        try:
            b.load_ck("x")
        except SystemExit:
            pass   # farklı seçim: eski ckpt yüklenmedi
        else:
            raise AssertionError("seçim değişti ama eski ckpt yüklendi")
    finally:
        shutil.rmtree(tmp)


def test_final_seed_rows_and_a_sel_end_to_end():
    ctx = _tiny_ctx("unused")
    rows, logs, sel = ct.run_select(ctx)
    assert sel["A_sel"]["arm"] in ct.A_SEL_CANDIDATES + [None] and set(sel["A_sel"]["candidates"]) == set(ct.A_SEL_CANDIDATES)
    assert all("n_seed_diverged" in r and len(r["seed_r2"]) == 2 for r in rows)
    assert len(ct.valid_seed_long(rows)) == 2 * len(rows)
    sel = json.loads(json.dumps(ct._jsonable(sel)))
    assert ct.select_a_sel(sel["arms"]) == sel["A_sel"]
    fctx = _tiny_ctx("unused", selection_sha="s")
    preds = ct.run_final(fctx, sel)
    n_test = int((data()[0]["split"] == "test").sum())
    n_groups = 1 + len(ct.ARMS) * 3          # pre + kol x adım
    assert len(preds) == n_test * n_groups
    seed_df = ct.seed_long(preds)
    assert list(seed_df.columns) == ct.FINAL_SEED_COLS
    assert len(seed_df) == n_test * n_groups * fctx.K and set(seed_df["seed"]) == {0, 1}
    # özet, seed tahminlerinin geometrik ortalamasıdır
    key = ["point_id", "arm", "step"]
    geo = np.exp(np.log(seed_df["pred_um"]).groupby([seed_df[k] for k in key]).mean())
    summ = pd.DataFrame(preds).set_index(key)["seed_mean_pred"]
    assert np.allclose(geo.reindex(summ.index).values, summ.values, rtol=1e-9)


def test_load_grid_missing_path():
    assert ct.load_grid(None) == ct.DEFAULT_GRID
    try:
        ct.load_grid(os.path.join(tempfile.gettempdir(), "yok_grid_dosyasi.json"))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("olmayan ızgara yolu sessizce kabul edildi")


def test_smoke_twice_byte_identical():
    outs = []
    for i in range(2):
        d = tempfile.mkdtemp()
        outs.append(d)
        ct.main(["--phase", "smoke", "--data-dir", DATA, "--out-dir", d])
    try:
        paths = [os.path.join(d, "smoke", "smoke_valid_metrics.csv") for d in outs]
        a, b = (open(p, "rb").read() for p in paths)
        assert len(a) > 1000 and a == b, "smoke çıktıları bayt-aynı değil"
    finally:
        for d in outs:
            shutil.rmtree(d)


def _run_all():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, fn in tests:
        try:
            fn()
            print(f"PASS {n}")
        except unittest.SkipTest as e:
            print(f"SKIP {n}: {e}")
        except Exception:
            failed += 1
            print(f"FAIL {n}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} test geçti (SKIP geçmiş sayılır)")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
