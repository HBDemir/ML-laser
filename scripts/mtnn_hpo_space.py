#!/usr/bin/env python3
"""
process_5 Aşama 2 — MTNN HPO config listesini DONDUR (ön-kayıt: process_5/processdiary_5.md).

Arama uzayı + sabit tohumlu random search ile N=64 config üretir ve
`results/mtnn_hpo_configs.csv` yazar. Veri okumaz, model eğitmez. Çıktı
deterministiktir (SEED sabit); iki koşu birebir aynı CSV üretmelidir.

  python3 scripts/mtnn_hpo_space.py
"""
import numpy as np
import pandas as pd

SEED = 20261113
N_CONFIGS = 64
OUT_PATH = "results/mtnn_hpo_configs.csv"

SPACE = {
    "hidden": [32, 64, 128, 256],
    "depth": [2, 3],
    "dropout": [0.0, 0.05, 0.1, 0.2, 0.3],
    "weight_decay": [1e-4, 1e-3, 1e-2, 0.05, 0.1],
    "lr": [3e-4, 1e-3, 3e-3],
    "epochs": [500, 1000, 1500, 3000],
    "batch_size": [32, 64, 128],
    "activation": ["silu", "tanh"],
}

# config_id=0: ön-kayıtlı taban config (elle eklenir, rastgele değil).
BASELINE = dict(hidden=64, depth=2, dropout=0.3, weight_decay=0.05, lr=1e-3,
                epochs=1500, batch_size=64, activation="silu")

COLUMNS = ["config_id", *SPACE]


def generate(seed=SEED, n=N_CONFIGS):
    """config #0 (taban) + n-1 benzersiz rastgele config. Taban ile aynı gelen
    çekim de tekrar sayılır ve elenir."""
    rng = np.random.default_rng(seed)
    key = lambda c: tuple(c[k] for k in SPACE)  # noqa: E731
    configs, seen = [dict(BASELINE)], {key(BASELINE)}
    while len(configs) < n:
        # Her çekimde parametreler SPACE sırasıyla çekilir (sıra sabit -> determinizm).
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
        if key(cfg) in seen:
            continue
        seen.add(key(cfg))
        configs.append(cfg)
    df = pd.DataFrame(configs)
    df.insert(0, "config_id", range(len(df)))
    return df[COLUMNS]


def main():
    df = generate()
    assert len(df) == N_CONFIGS and not df.duplicated(subset=list(SPACE)).any()
    df.to_csv(OUT_PATH, index=False)
    print(f"{len(df)} config yazıldı: {OUT_PATH} (SEED={SEED})")


if __name__ == "__main__":
    main()
