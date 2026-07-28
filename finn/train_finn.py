#!/usr/bin/env python3
"""
FINN Eğitimi — Silicon Wafer, 1D Isı İletimi (ilk prototip)
================================================================
    python finn/train_finn.py [--subset N] [--epochs N]

finn_model.py'deki fiziksel iskeleti (sabit) kullanarak, ölçülen ablasyon
derinliğine (data/metadata) karşı k(T), c_p(T), A, μ_a öğreniliyor.

Veri: process_3 ile aynı yükleme + "eski veri kazanır" dedup, Silicon Wafer.
Hedef: simüle edilen (yumuşak eşik) derinlik ile ölçülen derinlik arasındaki
MSE — yani bir PDE-kısıtlı ters problem (PDE-constrained inverse problem).

Bu İLK SÜRÜM — kasıtlı olarak küçük bir alt kümede ve az epoch'ta çalıştırılıyor
(hesaplama maliyeti yüzünden, bkz. rapor). Amaç: pipeline'ın uçtan uca çalıştığını
ve kayıp fonksiyonunun azaldığını doğrulamak, tam kalibrasyon değil.
"""

import argparse
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from finn_model import MaterialCoeffs, FVGrid, simulate_batch, soft_ablation_depth_um, hard_ablation_depth_um, T_VAP

METADATA_DIR = "../data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
]


def load_data():
    frames = []
    for f in METADATA_FILES:
        d = pd.read_excel(f"{METADATA_DIR}/{f}")
        d = d[["Material", "Power(W)", "Scanning speed(mm/s)", "Pass", "Range(micron)",
               "Sample date", "Sample no"]].copy()
        d.columns = ["material", "power", "scan_speed", "pass_count", "depth_um", "sample_date", "sample_no"]
        frames.append(d)
    raw_all = pd.concat(frames, ignore_index=True)
    raw_all = raw_all.drop_duplicates(
        subset=["material", "power", "scan_speed", "pass_count", "sample_date", "sample_no"], keep="first")
    raw = raw_all[raw_all["material"] == "Silicon Wafer"].drop(columns="material")
    df = (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
             .agg(depth_um=("depth_um", "mean")))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=120,
                     help="Hızlı prototip için kullanılacak rastgele örnek sayısı (0 = tümü)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--steps-per-pass", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = load_data()
    print(f"Tekil (power, hız, pass) kombinasyonu (tam veri): {len(df)}")

    if args.subset and args.subset < len(df):
        df = df.sample(n=args.subset, random_state=args.seed).reset_index(drop=True)
        print(f"HIZLI PROTOTİP: rastgele {len(df)} örnekle eğitiliyor "
              f"(tam veri için --subset 0 kullanın — çok daha yavaş olur).")

    power_t = torch.tensor(df["power"].values, dtype=torch.float32)
    speed_t = torch.tensor(df["scan_speed"].values / 1000.0, dtype=torch.float32)  # mm/s -> m/s
    pass_t = df["pass_count"].values.astype(int)
    depth_measured = torch.tensor(df["depth_um"].values, dtype=torch.float32)

    # aynı pass_count'a sahip örnekleri grupla (aynı döngü uzunluğu -> vektörize simülasyon)
    groups = {}
    for i, pc in enumerate(pass_t):
        groups.setdefault(int(pc), []).append(i)
    print(f"Pass grupları: { {k: len(v) for k, v in sorted(groups.items())} }")

    coeffs = MaterialCoeffs()
    grid = FVGrid(z_max=300e-6, n_cells=60)
    optimizer = torch.optim.Adam(coeffs.parameters(), lr=args.lr)

    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        total_loss = 0.0
        n_total = 0
        for pc, idx in groups.items():
            idx_t = torch.tensor(idx, dtype=torch.long)
            p_batch = power_t[idx_t]
            v_batch = speed_t[idx_t]
            y_batch = depth_measured[idx_t]

            T_max = simulate_batch(p_batch, v_batch, pc, coeffs, grid,
                                    steps_per_pass=args.steps_per_pass)
            pred = soft_ablation_depth_um(T_max, grid.dz)
            loss_group = ((pred - y_batch) ** 2).sum()
            total_loss = total_loss + loss_group
            n_total += len(idx)

        mse = total_loss / n_total
        mse.backward()
        torch.nn.utils.clip_grad_norm_(coeffs.parameters(), max_norm=5.0)
        optimizer.step()

        rmse = mse.item() ** 0.5
        history.append({"epoch": epoch, "mse": mse.item(), "rmse_um": rmse})
        elapsed = time.time() - t0
        print(f"epoch {epoch:3d}/{args.epochs}  RMSE={rmse:7.3f} µm  "
              f"[{elapsed:6.1f}s]  {coeffs.summary()}")

    # ──────────────────────────────────────────────────────────────────────
    # DEĞERLENDİRME — eğitim sonu, hard-threshold tahminlerle
    # ──────────────────────────────────────────────────────────────────────
    all_pred_soft, all_pred_hard = [], []
    with torch.no_grad():
        for pc, idx in groups.items():
            idx_t = torch.tensor(idx, dtype=torch.long)
            T_max = simulate_batch(power_t[idx_t], speed_t[idx_t], pc, coeffs, grid,
                                    steps_per_pass=args.steps_per_pass)
            all_pred_soft.append((idx, soft_ablation_depth_um(T_max, grid.dz).numpy()))
            all_pred_hard.append((idx, hard_ablation_depth_um(T_max, grid.dz).numpy()))

    pred_soft = np.zeros(len(df))
    pred_hard = np.zeros(len(df))
    for idx, vals in all_pred_soft:
        for i, v in zip(idx, vals):
            pred_soft[i] = v
    for idx, vals in all_pred_hard:
        for i, v in zip(idx, vals):
            pred_hard[i] = v

    df["depth_pred_soft_um"] = pred_soft
    df["depth_pred_hard_um"] = pred_hard
    df.to_csv("results/finn_predictions.csv", index=False, float_format="%.3f")

    y = df["depth_um"].values
    ss_res = np.sum((y - pred_hard) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    rmse_final = np.sqrt(np.mean((y - pred_hard) ** 2))
    print(f"\nEğitim sonu (hard-threshold, {len(df)} örnek): R²={r2:.4f}  RMSE={rmse_final:.3f} µm")
    print(f"Öğrenilen parametreler: {coeffs.summary()}")

    pd.DataFrame(history).to_csv("results/finn_training_history.csv", index=False)
    pd.DataFrame([coeffs.summary()]).T.reset_index().rename(
        columns={"index": "Parametre", 0: "Değer"}).to_csv("results/finn_learned_params.csv", index=False)

    # ──────────────────────────────────────────────────────────────────────
    # GÖRSELLER
    # ──────────────────────────────────────────────────────────────────────
    hist_df = pd.DataFrame(history)
    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(hist_df["epoch"], hist_df["rmse_um"], color="#2e7d32", lw=2, marker="o", ms=3)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("RMSE (µm, yumuşak eşik)")
    ax1.set_title(f"FINN Eğitim Kaybı (n={len(df)} örnek, {args.epochs} epoch)")
    ax1.grid(alpha=0.3)
    fig1.tight_layout()
    fig1.savefig("figures/fig_finn_loss_curve.png", dpi=150, bbox_inches="tight")

    T_range = torch.linspace(300, 3500, 200)
    with torch.no_grad():
        k_learned = coeffs.k(T_range).numpy()
        cp_learned = coeffs.cp(T_range).numpy()
    k_literature = 148.0 * (T_range.numpy() / 300.0) ** (-1.4)

    fig2, (axa, axb) = plt.subplots(1, 2, figsize=(11, 4.5))
    axa.plot(T_range.numpy(), k_learned, color="#e08a2b", lw=2, label="Öğrenilen k(T)")
    axa.plot(T_range.numpy(), k_literature, color="#3b7dd8", lw=1.5, ls="--", label="Literatür (k0=148, n=1.4)")
    axa.set_xlabel("T (K)"); axa.set_ylabel("k (W/m·K)"); axa.set_title("Isıl İletkenlik")
    axa.legend(fontsize=8); axa.grid(alpha=0.3)

    axb.plot(T_range.numpy(), cp_learned, color="#e08a2b", lw=2, label="Öğrenilen c_p(T)")
    axb.axhline(700, color="#3b7dd8", lw=1.5, ls="--", label="Literatür (300K, ~700)")
    axb.set_xlabel("T (K)"); axb.set_ylabel("c_p (J/kg·K)"); axb.set_title("Özgül Isı")
    axb.legend(fontsize=8); axb.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("figures/fig_finn_learned_coeffs.png", dpi=150, bbox_inches="tight")

    fig3, ax3 = plt.subplots(figsize=(6, 6))
    ax3.scatter(y, pred_hard, s=25, alpha=0.7, c=df["power"], cmap="viridis")
    lim = [0, max(y.max(), pred_hard.max()) * 1.05]
    ax3.plot(lim, lim, "k--", lw=1, alpha=0.5)
    ax3.set_xlim(lim); ax3.set_ylim(lim)
    ax3.set_xlabel("Ölçülen derinlik (µm)"); ax3.set_ylabel("FINN tahmini (µm, hard-threshold)")
    ax3.set_title(f"FINN — Tahmin vs Ölçüm (n={len(df)}, R²={r2:.3f})")
    ax3.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig("figures/fig_finn_pred_vs_measured.png", dpi=150, bbox_inches="tight")

    print("\nKaydedildi: results/finn_predictions.csv, results/finn_training_history.csv, "
          "results/finn_learned_params.csv")
    print("Kaydedildi: figures/fig_finn_loss_curve.png, fig_finn_learned_coeffs.png, fig_finn_pred_vs_measured.png")
    print("\nTamamlandı.")


if __name__ == "__main__":
    main()
