#!/usr/bin/env python3
"""
PINN Eğitimi — Silicon Wafer, 1D Isı İletimi (v2 — §5b enerji-dengesi)
==========================================================================
    python train_pinn.py [--subset N] [--epochs N]

v1'de (bkz. git geçmişi) veri kaybı, T(z,t) ağının T_max(z) profilinden
yumuşak-eşikle çıkarılan derinlikle hesaplanıyordu — bu, §5a'nın (gizli ısı yok)
kötü koşullu kayıp yüzeyi yüzünden modelin "her yerde 0 derinlik" dejenere
çözümüne çökmesine yol açtı (bkz. pinn/README.md, FINN'de de aynı sorun bulundu).

v2: §5b enerji-dengesi kriterinin KAPALI FORM çözümü (energy_balance_depth_um,
bkz. pinn_model.py) artık BİRİNCİL veri kaybı kaynağı — T(z,t) ağına veya zaman
adımlamaya ihtiyaç duymadan, doğrudan öğrenilebilir katsayılardan (A, μ_a, L_m,
L_v, c_p) hesaplanıyor, ne "hiç ablasyon" ne "sınırsız ısınma" uçlarına sıkışmıyor.

Kayıp fonksiyonu 4 terimden oluşuyor:
  1. Veri kaybı (birincil) — kapalı-form enerji-dengesi derinliği vs ölçülen derinlik.
  2. PDE rezidüel (ikincil/düzenleyici) — governing equation, T(z,t) ağı üzerinden
     rastgele kolokasyon noktalarında otomatik türevle hesaplanıp sıfıra zorlanıyor;
     ısı iletimi fiziğinin (k(T), c_p(T)) veri kaybıyla tutarlı kalmasını sağlıyor.
  3. Başlangıç koşulu (IC) — τ=0'da T=T0.
  4. Sınır koşulu (BC) — z=0 ve z=Z_max'ta yalıtılmış (∂T/∂z=0).

PDE/IC/BC terimleri O(1) ölçeğe normalize ediliyor (aksi halde ham W/m^3
mertebesindeki rezidüel, µm cinsindeki veri kaybını tamamen bastırır).
"""

import argparse
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pinn_model import (TemperatureNet, MaterialCoeffs, physical_time, volumetric_source,
                         energy_balance_depth_um, T0, T_VAP, Z_MAX, RHO_SI)

METADATA_DIR = "../data/metadata"
METADATA_FILES = [
    "DatasetMetadata11062025.xlsx", "26082025_metadata.xlsx", "01072026_metadata.xlsx",
    "13072026_metadata.xlsx", "14072026_metadata.xlsx", "16072026_metadata.xlsx",
    "21072026_metadata.xlsx", "06082025_metadata.xlsx",
]

P_SCALE, V_SCALE, PASS_SCALE = 2.0, 3.0, 50.0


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
    return (raw.groupby(["power", "scan_speed", "pass_count"], as_index=False)
               .agg(depth_um=("depth_um", "mean")))


def data_loss_and_pred(coeffs, power, speed, pass_count):
    """§5b kapalı-form enerji-dengesi derinliği — T(z,t) ağına ihtiyaç yok.
    Tek bir değer döndürür (yumuşak/sert ayrımı yok — formül zaten türevlenebilir
    ve pürüzsüz, v1'deki gibi bir eşikleme yaklaşıklaması gerekmiyor)."""
    return energy_balance_depth_um(power, speed, pass_count, coeffs)


def pde_residual_loss(net, coeffs, power, speed, pass_count, n_pde=4):
    B = power.shape[0]
    rep = lambda x: x.repeat_interleave(n_pde)
    power_r, speed_r, pass_r = rep(power), rep(speed), rep(pass_count)
    N = B * n_pde

    z_norm = torch.rand(N, requires_grad=True)
    tau = torch.rand(N, requires_grad=True)
    P_n = power_r / P_SCALE
    v_n = speed_r / V_SCALE
    pc_n = pass_r / PASS_SCALE

    T = net(z_norm, tau, P_n, v_n, pc_n)

    dT_dznorm = torch.autograd.grad(T, z_norm, grad_outputs=torch.ones_like(T), create_graph=True)[0]
    dT_dtau = torch.autograd.grad(T, tau, grad_outputs=torch.ones_like(T), create_graph=True)[0]

    t_local, T_total = physical_time(tau, pass_r, speed_r)
    dT_dt_phys = dT_dtau / T_total

    dT_dzphys = dT_dznorm / Z_MAX
    k_val = coeffs.k(T)
    q_flux = k_val * dT_dzphys
    dqflux_dznorm = torch.autograd.grad(q_flux, z_norm, grad_outputs=torch.ones_like(q_flux), create_graph=True)[0]
    dqflux_dzphys = dqflux_dznorm / Z_MAX

    z_phys = z_norm.detach() * Z_MAX
    Q = volumetric_source(power_r, speed_r, t_local, z_phys, coeffs)

    cp_val = coeffs.cp(T)
    residual = RHO_SI * cp_val * dT_dt_phys - dqflux_dzphys - Q

    Q_ref = Q.detach().abs().max().clamp(min=1.0)
    loss = (residual / Q_ref).pow(2).mean()
    return loss


def ic_bc_loss(net, power, speed, pass_count, n_pts=4):
    B = power.shape[0]
    rep = lambda x: x.repeat_interleave(n_pts)
    power_r, speed_r, pass_r = rep(power), rep(speed), rep(pass_count)
    N = B * n_pts
    P_n, v_n, pc_n = power_r / P_SCALE, speed_r / V_SCALE, pass_r / PASS_SCALE

    # IC: tau=0, rastgele z -> T=T0
    z_ic = torch.rand(N)
    tau_ic = torch.zeros(N)
    T_ic = net(z_ic, tau_ic, P_n, v_n, pc_n)
    loss_ic = ((T_ic - T0) / net.T_SCALE).pow(2).mean()

    # BC: z=0 ve z=1, rastgele tau -> dT/dz_norm = 0 (yalıtılmış)
    tau_bc = torch.rand(2 * N)
    z_bc = torch.cat([torch.zeros(N), torch.ones(N)]).requires_grad_(True)
    P_bc = torch.cat([P_n, P_n]); v_bc = torch.cat([v_n, v_n]); pc_bc = torch.cat([pc_n, pc_n])
    T_bc = net(z_bc, tau_bc, P_bc, v_bc, pc_bc)
    dT_dz_bc = torch.autograd.grad(T_bc, z_bc, grad_outputs=torch.ones_like(T_bc), create_graph=True)[0]
    loss_bc = (dT_dz_bc / 1000.0).pow(2).mean()  # kabaca T_SCALE mertebesine normalize

    return loss_ic, loss_bc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--w-pde", type=float, default=1.0)
    ap.add_argument("--w-ic", type=float, default=1.0)
    ap.add_argument("--w-bc", type=float, default=1.0)
    ap.add_argument("--w-data", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = load_data()
    print(f"Tekil (power, hız, pass) kombinasyonu (tam veri): {len(df)}")
    if args.subset and args.subset < len(df):
        df = df.sample(n=args.subset, random_state=args.seed).reset_index(drop=True)
        print(f"HIZLI PROTOTİP: {len(df)} örnekle eğitiliyor.")

    power_all = torch.tensor(df["power"].values, dtype=torch.float32)
    speed_all = torch.tensor(df["scan_speed"].values / 1000.0, dtype=torch.float32)
    pass_all = torch.tensor(df["pass_count"].values, dtype=torch.float32)
    depth_all = torch.tensor(df["depth_um"].values, dtype=torch.float32)
    n = len(df)

    net = TemperatureNet(hidden=64, n_layers=4)
    net.calibrate()
    coeffs = MaterialCoeffs()
    optimizer = torch.optim.Adam(list(net.parameters()) + list(coeffs.parameters()), lr=args.lr)

    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        epoch_losses = {"data": 0.0, "pde": 0.0, "ic": 0.0, "bc": 0.0, "total": 0.0}
        n_batches = 0
        for start in range(0, n, args.batch_size):
            idx = perm[start:start + args.batch_size]
            p_b, v_b, pc_b, y_b = power_all[idx], speed_all[idx], pass_all[idx], depth_all[idx]

            optimizer.zero_grad()
            pred = data_loss_and_pred(coeffs, p_b, v_b, pc_b)
            loss_data = ((pred - y_b) ** 2).mean()
            loss_pde = pde_residual_loss(net, coeffs, p_b, v_b, pc_b)
            loss_ic, loss_bc = ic_bc_loss(net, p_b, v_b, pc_b)

            loss = (args.w_data * loss_data + args.w_pde * loss_pde
                    + args.w_ic * loss_ic + args.w_bc * loss_bc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(coeffs.parameters()), max_norm=5.0)
            optimizer.step()

            epoch_losses["data"] += loss_data.item()
            epoch_losses["pde"] += loss_pde.item()
            epoch_losses["ic"] += loss_ic.item()
            epoch_losses["bc"] += loss_bc.item()
            epoch_losses["total"] += loss.item()
            n_batches += 1

        for k in epoch_losses:
            epoch_losses[k] /= n_batches
        rmse = epoch_losses["data"] ** 0.5
        history.append({"epoch": epoch, "rmse_um": rmse, **epoch_losses})
        elapsed = time.time() - t0
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d}/{args.epochs}  RMSE={rmse:7.3f} µm  "
                  f"[pde={epoch_losses['pde']:.4f} ic={epoch_losses['ic']:.4f} bc={epoch_losses['bc']:.4f}]  "
                  f"[{elapsed:6.1f}s]")

    # ── Değerlendirme ──────────────────────────────────────────────────
    with torch.no_grad():
        pred = data_loss_and_pred(coeffs, power_all, speed_all, pass_all)
    y = depth_all.numpy()
    pred_np = pred.numpy()
    ss_res = np.sum((y - pred_np) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    rmse_final = np.sqrt(np.mean((y - pred_np) ** 2))
    print(f"\nEğitim sonu ({n} örnek): R²={r2:.4f}  RMSE={rmse_final:.3f} µm")
    print(f"Öğrenilen malzeme katsayıları: {coeffs.summary()}")

    df["depth_pred_um"] = pred_np
    df.to_csv("results/pinn_predictions.csv", index=False, float_format="%.3f")
    pd.DataFrame(history).to_csv("results/pinn_training_history.csv", index=False)
    pd.DataFrame([coeffs.summary()]).T.reset_index().rename(
        columns={"index": "Parametre", 0: "Değer"}).to_csv("results/pinn_learned_params.csv", index=False)

    # ── Görseller ──────────────────────────────────────────────────────
    hist_df = pd.DataFrame(history)
    fig1, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hist_df["epoch"], hist_df["rmse_um"], color="#2e7d32", lw=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("RMSE (µm, veri kaybı)")
    axes[0].set_title("Veri Kaybı"); axes[0].grid(alpha=0.3)
    axes[1].plot(hist_df["epoch"], hist_df["pde"], label="PDE (norm.)", color="#e08a2b")
    axes[1].plot(hist_df["epoch"], hist_df["ic"], label="IC (norm.)", color="#3b7dd8")
    axes[1].plot(hist_df["epoch"], hist_df["bc"], label="BC (norm.)", color="#c0392b")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Kayıp (normalize)")
    axes[1].set_title("Fizik Kayıpları (PDE/IC/BC)"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig1.suptitle(f"PINN Eğitimi (n={n} örnek, {args.epochs} epoch)")
    fig1.tight_layout()
    fig1.savefig("figures/fig_pinn_loss_curves.png", dpi=150, bbox_inches="tight")

    fig2, ax2 = plt.subplots(figsize=(6, 6))
    sc = ax2.scatter(y, pred_np, s=25, alpha=0.7, c=df["power"], cmap="viridis")
    lim = [0, max(y.max(), pred_np.max()) * 1.05]
    ax2.plot(lim, lim, "k--", lw=1, alpha=0.5)
    ax2.set_xlim(lim); ax2.set_ylim(lim)
    ax2.set_xlabel("Ölçülen derinlik (µm)"); ax2.set_ylabel("PINN tahmini (µm, enerji-dengesi)")
    ax2.set_title(f"PINN — Tahmin vs Ölçüm (n={n}, R²={r2:.3f})")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("figures/fig_pinn_pred_vs_measured.png", dpi=150, bbox_inches="tight")

    print("\nKaydedildi: results/pinn_predictions.csv, pinn_training_history.csv, pinn_learned_params.csv")
    print("Kaydedildi: figures/fig_pinn_loss_curves.png, fig_pinn_pred_vs_measured.png")
    print("\nTamamlandı.")


if __name__ == "__main__":
    main()
