#!/usr/bin/env python3
"""
FINN — 1D Isı İletimi Çekirdeği (Finite Volume, öğrenilebilir malzeme katsayıları)
=====================================================================================
FINN.md'deki §2 governing equation'ın 1D (yalnızca derinlik ekseni z), tek-basamak
ablasyon-eşiği (§5a) sadeleştirmesi. Fiziksel iskelet (korunum yasası, sonlu hacim
ayrıklaştırması, Gaussian kaynak) SABİT; k(T), c_p(T), soğurma katsayısı A ve optik
soğurma derinliği μ_a ÖĞRENİLEN parametreler.

Bilinçli sadeleştirmeler (ilk sürüm — "önce basit 1D'yle başlayalım"):
  • x, y yok — yalnızca ışın merkezinin geçtiği noktadaki z-ekseni sıcaklık profili
    modelleniyor (lateral ısı yayılımı ihmal edildi).
  • k(T), c_p(T) küçük MLP yerine fiziksel forma sadık, düşük parametreli
    (k(T)=k0·(T/300)^-n, c_p(T)=c_p0·(1+b·(T-300)/300)) — 552 nokta ile kısıtlanan
    bir PDE ters probleminde tam bir MLP tanımlanamaz (underdetermined) olurdu.
  • Faz değişimi gizli ısısı (Lv, Lm) yok — yalnızca eşik-tabanlı ablasyon (§5a).
  • 400 kHz'lik tekil pulslar çözülmüyor — FINN.md §6'nın önerdiği gibi makroskopik/
    zaman-ortalamalı Gaussian zarf kullanılıyor (TTM tek-puls ön-işleme adımı atlandı).
  • Geçişler (pass) arası bekleme süresi veri setinde yok — ardışık geçişlerin hemen
    art arda geldiği varsayıldı (ısı birikimi üst sınırı; gerçek tarama zamanlamasıyla
    kalibre edilmeli).
  • ρ (yoğunluk) sabit tutuldu (silikon için ~2330 kg/m³, literatürde T'ye çok az
    bağımlı) — yalnızca k, c_p, A, μ_a öğreniliyor.

Birimler: SI (metre, saniye, Kelvin, kg, W).
"""

import math
import torch
import torch.nn as nn

# ──────────────────────────────────────────────────────────────────────────────
# SABİT FİZİKSEL PARAMETRELER (öğrenilmeyen)
# ──────────────────────────────────────────────────────────────────────────────
RHO_SI = 2330.0      # kg/m^3 — silikon yoğunluğu (literatür, FINN.md'de yok)
T0 = 300.0           # K — ortam/başlangıç sıcaklığı
T_VAP = 3538.0       # K — silikon kaynama noktası (~3265 °C), ablasyon eşiği (FINN.md dışı, literatür)
W0 = 15e-6           # m — odak yarıçapı (spot size 15 µm, metadata + FINN.md ile tutarlı)


class MaterialCoeffs(nn.Module):
    """Silikon için öğrenilebilir, sıcaklığa bağlı malzeme katsayıları.

    Tüm ham parametreler sigmoid/tanh ile fiziksel olarak makul aralıklara
    sıkıştırılıyor — aksi halde PDE'nin içinden geçen gradyan, eğitim
    başlarken kolayca kararsız (NaN) bir k veya c_p'ye sürükleyebilir.
    """

    def __init__(self):
        super().__init__()
        # k(T) = k0 * (T/300)^-n ,  k0 ∈ [10, 500] W/mK,  n ∈ [0.9, 1.9]
        self._k0_raw = nn.Parameter(torch.tensor(self._inv_sigmoid((148.0 - 10.0) / (500.0 - 10.0))))
        self._n_raw = nn.Parameter(torch.tensor(0.0))  # n = 1.4 + 0.5*tanh(raw), init tam 1.4
        # c_p(T) = cp0 * (1 + b*(T-300)/300),  cp0 ∈ [300, 1500] J/kgK,  b ∈ [-0.5, 0.5]
        self._cp0_raw = nn.Parameter(torch.tensor(self._inv_sigmoid((700.0 - 300.0) / (1500.0 - 300.0))))
        self._cpb_raw = nn.Parameter(torch.tensor(0.0))
        # A ∈ (0,1) soğurma katsayısı, başlangıç 0.5 (FINN.md'de sayısal değer yok — serbest fit)
        self._A_raw = nn.Parameter(torch.tensor(0.0))
        # mu_a ∈ [1e3, 1e7] 1/m  (penetrasyon derinliği 1mm .. 100nm), başlangıç ~1e5 (10 µm)
        self._mua_raw = nn.Parameter(torch.tensor(self._inv_sigmoid(math.log(1e5 / 1e3) / math.log(1e7 / 1e3))))

    @staticmethod
    def _inv_sigmoid(p):
        p = min(max(p, 1e-4), 1 - 1e-4)
        return math.log(p / (1 - p))

    def k0_n(self):
        k0 = 10.0 + (500.0 - 10.0) * torch.sigmoid(self._k0_raw)
        n = 1.4 + 0.5 * torch.tanh(self._n_raw)
        return k0, n

    def k(self, T):
        k0, n = self.k0_n()
        return k0 * (T / 300.0).clamp(min=0.2) ** (-n)

    def cp0_b(self):
        cp0 = 300.0 + (1500.0 - 300.0) * torch.sigmoid(self._cp0_raw)
        b = 0.5 * torch.tanh(self._cpb_raw)
        return cp0, b

    def cp(self, T):
        cp0, b = self.cp0_b()
        return (cp0 * (1 + b * (T - 300.0) / 300.0)).clamp(min=100.0)

    def A(self):
        return torch.sigmoid(self._A_raw)

    def mu_a(self):
        log_ratio = torch.sigmoid(self._mua_raw) * math.log(1e7 / 1e3)
        return 1e3 * torch.exp(log_ratio)

    def summary(self):
        k0, n = self.k0_n()
        cp0, b = self.cp0_b()
        return {
            "k0 (W/mK)": k0.item(), "n": n.item(),
            "cp0 (J/kgK)": cp0.item(), "cp_b": b.item(),
            "A (soğurma)": self.A().item(), "mu_a (1/m)": self.mu_a().item(),
            "1/mu_a — penetrasyon derinliği (µm)": 1e6 / self.mu_a().item(),
        }


class FVGrid:
    """1D üniform sonlu-hacim ızgarası (derinlik ekseni z, z=0 yüzey)."""

    def __init__(self, z_max=300e-6, n_cells=60, device="cpu"):
        self.n_cells = n_cells
        self.dz = z_max / n_cells
        self.z_centers = torch.linspace(self.dz / 2, z_max - self.dz / 2, n_cells, device=device)


def laser_intensity(power, speed, t, w0=W0):
    """Yüzeydeki (z=0) zamanla değişen Gaussian ışın şiddeti I(t) [W/m^2].

    Sabit bir yüzey noktasının üzerinden hız `speed` ile geçen ışın merkezinin
    o noktaya göre konumu x(t) = speed*t (t=0 anında tam üstünden geçiyor).
    power, speed: (B,) tensörler.  t: skaler.
    """
    x = speed * t
    return (2.0 * power) / (math.pi * w0 ** 2) * torch.exp(-2.0 * x ** 2 / w0 ** 2)


def volumetric_source(power, speed, t, z_centers, coeffs, w0=W0):
    """Q(z,t) [W/m^3] — Beer-Lambert soğurmalı hacimsel kaynak (batched).

    power, speed: (B,)  ->  döndürür (B, Nz).
    NOT: FINN.md §4'teki formülde μ_a önçarpanı yazılmamış (boyutsal olarak
    W/m^2 kalıyor); burada Beer-Lambert kanunuyla tutarlı hacimsel kaynak
    (W/m^3) için μ_a çarpanı eklendi — bkz. modül docstring'i.
    """
    I_surface = laser_intensity(power, speed, t, w0)               # (B,)
    A = coeffs.A()
    mu_a = coeffs.mu_a()
    decay = torch.exp(-mu_a * z_centers).unsqueeze(0)               # (1, Nz)
    Q = (mu_a * A * I_surface).unsqueeze(1) * decay                 # (B, Nz)
    return Q


def build_fv_system(T, dt, dz, coeffs):
    """Yarı-örtük (semi-implicit) backward-Euler sistemi (I - dt*L) T^{n+1} = b'nin
    matrisini kurar. T: (B, Nz) mevcut sıcaklık. k(T), c_p(T) T^n'den (lagged) alınıyor.
    Döndürür: M (B, Nz, Nz), cp_cells (B, Nz).
    """
    B, Nz = T.shape
    k_cells = coeffs.k(T)                                            # (B, Nz)
    cp_cells = coeffs.cp(T)                                          # (B, Nz)
    k_face = 0.5 * (k_cells[:, :-1] + k_cells[:, 1:])                # (B, Nz-1)

    dt_col = dt.unsqueeze(1) if dt.dim() == 1 else dt                # (B, 1)
    coef = dt_col / (RHO_SI * cp_cells * dz ** 2)                    # (B, Nz)

    lower = -coef[:, 1:] * k_face                                    # (B, Nz-1), satır i>=1 kullanır
    upper = -coef[:, :-1] * k_face                                   # (B, Nz-1), satır i<=Nz-2 kullanır

    main = torch.ones_like(T)
    main[:, :-1] = main[:, :-1] + coef[:, :-1] * k_face
    main[:, 1:] = main[:, 1:] + coef[:, 1:] * k_face

    M = (torch.diag_embed(main)
         + torch.diag_embed(lower, offset=-1)
         + torch.diag_embed(upper, offset=1))
    return M, cp_cells


def simulate_batch(power, speed, pass_count, coeffs, grid,
                    steps_per_pass=12, pulses_sigma=3.0, device="cpu"):
    """Aynı `pass_count`'a sahip bir örnek grubu için 1D sıcaklık simülasyonu.

    power, speed: (B,) SI birimlerinde (W, m/s). pass_count: ortak tek skaler (int).
    Döndürür: T_max (B, Nz) — simülasyon boyunca her hücrede ulaşılan maksimum sıcaklık.
    """
    B = power.shape[0]
    Nz = grid.n_cells
    dz = grid.dz
    z_centers = grid.z_centers

    T = torch.full((B, Nz), T0, device=device)
    T_max = T.clone()

    # Her geçiş, ışın x=-3σ'dan +3σ'ya geçene kadar sürer: dwell = 2*pulses_sigma*w0/speed.
    # Geçişler arka arkaya (bekleme süresi yok — bkz. docstring varsayımı).
    dwell = 2.0 * pulses_sigma * W0 / speed                          # (B,)
    dt = dwell / steps_per_pass                                      # (B,) — hıza göre değişir

    for p in range(pass_count):
        t = -pulses_sigma * W0 / speed                               # (B,) geçiş başlangıcı
        for s in range(steps_per_pass):
            Q = volumetric_source(power, speed, t, z_centers, coeffs)  # (B, Nz)
            M, cp_cells = build_fv_system(T, dt, dz, coeffs)
            b = T + dt.unsqueeze(1) * Q / (RHO_SI * cp_cells)
            T = torch.linalg.solve(M, b.unsqueeze(-1)).squeeze(-1)
            T = T.clamp(min=200.0, max=6000.0)
            T_max = torch.maximum(T_max, T)
            t = t + dt

    return T_max


def soft_ablation_depth_um(T_max, dz, T_vap=T_VAP, sharpness=25.0):
    """T_max profilinden türevlenebilir (yumuşak eşik) ablasyon derinliği tahmini [µm]."""
    indicator = torch.sigmoid((T_max - T_vap) / sharpness)
    depth_m = indicator.sum(dim=-1) * dz
    return depth_m * 1e6


def hard_ablation_depth_um(T_max, dz, T_vap=T_VAP):
    """Raporlama için türevlenemeyen (gerçek eşik) ablasyon derinliği [µm]."""
    indicator = (T_max >= T_vap).float()
    depth_m = indicator.sum(dim=-1) * dz
    return depth_m * 1e6
