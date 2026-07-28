#!/usr/bin/env python3
"""
PINN — Physics-Informed Neural Network, 1D Isı İletimi (Silicon Wafer)
===========================================================================
FINN'den (finn/) farkı: burada ızgara/sonlu-hacim çözücü YOK. Sıcaklık alanı
T(z,t; P,v,pass) doğrudan bir sinir ağıyla parametrize ediliyor; governing
equation, kayıp fonksiyonuna otomatik türev (autograd) ile hesaplanan bir
PDE-rezidüel terimi olarak giriyor (klasik PINN — Raissi et al. 2019 tarzı).

Governing equation (FINN.md §2, 1D, gizli ısı terimi olmadan — §5a basit eşik):
    ρ·c_p(T)·∂T/∂t = ∂/∂z(k(T)·∂T/∂z) + Q(z,t)

Ağ, tüm (güç, hız, pass) örnekleri için TEK bir model — girdisine süreç
parametreleri de veriliyor ("parametrik PINN"), böylece 552 farklı deney
noktası tek bir T(z,t;·) fonksiyonunu paylaşarak öğreniyor.

k(T), c_p(T), A, μ_a öğrenilebilir malzeme katsayıları finn/finn_model.py'deki
MaterialCoeffs ile AYNI parametrizasyon — kod tekrarı burada bilinçli
(pinn/ klasörünün finn/'e bağımlı olmaması, farklı CWD'lerden çalıştırılabilmesi
için); iki dosya senkron tutulmalı.

Birimler: SI. Girdi normalizasyonu: z_norm=z/Z_max, τ=t/T_total(örnek) ∈[0,1]
(T_total = pass_count × periyot(hız)) — zincir kuralıyla fiziksel türevlere
çevriliyor (bkz. train_pinn.py).
"""

import math
import torch
import torch.nn as nn

RHO_SI = 2330.0
T0 = 300.0
T_VAP = 3538.0
W0 = 15e-6
Z_MAX = 300e-6


class MaterialCoeffs(nn.Module):
    """finn/finn_model.py ile aynı — bkz. modül docstring'i (bilinçli kod tekrarı)."""

    def __init__(self):
        super().__init__()
        self._k0_raw = nn.Parameter(torch.tensor(self._inv_sigmoid((148.0 - 10.0) / (500.0 - 10.0))))
        self._n_raw = nn.Parameter(torch.tensor(0.0))
        self._cp0_raw = nn.Parameter(torch.tensor(self._inv_sigmoid((700.0 - 300.0) / (1500.0 - 300.0))))
        self._cpb_raw = nn.Parameter(torch.tensor(0.0))
        self._A_raw = nn.Parameter(torch.tensor(0.0))
        self._mua_raw = nn.Parameter(torch.tensor(self._inv_sigmoid(math.log(1e5 / 1e3) / math.log(1e7 / 1e3))))
        # §5b enerji-dengesi kriteri için gizli ısılar (J/kg). Silikon literatür
        # değerleri: L_m (erime) ≈ 1.79 MJ/kg, L_v (buharlaşma) ≈ 12.8 MJ/kg —
        # başlangıç noktası, öğrenilebilir. Aralıklar: L_m∈[0.5,5] MJ/kg, L_v∈[3,20] MJ/kg.
        self._Lm_raw = nn.Parameter(torch.tensor(self._inv_sigmoid((1.79e6 - 0.5e6) / (5e6 - 0.5e6))))
        self._Lv_raw = nn.Parameter(torch.tensor(self._inv_sigmoid((12.8e6 - 3e6) / (20e6 - 3e6))))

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

    def latent_heats(self):
        Lm = 0.5e6 + (5e6 - 0.5e6) * torch.sigmoid(self._Lm_raw)
        Lv = 3e6 + (20e6 - 3e6) * torch.sigmoid(self._Lv_raw)
        return Lm, Lv

    def sensible_heat(self, T_hi, T_lo=T0):
        """∫_{T_lo}^{T_hi} c_p(T) dT  [J/kg] — kapalı form (c_p doğrusal T-bağımlı)."""
        cp0, b = self.cp0_b()
        u_hi, u_lo = T_hi - 300.0, T_lo - 300.0
        return cp0 * ((u_hi - u_lo) + b / (2 * 300.0) * (u_hi ** 2 - u_lo ** 2))

    def ablation_energy_threshold(self):
        """E_thresh [J/m^3] — §5b: ρ·(c_p ile T0->T_vap duyulur ısı + L_m + L_v)."""
        Lm, Lv = self.latent_heats()
        return RHO_SI * (self.sensible_heat(T_VAP) + Lm + Lv)

    def summary(self):
        k0, n = self.k0_n()
        cp0, b = self.cp0_b()
        Lm, Lv = self.latent_heats()
        return {
            "k0 (W/mK)": k0.item(), "n": n.item(),
            "cp0 (J/kgK)": cp0.item(), "cp_b": b.item(),
            "A (soğurma)": self.A().item(), "mu_a (1/m)": self.mu_a().item(),
            "L_m (MJ/kg)": Lm.item() / 1e6, "L_v (MJ/kg)": Lv.item() / 1e6,
            "E_thresh (MJ/m3)": self.ablation_energy_threshold().item() / 1e6,
        }


class TemperatureNet(nn.Module):
    """T(z_norm, tau, P_norm, v_norm, pass_norm) -> T [K].  Girdi: (N,5), çıktı: (N,).

    tanh aktivasyon (ikinci türevi düzgün — PDE rezidüeli için gerekli;
    ReLU gibi parçalı-doğrusal aktivasyonlar ikinci türevde sıfır verir).
    """

    def __init__(self, hidden=64, n_layers=4):
        super().__init__()
        layers = [nn.Linear(5, hidden), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)
        self.T_SCALE = 3000.0  # çıktıyı makul bir K aralığına ölçekler
        # Ham çıktının başlangıçtaki dağılımı ağırlık başlatmaya (seed'e) bağlı
        # olarak T0'dan çok uzağa kayabiliyor -> T_vap civarına hiç değmiyor ->
        # sigmoid(T-T_vap) her yerde doygun -> veri kaybının gradyanı sıfır.
        # calibrate() bunu, ham çıktıyı sıfır-ortalama/birim-varyansa normalize
        # ederek düzeltiyor (bir kerelik, eğitim öncesi).
        self.register_buffer("_out_shift", torch.tensor(0.0))
        self.register_buffer("_out_scale", torch.tensor(1.0))

    def calibrate(self, n_calib=1000):
        with torch.no_grad():
            z = torch.rand(n_calib); tau = torch.rand(n_calib)
            P = torch.rand(n_calib); v = torch.rand(n_calib); pc = torch.rand(n_calib)
            X = torch.stack([z, tau, P, v, pc], dim=-1)
            raw = self.net(X).squeeze(-1)
            self._out_shift = raw.mean()
            self._out_scale = 1.0 / (raw.std() + 1e-6)

    def forward(self, z_norm, tau, P_norm, v_norm, pass_norm):
        X = torch.stack([z_norm, tau, P_norm, v_norm, pass_norm], dim=-1)
        raw = self.net(X).squeeze(-1)
        raw_norm = (raw - self._out_shift) * self._out_scale
        return T0 + raw_norm * self.T_SCALE


def laser_intensity(power, speed, t, w0=W0):
    """I(t) [W/m^2] — sabit bir yüzey noktasından geçen Gaussian ışın (finn_model.py ile aynı)."""
    x = speed * t
    return (2.0 * power) / (math.pi * w0 ** 2) * torch.exp(-2.0 * x ** 2 / w0 ** 2)


def pulse_period(speed, w0=W0, sigma=3.0):
    """Bir geçişin kapladığı fiziksel süre [s] (±sigma·w0 penceresi)."""
    return 2.0 * sigma * w0 / speed


def physical_time(tau, pass_count, speed, w0=W0, sigma=3.0):
    """Normalize edilmiş τ∈[0,1]'den fiziksel t'ye (geçiş-içi yerel zamanla, ısı birikimli)."""
    period = pulse_period(speed, w0, sigma)
    T_total = pass_count * period
    t_global = tau * T_total
    pass_idx = torch.floor(t_global / period)
    t_local = t_global - pass_idx * period - sigma * w0 / speed  # geçiş merkezine göre
    return t_local, T_total


def volumetric_source(power, speed, t_local, z_phys, coeffs, w0=W0):
    """Q(z,t) [W/m^3] — Beer-Lambert soğurmalı hacimsel kaynak (finn_model.py ile aynı mantık)."""
    I_surface = laser_intensity(power, speed, t_local, w0)
    A = coeffs.A()
    mu_a = coeffs.mu_a()
    return mu_a * A * I_surface * torch.exp(-mu_a * z_phys)


def soft_ablation_depth_um(T_max_profile, dz_phys, T_vap=T_VAP, sharpness=25.0):
    """T_max(z) profilinden (n_samples, n_z) türevlenebilir derinlik tahmini [µm]."""
    indicator = torch.sigmoid((T_max_profile - T_vap) / sharpness)
    return indicator.sum(dim=-1) * dz_phys * 1e6


def hard_ablation_depth_um(T_max_profile, dz_phys, T_vap=T_VAP):
    indicator = (T_max_profile >= T_vap).float()
    return indicator.sum(dim=-1) * dz_phys * 1e6


def single_pulse_dose(power, speed, w0=W0):
    """∫I(t)dt — tek geçişlik yüzey doz yoğunluğu [J/m^2].

    Kapalı form: I(t)=2P/(πw0²)·exp(-2v²t²/w0²) Gaussian integrali
    ∫I dt = P/(w0·v)·sqrt(2/π)  (sayısal integrasyonla doğrulandı, bkz. commit notu).
    """
    return power / (w0 * speed) * math.sqrt(2.0 / math.pi)


def energy_balance_depth_um(power, speed, pass_count, coeffs, w0=W0):
    """§5b — kapalı-form enerji-dengesi ablasyon derinliği [µm].

    Q(z,t)=μ_a·A·I(t)·exp(-μ_a z) hem z hem t'de ayrışabilir olduğu için,
    biriken hacimsel enerji de ayrışıyor: E(z) = E(0)·exp(-μ_a z).
    E(z) ≥ E_thresh koşulunu z için çözünce kapalı form derinlik çıkıyor —
    T(z,t) ağına veya zaman-adımlı bir çözüme gerek kalmadan, doğrudan
    öğrenilebilir katsayılardan (A, μ_a, L_m, L_v, c_p) hesaplanıyor.
    Bu formül T_max(z)'nin yumuşak-eşiklenmesinden çok daha iyi koşullu:
    ne "hiç ablasyon yok" ne "sınırsız ısınma" gibi patolojik uçlara sıkışmıyor.
    """
    A = coeffs.A()
    mu_a = coeffs.mu_a()
    E_thresh = coeffs.ablation_energy_threshold()
    dose = single_pulse_dose(power, speed, w0)          # (B,) J/m^2
    E0 = pass_count * mu_a * A * dose                     # (B,) J/m^3 (yüzeyde)
    ratio = (E0 / E_thresh).clamp(min=1e-12)
    z_abl = torch.relu(torch.log(ratio) / mu_a)           # metre
    return z_abl * 1e6
