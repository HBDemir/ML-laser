#!/usr/bin/env python3
"""
Alüminyum (AlMg3) ölçüm noktası planı — kapsama-maksimize sıralama
====================================================================
    python3 scripts/plan_aluminium_measurements.py

process_3 Bölüm 18'de Steel üzerinde ölçülen bulgu: bir malzemeyi modele
tanıtmak için ~12-16 nokta tam-veri tavanının %80'ine ulaştırıyor (n=24'te
%93), VE nokta seçimi yöntemi fark yaratıyor — kapsama-maksimize
(farthest-point) seçim rastgele seçimi geçiyor (R² 0.464 vs 0.428), buna
karşılık "en zor noktaları seç" stratejisi tamamen çöküyor (R² = -22).

Bu script aynı farthest-point algoritmasını Alüminyum için tanımlanan aday
ızgaraya uyguluyor. Çıktı SIRALI bir liste: her prefix (ilk 8, ilk 12, ilk
16...) o boyut için kapsama açısından yakın-optimal bir alt küme oluşturur,
yani ölçüm bütçesi neyse listeden o kadarı alınabilir.

Aday ızgara gerekçesi:
  - Güç 1.45 W sabit — Steel ile birebir karşılaştırılabilirlik için
    (Steel'in tamamı 1.45 W'ta ölçülmüş).
  - Hız 10-950 mm/s, 50'şer adım — Steel'in pass=10 kolundaki aralıkla aynı.
  - Pass 1/5/10 Steel ile ortak; pass=20 EKLENDİ, çünkü Alüminyum'un optik
    soğurması yalnızca ~%8 (Steel %32, Silicon %69) ve termal difüzivitesi
    yüksek (5.4e-5 m²/s) — yani ısı hızla yayılıyor ve az enerji soğuruluyor.
    Bu ikisi birlikte çok sığ ablasyon demek; yüksek hızlarda ölçülebilir
    derinlik hiç oluşmayabilir. pass=20 kolu, sığ kalan bölgede ölçülebilir
    sinyal elde etmek için güvence.
    (Kaynak: "Optical-Thermal Properties of Processed Materials.xlsx")

Çıktı: results/aluminium_measurement_plan.csv
"""

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# ADAY IZGARA
# ──────────────────────────────────────────────────────────────────────────────
POWER_W = 1.45
SPEEDS = list(range(10, 51, 40)) + list(range(50, 1000, 50))   # 10, 50, 100, ... 950
PASSES = [1, 5, 10, 20]

grid = pd.DataFrame(
    [(POWER_W, s, p) for p in PASSES for s in SPEEDS],
    columns=["power_W", "scan_speed_mms", "pass_count"],
)

# ──────────────────────────────────────────────────────────────────────────────
# KAPSAMA-MAKSIMIZE (FARTHEST-POINT) SIRALAMA
# process_3'teki ablation_steel_transfer_sample_size.py ile aynı mantık:
# normalize [log(hız), pass] uzayında centroid'den en uzak noktayla başla,
# sonra her adımda seçilenlere en uzak olanı ekle (greedy max-min mesafe).
# ──────────────────────────────────────────────────────────────────────────────
feat = np.column_stack([np.log(grid["scan_speed_mms"].values),
                        grid["pass_count"].values.astype(float)])
norm = (feat - feat.min(0)) / (feat.max(0) - feat.min(0))

centroid = norm.mean(0)
order = [int(np.argmax(np.linalg.norm(norm - centroid, axis=1)))]
remaining = set(range(len(grid))) - set(order)
while remaining:
    rem = np.array(sorted(remaining))
    d = np.min(np.linalg.norm(norm[rem][:, None, :] - norm[None, order, :], axis=2), axis=1)
    nxt = int(rem[np.argmax(d)])
    order.append(nxt)
    remaining.discard(nxt)

plan = grid.iloc[order].reset_index(drop=True)
plan.insert(0, "sira", range(1, len(plan) + 1))

# Her prefix'in kapsama kalitesini ölç: seçilmeyen noktaların en yakın
# seçilmiş noktaya uzaklığının maksimumu (küçük = iyi kapsama).
cov = []
for k in range(1, len(plan) + 1):
    sel = norm[order[:k]]
    rest = norm[order[k:]]
    cov.append(0.0 if len(rest) == 0
               else float(np.max(np.min(np.linalg.norm(rest[:, None, :] - sel[None, :, :], axis=2), axis=1))))
plan["kapsama_hatasi"] = np.round(cov, 4)

plan.to_csv("results/aluminium_measurement_plan.csv", index=False)

# ──────────────────────────────────────────────────────────────────────────────
# RAPOR
# ──────────────────────────────────────────────────────────────────────────────
print(f"Aday ızgara: {len(grid)} nokta "
      f"({POWER_W} W, pass {PASSES}, hız {min(SPEEDS)}-{max(SPEEDS)} mm/s)\n")
print("ÖNERİLEN ÖLÇÜM SIRASI (ilk 24):")
print(plan.head(24).to_string(index=False))

print("\nBütçe senaryoları (process_3 Steel bulgusuna göre beklenen tavan oranı):")
for k, note in [(8, "~%66 (hızlı ön-kontrol)"),
                (12, "~%78 (minimum makul)"),
                (16, "~%81 (ÖNERİLEN)"),
                (24, "~%93 (güvenli)")]:
    sub = plan.head(k)
    print(f"  ilk {k:>2} nokta → kapsama hatası {plan.loc[k-1, 'kapsama_hatasi']:.3f} | "
          f"pass dağılımı {dict(sub['pass_count'].value_counts().sort_index())} | tavan {note}")

print("\nKaydedildi: results/aluminium_measurement_plan.csv")
