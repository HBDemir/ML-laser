# Process Diary 2 — Yeni veri (4 dosya), klasör reorganizasyonu, confusion matrix

**Tarih:** 23 Temmuz 2026
**Önceki tur:** [processdiary_1.md](processdiary_1.md)

## Gelen yeni veri

4 yeni metadata dosyası: `13072026_metadata.xlsx`, `14072026_metadata.xlsx`, `16072026_metadata.xlsx`, `21072026_metadata.xlsx`. Ayrıca 6 adet `_$*.xlsx` dosyası bulundu — bunlar Excel'in dosya açıkken oluşturduğu geçici kilit dosyaları (165 byte, sadece kullanıcı adı içeriyor), veri değil. `.gitignore`'a eklendi, repoya girmiyor.

| Dosya | Satır | Malzeme dağılımı | Not |
|---|---|---|---|
| 13072026_metadata.xlsx | 36 | Silicon Wafer: 36 | 1.45 W, hız 10–750 mm/s |
| 14072026_metadata.xlsx | 45 | Silicon Wafer: 45 | 1.45 W, hız 800–2400 mm/s |
| 16072026_metadata.xlsx | 45 | Silicon Wafer: 9, **Stainless Steel: 36** | karışık — dosya içinde iki malzeme birden |
| 21072026_metadata.xlsx | 20 | **Stainless Steel: 20** | pass=10 sabit, hız 10–950 mm/s |

`16072026_metadata.xlsx` ilk bakışta (ilk satırlar) tamamen Silicon Wafer gibi göründü, tam taramada 36 satırının Stainless Steel olduğu ortaya çıktı — dosya içi malzeme karışıklığına dikkat: her yeni dosyada `Material` sütunu ayrıca kontrol edilmeli, dosya adına/ilk satıra güvenilmemeli.

Kontrol: yeni Silicon Wafer satırları ile eski `01072026_metadata.xlsx` arasında `(power, hız, pass, sample date, sample no)` bazında **hiç çakışma yok** — tamamlayıcı veri, aynı Ağustos/Eylül 2025 deney serisinin daha önce girilmemiş satırları. Sonuç: **1.45 W Silicon Wafer verisi 45 → 135 ölçüme çıktı** (45 eski + 36 + 45 + 9 yeni).

**Stainless Steel** tamamen yeni bir malzeme: derinlikleri (3.8–168 µm, çoğu >50) silikondakinden kat kat fazla, step size farklı (5.6 µm vs 0.8 µm) — ayrı bir fiziksel rejim. Toplam **56 ölçüm** (36'sı 16072026'dan, 20'si 21072026'dan), tek güç (1.45 W), pass 1/5/10 — kendi başına model kurmaya henüz yetmiyor, bu turda **modele dahil edilmedi**, yalnızca özetlendi.

**Toplam metadata satırı: 477 → 623** (567 Silicon Wafer + 56 Stainless Steel).

## Yapılanlar

1. **Klasör reorganizasyonu** — `data/metadata/` ve `data/reviews/` klasörleri açıldı, tüm ham xlsx/csv dosyaları oraya taşındı. `ablation_ml_compare_multipower.py` artık `data/metadata/` altından okuyor.

2. **Model yeniden eğitildi** (yalnızca Silicon Wafer, 567 ham ölçüm → 552 tekil kombinasyon):

   | Model | CV R² | CV RMSE (µm) |
   |---|---|---|
   | **Gradient Boosting** ⭐ | **0.7776** | **3.36** |
   | Random Forest | 0.7043 | 3.90 |
   | Gaussian Process | 0.6715 | 4.06 |
   | SVR (RBF) | 0.6625 | 4.17 |
   | Polinom Regresyon (d=3) | 0.6210 | 4.42 |
   | Doğrusal Regresyon | 0.5187 | 4.99 |

   Gradient Boosting yine birinci; genişleyen 1.45 W verisi sayesinde CV R² hafif iyileşti (0.754 → 0.778).

3. **Confusion matrix üretildi** (`process_2/figures/fig10_confusion_matrix_multipower.png`, `confusion_matrix_multipower.csv`) — regresyon problemi olduğu için ölçülen derinlik 4 çeyreklik dilime bölündü (Sığ/Orta-düşük/Orta-yüksek/Derin), en iyi modelin out-of-fold CV tahminiyle karşılaştırıldı:
   - Tam isabet: **%62.7**
   - ±1 komşu dilim toleransı: **%97.8** (yani model neredeyse hiçbir zaman iki kategori birden yanılmıyor)
   - En çok karışan çift: Orta-düşük ↔ Orta-yüksek (beklenen — sınır civarındaki değerler).

4. **Görseller süreç bazlı klasörlere ayrıldı** — her process'in kendi çıktısı artık kendi klasöründe:
   - `process_1/figures/` — fig1–fig6 (tek-güç pipeline) + fig7–fig9'un process-1'deki ilk hali (git geçmişinden çıkarıldı).
   - `process_2/figures/` — fig7–fig9'un bu turda yeniden eğitilen güncel hali + yeni fig10 (confusion matrix).
   - `ablation_matrix.py`, `ablation_ml_compare.py`, `ablation_ml_compare_multipower.py` artık görselleri doğrudan ilgili `process_N/figures/` klasörüne yazıyor.

## Sonraki adımlar
- Stainless Steel için veri birikince ayrı bir model kurulmalı (malzeme başına ayrı model, ya da malzeme kategorik özellik olarak eklenmeli).
- Yeni gelen her dosyada `Material` sütunu satır satır kontrol edilmeli — `16072026_metadata.xlsx` örneğinde olduğu gibi tek dosya birden fazla malzeme içerebiliyor.
- Rapor/sunum bu turun sonuçlarıyla güncellenmedi — istenirse bir sonraki adımda yapılabilir.
- Bundan sonraki her yeni veri/işlem turu: yeni bir `process_N/figures/` klasörü + `processdiary_N.md` açılarak devam edecek.
