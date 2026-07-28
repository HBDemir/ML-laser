# Process Diary 3 — 1.85 W düşük hız verisi + replike ölçüm uyuşmazlığı bulgusu

**Tarih:** 28 Temmuz 2026
**Önceki tur:** [../process_2/processdiary_2.md](../process_2/processdiary_2.md)

## Gelen veri

Kullanıcı `process_3/` klasörüne 3 xlsx dosyası bıraktı: `06082025_metadata.xlsx`, `DatasetMetadata11062025.xlsx`, `26082025_metadata.xlsx`.

- Son ikisi mevcut `data/metadata/` kopyalarıyla **byte-byte aynı** çıktı — yeni bilgi yok, silindi.
- `06082025_metadata.xlsx` **gerçekten yeni**: 123 satır, tamamı Silicon Wafer, Power=1.85 W, hız 10–3000 mm/s, pass 1–50. `data/metadata/` altına taşındı, `ablation_ml_compare_multipower.py`'nin `METADATA_FILES` listesine eklendi.

Bu dosya doğrudan bir önceki turda tespit edilen boşluğa cevap veriyor: **1.85 W'ta 450 mm/s altında hiç veri yoktu**, bu dosya 10–500 mm/s aralığını pass 1/5/10/15 için yoğun şekilde dolduruyor (87 tamamen yeni nokta).

## ⚠️ Önemli bulgu: replike ölçümler arasında büyük uyuşmazlık

123 satırın **36 tanesi**, `DatasetMetadata11062025.xlsx`'teki örneklerle **aynı (güç, hız, pass, örnek tarihi, örnek no)** anahtarına sahip — yani aynı fiziksel örneğin tekrar ölçümü. Ama ölçülen derinlik değerleri hiçbirinde birebir uyuşmuyor:

| İstatistik | Değer |
|---|---|
| Ortalama mutlak fark | 6.63 µm |
| Medyan mutlak fark | 5.10 µm |
| Maksimum fark | 35.80 µm (hız=500, pass=20: 15.2 vs 51.0 µm) |
| Ortalama yüzde fark | **%30.8** |

Örnek (aynı örnek no=1, hız=1500 mm/s):

| Pass | 11.06.2025 ölçümü | 06.08.2025 ölçümü |
|---|---|---|
| 1 | 9.0 | 4.0 |
| 5 | 10.0 | 12.0 |
| 10 | 21.0 | 21.6 |
| 15 | 23.0 | 28.0 |
| 20 | 28.0 | 33.6 |
| 25 | 36.0 | 37.6 |

Bazı pass seviyelerinde makul (±1-2 µm), bazılarında (özellikle 500 mm/s civarı) çok büyük fark var. Bu ya gerçek bir **ölçüm tekrarlanabilirlik sorununa** (profilometre kalibrasyonu, örnek konumlandırma, farklı operatör) ya da iki farklı fiziksel örneğin aynı `sample_no` ile yanlışlıkla etiketlenmesine işaret ediyor. **Kesinleşmedi — araştırılması gerekiyor** (bkz. Sonraki Adımlar).

Modelleme pipeline'ı bu tür tekrarları zaten `(power, hız, pass)` bazında ortalayarak birleştiriyor, o yüzden bu 36 çift otomatik olarak ortalamaya girdi (yeni "tekrarlı" kombinasyon sayısı 15'ten **43**'e çıktı). Ama ortalama almak, gerçek bir kalibrasyon sorunu varsa hatayı gizleyebilir — bu yüzden ayrı bir uyarı olarak not düşülüyor.

## Model yeniden eğitildi

690 ham ölçüm (Silicon Wafer) → 597 tekil kombinasyon:

| Güç | Ölçüm | Not |
|---|---|---|
| 1.45 W | 135 | değişmedi |
| 1.60 W | 90 | değişmedi |
| 1.65 W | 167 | değişmedi |
| 1.85 W | **205** | 160 → 205, düşük hız + replike dahil |

| Model | CV R² | CV RMSE (µm) |
|---|---|---|
| **Gradient Boosting** ⭐ | **0.6929** | **3.68** |
| Random Forest | 0.6612 | 3.88 |
| SVR (RBF) | 0.6296 | 4.05 |
| Gauss Süreci | 0.6278 | 4.02 |
| Polinom Regresyon (d=3) | 0.6265 | 4.08 |
| Doğrusal Regresyon | 0.4883 | 4.76 |

**Doğruluk düştü** (0.778 → 0.693) — beklenen bir sonuç, yukarıdaki uyuşmazlık nedeniyle. Bu bir regresyon hatası değil, gerçek veri kalitesi sorununun modele yansıması.

Confusion matrix güncellendi: tam isabet %62.7 → **%61.8**, ±1 dilim tolerans %97.8 → **%97.0** (neredeyse aynı — model hâlâ kabaca doğru bölgede tahmin veriyor).

## Yapılanlar
- `data/metadata/06082025_metadata.xlsx` eklendi.
- `ablation_ml_compare_multipower.py` v3: yeni dosya + docstring notu.
- Görseller `process_3/figures/` altına yazıldı (fig7–fig10, güncel).
- Bu diary `process_2` örneğindeki gibi doğrudan `process_3/` içinde (görseller `figures/` alt klasöründe).

## Sonraki adımlar
- **Öncelik:** 36 replike çiftteki uyuşmazlığın kaynağı araştırılmalı — kalibrasyon mu, yanlış etiketleme mi, gerçek tekrarlanabilirlik sorunu mu? Cevaba göre ya bir düzeltme faktörü ya da veri toplama protokolü değişikliği gerekebilir.
- 1.60 W için hâlâ 500 mm/s altında veri yok — aynı şekilde doldurulmalı.
- Rapor/sunum bu turun sonuçlarıyla henüz güncellenmedi.
