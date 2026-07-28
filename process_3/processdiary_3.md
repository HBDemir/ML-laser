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

---

## Güncelleme (aynı gün, 28.07.2026): "Eski veri kazanır" kararı

Kullanıcı talimatı: çakışan noktalarda **eski ölçüm (11.06.2025) kullanılsın, yeni (06.08.2025) atılsın**. `ablation_ml_compare_multipower.py`'ye uygulandı:

- Ham veri artık `sample_date` + `sample_no` da dahil edilerek yükleniyor.
- `METADATA_FILES` listesindeki sıraya göre (eski dosyalar önce) `drop_duplicates(keep="first")` ile aynı (malzeme, güç, hız, pass, örnek tarihi, örnek no) anahtarına sahip tekrarlar eleniyor.
- Beklenmedik ek bulgu: aynı çakışma deseni **Stainless Steel** verisinde de var — `16072026_metadata.xlsx` ve `21072026_metadata.xlsx` arasında 12 satır çakışıyor. Aynı kuralla (eski/ilk dosya kazanır) çözüldü.
- Toplam **49 satır** elendi (37 Silicon Wafer + 12 Stainless Steel — ilk analizdeki "36" sayısı yalnızca Silicon Wafer'ı kapsıyordu, tam ham veri setinde 37'ydi).

**Güncel sonuçlar (dedup sonrası):**

| Metrik | Dedup öncesi (ortalama) | Dedup sonrası (eski kazanır) |
|---|---|---|
| Silicon Wafer ham ölçüm | 690 | 697 → 653 (Stainless Steel 44 ayrı) |
| Tekil kombinasyon | 597 | 597 |
| Gradient Boosting CV R² | 0.6929 | **0.7020** |
| Gradient Boosting CV RMSE | 3.68 µm | **3.66 µm** |
| Confusion matrix tam isabet | %61.8 | **%61.5** |
| Confusion matrix ±1 dilim | %97.0 | **%97.5** |

Sonuç: dedup, ortalama-alma yaklaşımına göre hafif iyileşme getirdi ama 0.778'e (06082025 eklenmeden önceki değer) geri dönmedi — çünkü 1.85 W'a giren ~86 gerçekten yeni (çakışmayan) düşük-hız noktası hâlâ modelde ve bu bölge zaten gürültülü. Yani kalan düşüş artık veri kalitesi sorunu değil, meşru yeni veri.

Rapor Bölüm 11 bu kararla ve güncel sayılarla güncellendi (`rapor.pdf` yeniden üretildi).

## Sonraki adımlar (güncel)
- 36+12 çakışmanın kök nedeni hâlâ araştırılmadı — "eski kazanır" kuralı geçici, kanıta dayalı bir düzeltmeyle değişebilir.
- 1.60 W için hâlâ 500 mm/s altında veri yok.
- Sunum (pptx) bu turun sonuçlarıyla henüz güncellenmedi.

---

## Güncelleme (aynı gün, 28.07.2026): EDA genişletmesi — outlier analizi + log-dönüşüm testi

Kullanıcı genel bir "gürültülü veri nasıl ele alınır" kontrol listesi paylaştı; projeye uygulanabilir olanlar değerlendirildi. Çoğu zaten pipeline'da vardı (scaling, log(hız) özelliği, Ridge, stratified CV, ağaç tabanlı modeller zaten en iyi çıkıyor). İki eksik analiz `ablation_eda_noise_analysis.py` ile eklendi:

**1) Z-score/boxplot outlier tespiti** (her güç×pass grubunda ayrı ayrı, |z|>2.5 eşiği):
- 597 noktadan **14'ü (%2.3) outlier**.
- Bunların **%86'sı (12/14) ≤500 mm/s'de** — "düşük hız bölgesi gürültülü" hipotezini ilk kez sayısal olarak doğruladı.
- En büyük outlier: 1.85 W, 10 mm/s, pass=5, derinlik=33.6 µm (z=+4.15).
- Çıktı: `outliers_zscore.csv`, `process_3/figures/fig12_outlier_boxplot.png`.
- Noktalar **silinmedi**, yalnızca işaretlendi — kaynağı belirsiz.

**2) Log-dönüşümlü hedef testi** (`depth_um` yerine `log(depth_um)`, tahminler µm ölçeğine geri dönüştürülüp karşılaştırıldı):
- **Sonuç: log-dönüşüm önerilmiyor.** Tüm modellerde ham hedef daha iyi.
- En iyi modelde (Gradient Boosting) fark küçük ama tutarlı (CV R² 0.702 → 0.683, −0.019).
- Doğrusal Regresyon'da çarpıcı bozulma: CV R² 0.486 → **−0.196** (log-dönüşümde negatif R²).
- Çıktı: `log_target_comparison.csv`, `process_3/figures/fig13_log_target_comparison.png`.
- **Karar: mevcut pipeline (ham `depth_um` hedefi) değiştirilmedi.**

Rapor'a Bölüm 12 olarak eklendi (Bölüm 11 ve öncesi değişmedi), `rapor.pdf` yeniden üretildi.

## Sonraki adımlar (28.07.2026 sonu itibarıyla)
- 36+12 çakışmanın kök nedeni araştırılmalı.
- 14 outlier'ın gerçek ölçüm hatası mı gerçek fiziksel varyasyon mu olduğu netleşmeli.
- 1.60 W için 500 mm/s altında veri yok.
- Sunum (pptx) hâlâ Process 2 durumunda, Process 3 ile güncellenmedi.
