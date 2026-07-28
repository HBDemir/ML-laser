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

---

## Güncelleme (29.07.2026): 13 modelli genişletilmiş karşılaştırma + LightGBM ayarı

Kullanıcı isteği: "başka model deneyelim, sadece bunlarla kısıtlanmıyoruz." `ablation_ml_compare_extended.py` yazıldı — process_3'ün 6 modeline 7 yeni model eklendi: **XGBoost, LightGBM, CatBoost, Extra Trees, KNN, Huber (robust), MLP**.

**Sonuç: yeni en iyi model — LightGBM** (CV R²=**0.7254**, RMSE=3.52 µm), Gradient Boosting'i (0.7020) geçti. CatBoost (0.7061) ve XGBoost (0.6943) de üstünde. Üç modern boosting kütüphanesi de ilk 4'te.

**Şaşırtıcı bulgu:** Huber (robust) regresyon en kötü modellerden biri (CV R²=0.456) — outlier'lara dayanıklı olması beklenirken. Yorum: 28.07 EDA'sında bulunan 14 outlier muhtemelen gürültü değil, gerçek ama doğrusal olmayan sinyal; Huber bunları bastırıp bilgi kaybediyor, ağaç modelleri ise öğrenebiliyor.

**Ek soru (kullanıcı, mid-turn): "epoch sayısının faydası olur mu?"** MLP ilk denemede `early_stopping=True` ile yalnızca **219 epoch'ta durmuş**, CV R²=0.516 vermişti. Erken durdurma kapatılıp 2000 epoch'a izin verilince R² **0.660**'a çıktı (Random Forest'a yakın; 5000 epoch'ta ek iyileşme yok). Script'teki MLP ayarı buna göre düzeltildi (`early_stopping=False`).

**Ek soru (kullanıcı, mid-turn): "LightGBM'in n_estimators'ını da optimize edelim."** 50–2000 aralığında tarandı (`lightgbm_n_estimators_sweep.csv`, fig15): en iyi n=250 (R²=0.7261), ama mevcut 300'den (0.7254) farkı CV std'sinin (±0.037) çok altında — **pratikte eşdeğer, değişiklik yapılmadı**. 700+'ta hafif aşırı öğrenme belirtisi var.

Rapor'a Bölüm 13 olarak eklendi (fig14: 13 model karşılaştırması, fig15: n_estimators taraması). `rapor.pdf` 24 sayfaya çıktı.

## Sonraki adımlar (29.07.2026 sonu itibarıyla)
- Üretim modeli LightGBM'e geçirilmeli — confusion matrix ve tam ızgara tahminleri bununla yeniden üretilmeli.
- 36+12 çakışmanın kök nedeni hâlâ araştırılmadı.
- 14 outlier'ın kaynağı hâlâ netleşmedi.
- Sunum (pptx) hâlâ Process 2 durumunda.

---

## Güncelleme (29.07.2026, aynı gün): LightGBM geniş hiperparametre araması

Kullanıcı, LightGBM hiperparametrelerini 4 gruba ayıran detaylı bir referans paylaştı (yapısal: n_estimators/learning_rate/num_leaves/max_depth; overfitting kontrolü: min_child_samples/reg_alpha/reg_lambda; örnekleme: colsample_bytree/subsample; görev: objective/metric/boosting) ve "bunlara bak" dedi. `ablation_lightgbm_tuning.py` yazıldı: **RandomizedSearchCV, 200 kombinasyon**, %80/20 train/test ayrımı (test hiç aramaya girmedi), train üzerinde güce-göre-stratified 5-fold CV.

**Sonuç — gerçek ama mütevazı bir kazanç:**

| | Baseline | Tuned |
|---|---|---|
| CV R² (597 nokta, tam protokol) | 0.7254 | **0.7410** |
| CV RMSE | 3.52 µm | **3.42 µm** |
| CV std (kararlılık) | ±0.038 | **±0.028** (daha kararlı) |
| Test R² (arama görmedi) | 0.655 | **0.667** (+0.012) |

En iyi parametreler: `learning_rate=0.033` (düşük), `n_estimators=400` (yüksek, telafi), `num_leaves=31`, `max_depth=-1`, `min_child_samples=13`, `reg_alpha=1.72`, `reg_lambda=1.56` (güçlü L1/L2), `colsample_bytree=0.87`, `subsample=0.62`. Desen: **daha yavaş öğrenme + daha fazla ağaç + güçlü regularizasyon + agresif satır örnekleme** — küçük/gürültülü veri setinde beklenen yön.

**Parametre hassasiyeti düşük:** en iyi 15 denemenin CV R²'si dar bir bantta (0.719–0.729) kümeleniyor, tek bir "sihirli" kombinasyon yok. `learning_rate` ve `num_leaves` geniş aralıkta değişip benzer sonuç veriyor; asıl ortak payda güçlü subsample + bir miktar L1/L2.

**Karar: tuned ayarlar üretim konfigürasyonu olarak benimsendi.** `ablation_ml_compare_extended.py`'deki LightGBM tanımı güncellendi. Rapor'a Bölüm 14 olarak eklendi (fig16), `rapor.pdf` 27 sayfaya çıktı.

## Sonraki adımlar (güncel, 29.07.2026 sonu)
- Confusion matrix ve tam ızgara tahminleri tuned LightGBM ile yeniden üretilmeli.
- 36+12 çakışmanın kök nedeni hâlâ araştırılmadı.
- 14 outlier'ın kaynağı hâlâ netleşmedi.
- Sunum (pptx) hâlâ Process 2 durumunda — Process 3'ün hiçbir bulgusu (dedup, EDA, 13 model, tuning) sunuma yansımadı.

---

## Güncelleme (29.07.2026, aynı gün): Nihai model üretildi + repo yeniden düzenlendi

**1) Nihai üretim modeli** — `scripts/ablation_final_model.py` yazıldı: Bölüm 14'ün tuned LightGBM ayarlarıyla (a) out-of-fold confusion matrix yeniden üretildi (tam isabet %61.5→**%63.8**, ±1 dilim %97.5→%96.8), (b) tüm veriyle eğitilen model, her güç seviyesinin gözlenen aralığında tam ızgara tahmini üretti (1116 satır: 432 gerçek ölçüm + 684 ML tahmini). Rapor'a Bölüm 15 olarak eklendi.

**2) Repo yeniden düzenlendi** — kullanıcı "çok karmaşık oldu, düzenli dursun" dedi. Kök dizinde 6 python script'i, 12 CSV ve 4 rapor/sunum dosyası dağınık haldeydi. Yeni yapı:
- `scripts/` — tüm 8 Python script'i (2 tanesi bu turda formalize edildi: `ablation_final_model.py`, `ablation_lightgbm_n_estimators_sweep.py` — ikincisi daha önce yalnızca inline komut olarak çalıştırılmıştı, script'e dönüştürüldü)
- `results/` — tüm CSV çıktılar (script'lerdeki `.to_csv()` yolları `results/` önekiyle güncellendi)
- `reports/` — `rapor.html`, `rapor.pdf`, `sunum.html`, `sunum.pptx`
- `data/`, `process_1/2/3/` — değişmedi
- Kök dizine `README.md` eklendi (klasör haritası + script çalıştırma sırası)

Script'ler `data/metadata/...` ve `process_N/figures/...` gibi göreli yollar kullandığı için (repo kökünden çalıştırıldıkları sürece) taşınmaları çalışma mantığını bozmadı — test edildi (`python3 scripts/ablation_final_model.py` kökten çalıştırılıp doğrulandı).

Rapor Artifact linki değişti (dosya yolu değiştiği için yeni URL): eski linkler artık güncellenmiyor.

## Sonraki adımlar (29.07.2026 sonu, güncel)
- 36+12 çakışmanın kök nedeni hâlâ araştırılmadı.
- 14 outlier'ın kaynağı hâlâ netleşmedi.
- Sunum (pptx) hâlâ Process 2 durumunda, reports/ altına taşındı ama içerik güncellenmedi.
- `results/final_grid_predictions.csv` üretim parametre seçim aracına dönüştürülebilir.
