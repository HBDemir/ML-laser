# Process Diary 4 — Silicon→Steel NN tabanlı transfer learning (ÖN-KAYIT)

**Tarih:** 3 Ekim 2026
**Önceki tur:** [../process_3/processdiary_3.md](../process_3/processdiary_3.md)

**NOT:** Bu bölüm bir **ön-kayıttır (pre-registration)**. Aşağıdaki kıyaslama
noktaları, karar kuralları (K1–K4) ve config değerleri, Aşama A (TabPFN) veya
Aşama B (multi-task NN) hiçbir sonuç ÜRETMEDEN ÖNCE yazıldı. Hiperparametre/eşik
sızıntısını önlemek için bilinçli bir karar: bu dosyadaki hiçbir sayı/eşik,
sonraki turlarda (Aşama A/B sonuçları görüldükten sonra) DEĞİŞTİRİLMEYECEK.

## Planın özeti

process_3'teki iş (tuned LightGBM, Silicon Wafer ablasyon derinliği modeli +
Silicon→Steel LightGBM transfer denemesi) tamamlandı. Yeni hedef: **NN tabanlı
Silicon→Steel transfer learning**. Plan 4 aşamalı:

- **Aşama 0 (bu tur — tamamlandı):** Hazırlık ve altyapı — ortam tespiti, TabPFN
  kurulumu, ortak kod modülü (`scripts/transfer_common.py`), split dondurma,
  mevcut LightGBM sonuçlarının doğrulanması.
- **Aşama A (sonraki tur):** TabPFN ile Silicon CV ve Steel transfer denemesi.
- **Aşama B (sonraki tur):** Multi-task NN ile Silicon+Steel ortak eğitim
  (λ-ağırlıklı kayıp, bkz. aşağıdaki sabit config).
- **Aşama C (sonraki tur):** Nihai karar — K1–K4 kurallarına göre hangi
  yaklaşımın (LightGBM / TabPFN / multi-task NN) üretime gideceği.

## Mevcut kıyaslama noktaları (LightGBM — process_3)

**Metrik tanımı uyarısı:** iki farklı R² tanımı var ve karıştırılmamalı —
"fold-ortalama" (her fold için ayrı r2_score, sonra `np.mean`) ile "pooled"
(tüm fold'ların OOF tahminleri tek dizide birleştirilip TEK SEFER r2_score)
genelde FARKLI sayı verir. Aşağıdaki tabloda her satırın hangi tanımla
üretildiği açıkça belirtiliyor (bkz. `scripts/transfer_common.py` —
`metrics()` = pooled, `metrics_per_fold()` = fold-ortalama).

| Kıyaslama | Değer | R² tanımı | Kaynak |
|---|---|---|---|
| Silicon CV R² (ham) | **0.7413** | fold-ortalama (`np.mean(cv_r2)`) | `results/tolerance_accuracy_final.csv`, `ablation_final_model.py` |
| Silicon CV R² (tolerans-düzeltilmiş) | **0.8164** | pooled (tüm OOF tahmin bir arada) | `results/tolerance_accuracy_final.csv` |
| Steel zero-shot R² (yalnız Silicon modeli, Steel'e hiç dokunmadan) | **-0.2173** | pooled (44 nokta tek seferde) | `results/steel_transfer_comparison.csv` |
| Steel steel-only R² (sıfırdan, küçük veri) | **0.807** | pooled (5-fold OOF, tüm 44 nokta tek seferde) | `results/steel_transfer_comparison.csv`, `ablation_steel_transfer.py` |
| Steel steel-only tolerans-düzeltilmiş R² | **0.8217** (rapor: 0.822) | pooled | `results/steel_transfer_comparison.csv` — **K3 eşiği (0.822) buradan geliyor** |
| Steel transfer R² (Silicon→Steel, continued boosting) | **0.802** | pooled | `results/steel_transfer_comparison.csv`, `ablation_steel_transfer.py` |

## Karar kuralları (K1–K4)

- **K1:** TabPFN Silicon CV R² ≥ 0.70 ise Steel transferine geçilir, değilse
  doğrudan multi-task NN'e (Aşama B) geçilir. Bu eşik Silicon CV R²=0.7413
  **fold-ortalama** tanımıyla kıyaslanır (bkz. `metrics_per_fold()`) — pooled
  R² ile DEĞİL, çünkü benchmark'ın kendisi fold-ortalama ile üretildi.
- **K2:** TabPFN Steel'de (tam veri R²≥0.807 VEYA n=8/16'da LightGBM transfer'i
  p<0.05 ile geçerse) "aday" sayılır; sonuç ne olursa olsun B'ye geçilir.
  0.807 **pooled** R² tanımıyla kıyaslanır (bkz. yukarıdaki tablo).
- **K3:** Multi-task NN, (tam veri CV R²≥0.807 ve tolerans-düzeltilmiş R²≥0.822)
  VEYA (az-örnek n∈{6,8,12,16}'da LightGBM transfer'i çoğunlukla anlamlı
  geçerse) başarılı sayılır. **0.822 eşiğinin kaynağı: Steel steel-only
  tolerans-düzeltilmiş R²=0.8217** (`results/steel_transfer_comparison.csv`,
  B satırı) — Silicon'un tolerans-düzeltilmiş R²'si (0.8164) ile
  KARIŞTIRILMAMALI, ikisi ayrı malzeme/ayrı sayı. Her ikisi de pooled tanımla.
- **K4:** Az-örnek performansı önce değerlendirilir (eşitlikte tam-veri RMSE,
  sonra basitlik karar verir).

## Sabit config ön-kaydı (multi-task NN — Aşama B)

- λ = 4 (Steel kayıp ağırlığı)
- Gövde: 64-64, SiLU aktivasyon
- Dropout: 0.3
- Weight decay: 0.05
- Optimizer: AdamW, lr=1e-3
- Epoch: 1500 sabit (early-stopping YOK)
- Ensemble: 10 seed

## Aşama 0'da yapılanlar

- `scripts/transfer_common.py`: ortak modül — veri yükleme/dedup (`load_raw_all`,
  `build_df`), özellik mantığı (`make_features`), Steel stratifikasyon etiketleri
  (`pass_labels_steel_fewshot` — 4 katmanlı; `pass_labels_steel_plain`),
  `MEASUREMENT_TOLERANCE_UM`, iki AYRI R² tanımı — `metrics()` (pooled: tüm OOF
  tahmin tek dizi, tek r2_score) ve `metrics_per_fold()` (fold-ortalama: her
  fold ayrı r2_score, sonra ortalama — bkz. yukarıdaki "Metrik tanımı uyarısı"),
  `SILICON_PARAMS`/`FIXED_PARAMS`/`STEEL_FULL_CV_PARAMS`/`SILICON_TUNED_PARAMS`
  ve ilgili sabitler. Import sırasında yan etki YOK (sadece fonksiyon/sabit
  tanımlıyor).
- `scripts/freeze_transfer_splits.py`: üç split dosyasını üretti:
  - `results/transfer_splits_silicon.csv` (597 satır, 5-fold, power-stratified)
  - `results/transfer_splits_steel_full.csv` (44 satır, 5-fold, pass_count-stratified)
  - `results/transfer_splits_steel_fewshot.csv` (28.600 satır — 13 n × 50 tekrar ×
    44 nokta, uzun format n/rep/point_index/split)
- `scripts/verify_transfer_splits.py`: dondurulmuş split'lerin ÜÇÜNÜ de doğruladı:
  1) fewshot n-sweep + öğrenme eğrisi → `results/steel_transfer_sample_size_random.csv`
     / `results/steel_transfer_learning_curve.csv` ile (yuvarlanmamış referans,
     kriter <1e-6) — **156 satırın 78+72'si <1e-6 farkla eşleşti** (gerçekleşen
     maks. fark ~1.8e-15).
  2) Silicon CV (fold-ortalama) → `results/tolerance_accuracy_final.csv` ile
     (round(4)/round(3) referans çözünürlüğü) — r2 farkı 5.0e-5, rmse farkı
     3.4e-4, ikisi de referansın kendi yuvarlama payı içinde.
  3) Steel tam-veri CV (pooled, steel-only+transfer) → `results/
     steel_transfer_comparison.csv` ile (aynı round çözünürlüğü) — en büyük
     fark 2.6e-4 (rmse), aynı şekilde referansın yuvarlama payı içinde.
  **Sonuç: 156 satırın hepsi kendi toleransı içinde eşleşti — DOĞRULAMA
  BAŞARILI** (script `sys.exit(1)` ile başarısızlığı net şekilde işaretler,
  bu çalıştırmada exit code 0 döndü). Detay: `results/transfer_splits_verification.csv`.
- Ortam tespiti: ana ortamda (`/opt/homebrew/opt/python@3.14/bin/python3.14`,
  Python 3.14.5) `lightgbm` 4.7.0 zaten kurulu.
- TabPFN: ana Python 3.14 ortamıyla değil, ayrı `.venv-tabpfn` (Python 3.12.7,
  `/Library/Frameworks/Python.framework/Versions/3.12`) içine kuruldu;
  `import tabpfn` (**paket sürümü 9.1.0**) ve `from tabpfn import TabPFNRegressor`
  ağırlık indirmeden doğrulandı. Aşama A'da bu venv kullanılmalı:
  `.venv-tabpfn/bin/python scripts/<aşama_a_scripti>.py`.
  **Sürüm netliği (düzeltme — bkz. Aşama A reviewer notu):** bu paketin
  varsayılan MODEL sürümü "TabPFN v2" DEĞİL, **V3.5**'tir
  (`tabpfn/settings.py`: `TabPFNSettings.model_version` alanının varsayılanı
  `ModelVersion.V3_5`; indirilen ağırlık HuggingFace'te `Prior-Labs/tabpfn_3_5`,
  lisans sürümü `tabpfn-3-5-license-v1.0` — Aşama A'da gözlenen gerçek değerler).
  Aşama A'daki tüm TabPFN çalıştırmaları bu varsayılan (V3.5) ile yapıldı,
  hiçbir model-sürümü seçimi/zorlaması YAPILMADI.

## Aşama A sonuçları (TabPFN) — bu tur, TAMAMLANDI

Bu bölüm bir SONUÇ kaydıdır (ön-kayıt DEĞİL) — K1-K4 kuralları ve eşikleri
(yukarıdaki bölüm) hiç değiştirilmedi; burada sadece o kurallara göre üretilen
sayılar ve verilen kararlar raporlanıyor. **Kullanılan model:** TabPFN paketi
9.1.0, varsayılan model sürümü **V3.5** (bkz. yukarıdaki "Sürüm netliği" notu
— "TabPFN v2" DEĞİL). Tüm TabPFN çalıştırmaları
`.venv-tabpfn/bin/python`, `TABPFN_TOKEN` (repo kökünde gitignore'lu
`.tabpfn_token`'dan) ve `SSL_CERT_FILE=.venv-tabpfn/.../certifi/cacert.pem`
ile yapıldı (bu Python.framework kurulumunun urllib'i sistem CA bundle'ını
bulamaması nedeniyle gerekti).

### A1 — Silicon CV (`scripts/transfer_tabpfn_silicon.py`)

Dondurulmuş `transfer_splits_silicon.csv` fold'larıyla, varsayılan
`TabPFNRegressor(random_state=42)` (hiçbir hiperparametre araması yok),
fold-ortalama metrik (`metrics_per_fold()` — K1'in referans tanımı):

| | TabPFN | LightGBM referansı | Fark |
|---|---|---|---|
| CV R² (fold-ortalama) | **0.7806 ± 0.0475** | 0.7413 | **+0.0393** |
| CV RMSE (µm) | **3.132 ± 0.337** | 3.416 | **-0.284** |

Fold bazında R²: 0.6915 / 0.7714 / 0.8205 / 0.8113 / 0.8080.
Çıktı: `results/tabpfn_silicon_cv.csv`, `results/tabpfn_silicon_predictions.csv`.

**K1 kararı: GEÇTİ** (0.7806 ≥ 0.70 eşiği) → Steel transferine (A2) geçildi.

### A2.1 — Steel tam veri, 3 varyant (`scripts/transfer_tabpfn_steel.py --phase full`)

5-fold CV (`transfer_splits_steel_full.csv`), pooled metrik (`metrics()` —
K2'nin "tam veri" referans tanımı):

| Yaklaşım | TabPFN R² | TabPFN RMSE (µm) | LightGBM referansı |
|---|---|---|---|
| A) Zero-shot (yalnız Silicon context) | -0.206 | 31.63 | R²=-0.217, RMSE=31.78 |
| B) Steel-only (yalnız Steel context) | **0.789** | 13.23 | R²=0.807, RMSE=12.66 |
| C) Joint (Silicon+Steel context + `is_steel`) | 0.768 | 13.88 | R²=0.802 (transfer), RMSE=12.82 |

Gözlem: TabPFN'de Joint, Steel-only'den daha kötü (0.768<0.789) — Silicon
context'i tam-veri rejiminde TabPFN'e fayda sağlamıyor (LightGBM'de de
transfer steel-only'den biraz düşük, ama farkı daha küçük: 0.802 vs 0.807).
Çıktı: `results/tabpfn_steel_transfer.csv`, `results/tabpfn_steel_transfer_predictions.csv`.

**K2'nin "tam veri R²≥0.807" kolu: GEÇMEDİ** (TabPFN steel-only=0.789<0.807).

### A2.2 — Süre tahmini ve GERÇEKLEŞEN süre (önemli sapma — şeffaflik notu)

n=40/n=4, rep=0-2, steel-only+joint (12 ölçüm) üzerinden extrapolasyon:
**tahmini ~2532s (~42.2 dakika)** — kullanıcı tarafından onaylandı (tekrar
sayısını azaltma teklifi reddedildi, istatistiksel kıyas gücü korunsun diye).

**Gerçekleşen tam az-örnek taraması (A2.3) süresi: 14.617s (~4 saat 3 dakika)
— tahminin ~6 katı.** Fold/n bazında büyük bir düzensizlik var: n=14/16/6/4
gibi değerler tahminle uyumlu (300-500s/n), ama **n=12: 9600s (~2.6 saat)** ve
**n=10: 1856s (~31 dakika)** anormal şekilde yavaş. Olası neden: MPS
(Apple GPU) backend'inde uzun süreli (saatlerce) art arda çağrımda termal
throttling, macOS güç yönetimi veya arka plan sistem yükü — kesin kök neden
bu turda araştırılmadı (sonuçların kendisi tutarlı/mantıklı bir eğri
izliyor — bkz. A2.3 — bu nedenle sayıların GEÇERLİ olduğunu, sadece SÜRENİN
anormal olduğunu düşünüyoruz). **Not: bir sonraki TabPFN çalıştırmasında bu
göz önünde bulundurulmalı** — süre tahminleri bu ortamda güvenilir değil.

### A2.3 — Tam az-örnek taraması (13 n × 50 tekrar, steel-only + joint)

LightGBM'in HAM (rep-bazlı, ortalanmamış) transfer R²/RMSE'siyle eşleştirilmiş
(aynı dondurulmuş split → aynı rep) iki anlamlılık testi hesaplandı
(`scripts/replay_lightgbm_fewshot.py` ile üretilen `results/
lightgbm_fewshot_raw.csv` — orijinal `ablation_steel_transfer_sample_size.py`
sonucuyla <1e-6 (gerçekte ~7e-15) farkla doğrulandı):

- **BİRİNCİL/resmi test — RMSE + eşleştirilmiş t-testi** (`scipy.stats.
  ttest_rel`): kaynak script `ablation_steel_transfer_sample_size.py`
  (satır ~179) steel-only/transfer anlamlılığını TAM OLARAK bu yöntemle
  (RMSE + paired t-test) hesaplıyordu — K2 kararı metodolojik tutarlılık
  için BU teste dayanıyor.
- **İkincil/ek bilgi — R² + Wilcoxon signed-rank testi:** ilk analiz
  turunda kullanılan, dağılım-bağımsız bir çapraz kontrol; K2 kararına
  dayanak değil, sadece karşılaştırma için gösteriliyor.
- Her iki testte "TabPFN daha iyi mi" yönü, ORTALAMA fark değil
  eşleştirilmiş farkların MEDYANI ile belirlendi (rank-tabanlı testlerle
  tutarlılık için).

| n | TabPFN-joint RMSE (µm) | LightGBM-transfer RMSE (µm) | **RMSE-ttest p (birincil)** | kazanma oranı | Anlamlı üstünlük? | R²-Wilcoxon p (ikincil) |
|---|---|---|---|---|---|---|
| 40 | 13.36 | 11.30 | 0.0087 | 0.34 | Hayır (LightGBM yönünde) | 0.0076 |
| 36 | 13.96 | 12.60 | 0.0459 | 0.30 | Hayır (LightGBM yönünde) | 0.0337 |
| 32 | 12.37 | 11.89 | 0.404 | 0.34 | Hayır | 0.194 |
| 28 | 13.87 | 13.53 | 0.455 | 0.38 | Hayır | 0.357 |
| 24 | 15.13 | 14.16 | 0.0455 | 0.34 | Hayır (LightGBM yönünde) | 0.0381 |
| 20 | 14.23 | 14.34 | 0.833 | 0.50 | Hayır | 0.878 |
| 16 | 15.83 | 16.19 | 0.581 | 0.46 | **Hayır — K2 kontrol noktası** | 1.000 |
| 14 | 18.28 | 17.70 | 0.371 | 0.42 | Hayır | 0.305 |
| 12 | 17.64 | 16.89 | 0.374 | 0.32 | Hayır | 0.253 |
| 10 | 17.22 | 20.83 | **4.6e-5** | **0.68** | **EVET — TabPFN-joint üstün** | 3.3e-5 |
| 8 | 16.96 | 18.38 | 0.104 | 0.54 | **Hayır — K2 kontrol noktası** (sınıra yakın, yön TabPFN'den yana) | 0.097 |
| 6 | 21.17 | 23.16 | **1.4e-4** | **0.78** | **EVET — TabPFN-joint üstün** | 5.1e-5 |
| 4 | 20.59 | 31.31 | **2.8e-38** | **1.00** | **EVET — TabPFN-joint üstün** | 1.8e-15 |

(R² değerleri — aynı veriden, bilgi amaçlı: TabPFN-joint/TabPFN-steelonly/
LightGBM-transfer sırasıyla n=40'ta 0.647/0.728/0.735 ... n=4'te
0.473/0.045/-0.209; tam tablo `results/tabpfn_steel_fewshot.csv`'de.)

Çıktılar: `results/tabpfn_steel_fewshot_raw_tabpfn.csv` (TabPFN n-bazlı ham özet),
`results/tabpfn_predictions.csv` (16.100 satır, **tekrarlı holdout tahminleri**
— 13 n × 50 rastgele tekrar × test noktaları; gerçek bir cross-validation
OOF'u değil, çünkü aynı nokta farklı (n,rep) kombinasyonlarında birden fazla
kez test setine düşebiliyor),
`results/lightgbm_fewshot_raw.csv` (LightGBM ham rep-bazlı, 650 satır),
`results/tabpfn_steel_fewshot.csv` (nihai n-bazlı özet — hem birincil hem
ikincil test sonuçları ayrı kolonlarda).

**K2'nin "n=8/16'da LightGBM transfer'i p<0.05 ile geçme" kolu, PRE-KAYITLI
kontrol noktalarında (n=8, n=16): GEÇMEDİ** — BİRİNCİL test (RMSE-ttest):
n=8 p=0.104, n=16 p=0.581; İKİNCİL test (R²-Wilcoxon): n=8 p=0.097, n=16
p=1.000 — iki test de AYNI kararı veriyor.

**Ek gözlem (K2'yi DEĞİŞTİRMEZ, sadece bilgi amaçlı):** pre-kayıtlı n=8/16
dışında, n=4/6/10'da TabPFN-joint LightGBM-transfer'i İSTATİSTİKSEL OLARAK
ANLAMLI ve BÜYÜK farkla geçiyor (BİRİNCİL test p≤4.6e-5, kazanma oranı
0.68-1.00; İKİNCİL test de aynı yönde ve aynı 3 n'de anlamlı) — çok
az-örnek rejiminde (n≤10) Silicon context'inin TabPFN için gerçek bir transfer
faydası olduğu görülüyor. n=8'de de yön TabPFN'den yana ama anlamlılık eşiğine
ulaşmıyor (p=0.104/0.097). n≥20'de ise TabPFN-joint hiçbir n'de LightGBM-transfer'i
geçemiyor; n=24/36/40'ta LightGBM her iki testte de anlamlı şekilde önde.

### A2.3'e ek — Tolerans-düzeltilmiş (±0.8µm) K2 kontrolü

A1 ve A2.1'de tolerans-düzeltilmiş metrikler (`adj_r2`/`adj_rmse`/
`tol_accuracy`, ölçüm toleransı ±0.8µm) kullanılmıştı, ama A2.3'ün ilk
sürümü K2'yi yalnızca HAM R²/RMSE ile değerlendirmişti — bu eksiklik
kullanıcı tarafından fark edildi ve tamamlandı. `scripts/
replay_lightgbm_fewshot.py` nokta-bazlı ham tahminleri de kaydedecek şekilde
güncellenip tekrar çalıştırıldı (`results/lightgbm_fewshot_raw_predictions.csv`
— 16.100 satır; LightGBM, TabPFN değil, tekrar çalıştırma saniyeler sürdü).
`scripts/analyze_tabpfn_steel_fewshot.py`, `transfer_common.metrics()`
(tolerance=0.8) ile her (n,rep) için TabPFN-joint ve LightGBM-transfer'in
`adj_rmse`'sini hesaplayıp ÜÇÜNCÜL bir eşleştirilmiş t-testi (ham-RMSE-ttest
ile aynı yöntem, sadece tolerans-düzeltilmiş RMSE üzerinde) ekleyecek şekilde
genişletildi.

**Sonuç: tolerans-düzeltilmiş p-değerleri, ham-RMSE p-değerlerinden PRATİKTE
FARKSIZ — K2 kararını DEĞİŞTİRMEDİ:**

| n | TabPFN-joint adj_RMSE | LightGBM-transfer adj_RMSE | Tolerans-düzeltilmiş RMSE-ttest p | Ham RMSE-ttest p (karşılaştırma) | Anlamlı üstünlük? |
|---|---|---|---|---|---|
| 16 (K2 kontrolü) | 15.32 | 15.69 | 0.570 | 0.581 | Hayır |
| 8 (K2 kontrolü) | 16.43 | 17.83 | 0.109 | 0.104 | Hayır (sınıra yakın, değişmedi) |
| 10 (ek gözlem) | 16.70 | 20.29 | 5.2e-5 | 4.6e-5 | EVET (değişmedi) |
| 6 (ek gözlem) | 20.68 | 22.57 | 2.7e-4 | 1.4e-4 | EVET (değişmedi) |
| 4 (ek gözlem) | 20.07 | 30.83 | 4.8e-38 | 2.8e-38 | EVET (değişmedi) |

Beklenen bir sonuç: Steel'deki tipik hata büyüklükleri (~11-31µm RMSE) ±0.8µm
toleransın çok üzerinde olduğu için, tolerans düzeltmesi her noktadan
yaklaşık sabit bir miktar (~0.5-0.6µm) çıkarıyor ve p-değerlerini/kararları
anlamlı şekilde değiştirmiyor. (Bu durum Silicon'daki tolerans-düzeltmesinin
daha büyük etkisinden FARKLI — Silicon'da ham hatalar küçük olduğu için
tolerans payı orantılı olarak daha fazla fark yaratıyordu, bkz. A1/A2.1'deki
`adj_r2`/R² farkları.)

Çıktılar: `results/lightgbm_fewshot_raw_predictions.csv` (yeni, nokta-bazlı
LightGBM ham tahmin), `results/tabpfn_steel_fewshot.csv` (güncellendi — artık
`adj_rmse_ttest_p`, `adj_rmse_median_diff`, `tabpfn_joint_adj_rmse_mean`,
`lightgbm_transfer_adj_rmse_mean`, `tabpfn_joint_significantly_better_TOLERANCE`
kolonlarını da içeriyor).

### K2 nihai karar

**K2: TabPFN "aday" sayılmıyor** — pre-kayıtlı iki koşuldan hiçbiri
karşılanmadı (tam veri R²=0.789<0.807; BİRİNCİL test [ham RMSE-ttest]: n=8
p=0.104≥0.05, n=16 p=0.581≥0.05 — ikincil R²-Wilcoxon testi [n=8 p=0.097,
n=16 p=1.000] VE üçüncül tolerans-düzeltilmiş RMSE-ttest'i [n=8 p=0.109,
n=16 p=0.570] de AYNI kararı veriyor; üç test hiçbir n'de kararı değiştirmedi).
Plan gereği bu bir gate değil — Aşama B (multi-task NN) sonuç ne olursa olsun
başlatılıyor. Yukarıdaki "ek gözlem" (n≤10'da anlamlı TabPFN üstünlüğü, hem
ham hem tolerans-düzeltilmiş metrikle) Aşama C'deki nihai karar için ek
bağlam olarak not edildi, ama K2'nin resmi sonucunu DEĞİŞTİRMEDİ.

## Aşama B.1 sonuçları (multi-task NN, tam veri) — TAMAMLANDI

Bu bölüm bir SONUÇ kaydıdır (ön-kayıt DEĞİL). K1–K4 eşiklerine ve "Sabit config
ön-kaydı"na dokunulmadı. Aşağıda ayrıca, uygulama sırasında ortaya çıkan
hatalar ve ön-kayıtta olmayan seçimler şeffaflık amacıyla listelenmiştir.

### Yapılanlar

Beş varyant, dondurulmuş fold'larla (Silicon: `transfer_splits_silicon.csv`,
Steel: `transfer_splits_steel_full.csv`), 10 seed ensemble, 5-fold CV:

- **V1** NN Steel-only: yalnız Steel ile eğitim.
- **V2** NN pretrain→fine-tune: Silicon'da ön-eğitim, Steel'de tam fine-tune.
- **V3** Joint (B2-a): Silicon + Steel tek modelde, malzeme embedding'i ile.
- **V4a** Joint + zayıf FT: V3 üzerine head-only fine-tune, lr=1e-4, 200 epoch.
- **V4b** Joint + güçlü FT: aynısı, lr=1e-3, 1500 epoch.

### Sonuç tablosu

Kaynak: `results/mtnn_steel_transfer.csv`. Silicon R² fold-ortalama, Steel R²
pooled; "tol.-düz." ±0.8 µm ölçüm toleransı düzeltmeli R².

| Varyant | Silicon CV R² | Steel CV R² | Steel RMSE (µm) | Steel tol.-düz. R² |
|---|---|---|---|---|
| V1 NN Steel-only | -392.5 (geçersiz, bkz. dipnot) | 0.7223 | 15.18 | 0.7415 |
| V2 NN pretrain→fine-tune | -118.7 (geçersiz, bkz. dipnot) | **0.7645** | **13.98** | **0.7808** |
| V3 Joint (B2-a) | 0.6734 | 0.7487 | 14.44 | 0.7647 |
| V4a Joint + zayıf FT | 0.6742 | 0.7478 | 14.47 | 0.7637 |
| V4b Joint + güçlü FT | 0.6602 | 0.7453 | 14.54 | 0.7613 |
| *Kıyas: LightGBM steel-only* | 0.7413 | 0.807 | 12.66 | 0.8217 |
| *Kıyas: LightGBM transfer* | — | 0.802 | 12.82 | — |
| *Kıyas: TabPFN steel-only* | 0.7806 | 0.789 | 13.23 | — |
| *Kıyas: TabPFN joint* | — | 0.768 | 13.88 | — |

(Kıyas satırlarındaki Silicon R² değerleri LightGBM ve TabPFN'in Silicon-only
CV sonuçlarıdır.)

**Dipnot — V1 ve V2 Silicon R² değerleri tanım gereği geçersizdir**
(CSV'de `silicon_r2_valid=False`). V1 Silicon'u hiç görmedi; Silicon test
noktaları sabit STEEL_ID embedding'i ile sorgulandığı için sayı anlamsız.
V2, Steel'de tam fine-tune sonrası Silicon'u catastrophic forgetting ile
unutuyor. İkisi de ham sayı olarak tabloda duruyor ama hiçbir kıyasta
kullanılmamalı.

### K3 kararı

**K3 (tam veri kolu): KARŞILANMADI.**

- En iyi Steel R² = 0.7645 (V2) < 0.807 eşiği.
- En iyi tolerans-düzeltilmiş R² = 0.7808 (V2) < 0.822 eşiği.

K3'ün az-örnek kolu (n∈{6,8,12,16}) henüz değerlendirilmedi; Aşama B.2'de
(aşağıdaki "Sonraki adım") ele alınacak. Bu bölüm yalnız tam-veri kolunu kapatır.

**Nüans:** V2 en yüksek Steel skorunu veriyor, ama Silicon'u tamamen kaybediyor;
bu, "iki malzemeyi birlikte öğrenen transfer" amacına aykırı. İki malzemeyi
birlikte tutabilen varyantlar arasında en iyisi **V3 Joint** (Steel 0.7487,
Silicon 0.6734). Tam veride hiçbir NN varyantı LightGBM steel-only'yi (0.807)
ya da TabPFN steel-only'yi (0.789) geçemedi.

### Metodolojik düzeltmeler ve şeffaflık notları

**a) λ hatası ve düzeltmesi.** İlk koşuda Joint eğitiminde her mini-batch'e tüm
Steel satırları ekleniyordu. Silicon ~478 satır ve batch 64 olduğundan epoch
başına ~8 adım atılıyor, yani epoch bazında Steel ağırlığı λ=4 yerine ~32
oluyordu. Düzeltme: Steel kayıp terimi epoch başına düşen batch sayısına
bölündü (`λ_adım = λ/n_chunks`); ayrıca Silicon terimi sabit nominal batch'e
normalize edildi (`sum/64`; önceden son 21 satırlık parçadaki noktalar ~3 kat
fazla ağırlık alıyordu). Düzeltme sonrası V3 Joint: Steel 0.7357→0.7487,
Silicon 0.629→0.673.

**b) λ eşdeğerliği tam kurulamadı.** Düzeltme epoch başına Steel ağırlığını 4'e
sabitledi, ancak Silicon ağırlığı 7.45 batch-eşdeğeri olduğundan gerçek
Steel:Silicon oranı ≈0.54; full-batch'teki 4:1 ile aynı değil. Ölçülen
gradyan-norm oranı 1.944 (CSV: `lambda_effective_per_epoch`). Yani "λ=4"
ön-kayıt değerinin full-batch anlamıyla birebir karşılığı elde edilemedi.
**Duyarlılık analizi:** üç farklı λ rejiminde Steel R² 0.722–0.749 aralığında
kaldı, hepsi 0.807 eşiğinin belirgin altında. Negatif bulgu λ seçimine duyarlı
görünmüyor; bu sonucun sağlamlığına işaret ediyor, ama eşdeğerliğin
kurulamadığı gerçeğini ortadan kaldırmıyor.

**c) Sağlık eşiği sonuç görüldükten sonra değiştirildi.** İlk koşuda "Joint'in
Silicon CV R²'si ≥ 0.66 olmalı" sağlık kontrolü konmuştu (eski sklearn MLP
skoruna bakılarak). Joint 0.629 verince koşu durdu. Kontrol deneyi aynı
config'in Silicon-ONLY tavanının zaten 0.6694 olduğunu gösterdi; multi-task
modelden bunun üstünü beklemek mantıksızdı, eşik hatalı kalibre edilmişti.
Eşik 0.619'a (Silicon-only tavanının 0.05 altı) indirildi. Bu bir sağlık
kontrolüydü, K3 başarı kriteri değil; K1–K4 ön-kayıtlı eşiklerine dokunulmadı
ve karar Steel sonuçlarına bakılmadan verildi. Yine de sonuç-bilgili bir
değişiklik olduğu için kayda geçiyor.

**d) Ön-kayıtta olmayan, sonradan doldurulan seçimler.** Ön-kayıt şunları
içeriyordu: λ=4, 64-64 SiLU, dropout 0.3, weight_decay 0.05, AdamW lr=1e-3,
1500 epoch sabit, 10 seed ensemble. Şunlar ön-kayıtta YOKTU ve uygulama
sırasında seçildi; "ön-kayıtlı" olarak sunulmamalı:

| Seçim | Not |
|---|---|
| Huber kaybı, δ=1.0 | Ön-kayıtta kayıp fonksiyonu belirtilmemişti |
| Hedef ölçekleme (Silicon train mu/sd) | Yalnız Silicon train fold'undan |
| Embedding sorgu kuralı (STEEL_ID / SILICON_ID) | |
| CosineAnnealingLR | |
| batch_size=64 | Full-batch underfit ettiği için; yalnız Silicon-only fold-0'a bakılarak seçildi, Steel'e bakılmadı |
| Sağlık eşiği (≥0.619) | Bkz. (c) |

**e) V4 fine-tune bulgusu.** İlk V4 (lr=1e-4, 200 epoch) Joint'e hiç katkı
vermedi. İnceleme bunun "fine-tune işe yaramıyor" değil, "fine-tune fiilen
yapılmamış" olduğunu gösterdi: ~200 adım, parametre değişimi ölçeğin %0.2'si,
tahmin değişimi en fazla 0.057 µm. Bu yüzden V4b (lr=1e-3, 1500 epoch) eklendi;
o da katkı vermedi (Steel 0.7453, Joint'in 0.7487'sinden düşük; Silicon 0.660'a
geriledi). Sonuç: **head-only fine-tune bu problemde katkı sağlamıyor** ve bu
artık yeterince güçlü bir ayarla test edilmiş durumda.

### Doğrulama kaydı

Bağımsız tester, `results/mtnn_steel_transfer_predictions.csv`'deki 3205
nokta-bazlı tahminden tüm özet metrikleri sıfırdan yeniden hesapladı; en büyük
fark 5.7e-14. Sızıntı taraması temiz: ölçekleme yalnız Silicon train
fold'undan yapılıyor, test noktaları hiçbir eğitime girmiyor.

### Çıktı dosyaları

- `results/mtnn_steel_transfer.csv`
- `results/mtnn_steel_transfer_predictions.csv`
- `scripts/transfer_mtnn_model.py`
- `scripts/transfer_mtnn_eval.py`

### Sonraki adım

Aşama B.2 (az-örnek taraması) Google Colab'da GPU üzerinde, vektörize
implementasyonla çalıştırılacak (`scripts/transfer_mtnn_vectorized.py`,
`notebooks/mtnn_fewshot_colab.ipynb`). CPU'da ~17 saat sürecek iş GPU'da
~15–25 dk olarak tahmin ediliyor (tahmin). Sonuçlar eklendi: bkz. aşağıdaki
"Aşama B.2 sonuçları" bölümü.

## Aşama B.2 sonuçları (multi-task NN, az-örnek taraması) — TAMAMLANDI

Bu bölüm bir SONUÇ kaydıdır (ön-kayıt DEĞİL). K1–K4 eşiklerine ve "Sabit config
ön-kaydı"na dokunulmadı. İlgili figürler `process_4/figures/` altında
(her biri TR + `_en`): fig25 öğrenme eğrisi, fig26 tam-veri karşılaştırması,
fig27 tahmin vs ölçüm, fig28 istatistiksel karşılaştırma, fig29 NN'lerin
fiziksel kusurları.

### Yöntem notu

Tarama Google Colab'da T4 GPU üzerinde, vektörize implementasyonla
(`scripts/transfer_mtnn_vectorized.py`) çalıştırıldı. Gerekçe: CPU'da 13.000
model eğitimi (13 n × 50 rep × 2 varyant × 10 bağımsız init) ~17 saat
sürecekti; GPU'da vektörize eğitimle (K=500 model paralel) dakikalar
mertebesine indi.

Vektörize implementasyonun sıralı CPU koduyla denkliği eşdeğerlik testi,
yönlendirme testi ve iki duyarlılık kontrolüyle doğrulandı (CPU'da max fark
1.3e-05 µm, eşik 1e-4).

**Terim notu:** "10 seed" yerine "10 bağımsız init" demek doğrudur. Üretim
modunda sıralı koşunun seed 0–9'una eşlenebilen tanımlı bir model yok.

### Sonuç tablosu

Kaynak: `results/mtnn_fewshot_raw.csv` ve `results/lightgbm_fewshot_raw.csv`.
MTNN-joint vs LightGBM-transfer, ham RMSE üzerinde eşleştirilmiş t-testi;
yön medyan farkla belirlendi. Kalın n değerleri pre-kayıtlı K3 kontrol
noktalarıdır.

| n | MTNN-joint R² | LGB-transfer R² | p | sonuç |
|---|---|---|---|---|
| 40 | 0.574 | 0.735 | 2.5e-06 | LightGBM üstün |
| 36 | 0.698 | 0.777 | 3.8e-04 | LightGBM üstün |
| 32 | 0.720 | 0.751 | 0.048 | LightGBM üstün |
| 28 | 0.715 | 0.749 | 0.072 | fark yok |
| 24 | 0.707 | 0.747 | 0.059 | fark yok |
| 20 | 0.703 | 0.707 | 0.874 | fark yok |
| **16** | 0.649 | 0.647 | 0.754 | geçmedi (K3 noktası) |
| 14 | 0.549 | 0.634 | 0.038 | LightGBM üstün |
| **12** | 0.509 | 0.629 | 0.011 | LightGBM üstün (K3 noktası) |
| **10** | 0.547 | 0.437 | 0.009 | **MTNN üstün** |
| **8** | 0.575 | 0.530 | 0.577 | geçmedi (K3 noktası) |
| **6** | 0.195 | 0.359 | 0.850 | geçmedi (K3 noktası) |
| **4** | 0.270 | −0.209 | 1e-11 | **MTNN üstün** |

**Tolerans-düzeltilmiş (±0.8 µm) kontrol.** Aynı karşılaştırma
tolerans-düzeltilmiş RMSE üzerinde de yapıldı; **karar hiçbir n'de değişmedi.**
K3 noktaları yine anlamsız (n=16 p=0.76, n=12 p=0.010 LightGBM lehine, n=8
p=0.59, n=6 p=0.81). n=10 (p=0.011) ve n=4 (p=8e-12) yine MTNN lehine anlamlı.

### K3 kararı

**K3 (az-örnek kolu): KARŞILANMADI.** Pre-kayıtlı kontrol noktalarının
(n∈{6,8,12,16}) hiçbirinde MTNN-joint, LightGBM-transfer'i anlamlı şekilde
geçmiyor. Tam-veri kolu zaten Aşama B.1'de karşılanmamıştı. **K3 kesin olarak
geçmedi.**

### Yan bulgu: ultra-az-örnek bölgesinde (n≤10) NN üstünlüğü

n=10 ve n=4'te MTNN-joint, LightGBM-transfer'i anlamlı ve büyük farkla
geçiyor. Aşama A'da TabPFN-joint n=10, 6 ve 4'te LightGBM-transfer'i p<0.05
ile geçmişti. Yani **n=10 ve n=4'te iki tamamen bağımsız NN yaklaşımı**
(önceden eğitilmiş bir foundation model ve sıfırdan eğitilen bir multi-task
ağ) birbirinden bağımsız olarak anlamlı üstün.

**İstisna: n=6.** Burada yalnızca TabPFN üstün; MTNN geçmiyor (R² 0.195 vs
LightGBM 0.359, p=0.850). Sebep ıraksak koşular: ortalamayı bozuyorlar
(std=1.45). Dolayısıyla "iki yöntem n≤10'un tamamında aynı sonucu veriyor"
denemez.

**Büyük n'de tablo tersine dönüyor.** MTNN için n=40, 36, 32, 14 ve 12'de
LightGBM-transfer anlamlı üstün; n=28, 24, 20 ve 16'da fark yok. NN avantajı
yalnızca n=10 ve n=4'e özgü.

**Ön-kayıt maliyeti.** Pre-kayıtlı kontrol noktaları (6, 8, 12, 16) bu geçiş
bölgesini ıskaladı: üstünlük n=10 ve n=4'te görülüyor, kontrol noktalarında
değil. Bu, ön-kayıt disiplininin bir maliyetidir ve öyle kaydediliyor. Öte
yandan n=10 ve n=4'te bulgunun iki bağımsız yöntemde tekrarlanması onu
güçlendiriyor.

### NN'lerin fiziksel/sayısal kusurları

Üretim güvenilirliği açısından önemli iki bulgu:

- **Iraksama.** MTNN-joint'in 650 koşusunun 6'sında eğitim ıraksıyor
  (R² < −1; n=4: 2, n=6: 2, n=40: 2). En kötüsü n=6/rep=3:
  R²=−9.59, RMSE 94 µm; model 412 µm derinlik tahmin ediyor (ölçülen maksimum
  118 µm). Aynı rep'te steel-only kolu makul (R²=0.65). Sorun joint modele
  özgü: veri veya indeksleme hatası değil, eğitim kararsızlığı / ekstrapolasyon
  patlaması.
- **Negatif derinlik.** MTNN-joint tahminlerinin %0.63'ü negatif derinlik
  veriyor (min −61 µm), fiziksel olarak imkansız.

**Sorun her iki model ailesinde görülüyor; fark nicel.** NN'de 2–3 kat daha
sık ve şiddet olarak çok daha büyük (−61 µm vs −5 µm):

| Model | Iraksak koşu (R² < −1) | Negatif tahmin oranı | En kötü negatif |
|---|---|---|---|
| MTNN joint | 6/650 | %0.63 | −61 µm |
| MTNN steel-only | 2/650 | %0.50 | — |
| LightGBM transfer | 1/650 | %0.24 | −5 µm |
| LightGBM steel-only | 2/650 | %0.04 | — |

Bu fark, R² rakamlarının ötesinde bir güvenilirlik farkına işaret ediyor.

### Doğrulama kaydı

Bağımsız tester 8/8 PASS verdi. Kritik kontroller:

- 650/650 (n, rep) için GPU koşusunun dondurulmuş split'leri birebir
  kullandığı doğrulandı.
- `measured_um` değerleri `build_df("Stainless Steel")` ile tam 0.0 farkla
  eşleşti.
- Agregat metrikler 16.100 nokta-bazlı tahminden yeniden hesaplandı (max fark
  1.65e-6; CSV'nin 6-ondalık float32 yuvarlamasından kaynaklı, sistematik
  sapma yok).

### Çıktı dosyaları

- `results/mtnn_fewshot_raw.csv`
- `results/mtnn_fewshot_predictions.csv`
- `scripts/transfer_mtnn_vectorized.py`
- `notebooks/mtnn_fewshot_colab.ipynb`
- `colab_payload/`

## Nihai karar (K4) ve genel değerlendirme

**K4 sonucu: üretim modeli LightGBM olarak kalıyor.** Gerekçe: K2 ve K3
karşılanmadı. Hiçbir NN yaklaşımı tam-veri rejiminde LightGBM'i geçemedi; K4
önce az-örnek performansına bakılmasını söylese de pre-kayıtlı kontrol
noktalarında da üstünlük sağlanamadı.

### Dört NN yaklaşımının özeti

Bu projede şimdiye kadar denenen tüm NN yaklaşımları:

| Yaklaşım | En iyi Steel R² | Not |
|---|---|---|
| Basit MLP (process_3) | — | Silicon'da 0.660, LightGBM'in 0.7413'ünün altında |
| PINN/FINN (process_3, kaldırıldı) | — | Silicon'da en iyi 0.409 |
| TabPFN v3.5 (Aşama A) | 0.789 | Silicon'da LightGBM'i GEÇTİ (0.781 vs 0.741) |
| Multi-task NN (Aşama B) | 0.765 | Hiçbir kolda geçemedi |
| **LightGBM (referans)** | **0.807** | Üretim modeli |

### Bilimsel değeri olan negatif sonuç

Küçük tablosal veride (597 Silicon + 44 Steel nokta) ağaç tabanlı modellerin
sinir ağlarını geçtiği yönündeki literatür beklentisi, bu domende dört bağımsız
NN yaklaşımıyla deneysel olarak doğrulandı. Tek istisna ultra-az-örnek rejimi:
n=10 ve n=4'te iki farklı NN yöntemi birbirinden bağımsız olarak öne çıkıyor
(n=6'da yalnızca TabPFN; MTNN ıraksamalar yüzünden geride).

### Açık kalan sorular

- n≤10'daki NN üstünlüğü pratik olarak kullanılabilir mi? Örneğin yeni bir
  malzeme tanıtılırken ilk 4–10 ölçümde NN, sonrasında LightGBM kullanan
  hibrit bir strateji.
- NN'lerdeki ıraksama ve negatif tahmin sorunları (çıkış kısıtı, gradient
  clipping) giderilirse tablo değişir mi?
- Steel verisi tek güç seviyesinde (1.45 W). Daha fazla güç seviyesi gelirse
  transfer'in değeri yeniden ölçülmeli.
- Aşama B.1'de keşfedilen λ hatası, mini-batch'e geçişin gözden kaçan yan
  etkisiydi. Benzer dönüşümlerde epoch bazında etkin ağırlık kontrol edilmeli.

## Sonraki adımlar

- ~~Aşama A~~ — TAMAMLANDI (yukarıda). K1 GEÇTİ, K2 GEÇMEDİ (ama n≤10'da
  anlamlı transfer faydası gözlendi — bkz. "Ek gözlem").
- ~~Aşama B~~ — TAMAMLANDI (multi-task NN, ana Python 3.14 ortamı).
- ~~Aşama B.1~~ — TAMAMLANDI (yukarıda). K3 tam-veri kolu karşılanmadı.
- ~~Aşama B.2~~ — TAMAMLANDI (yukarıda). K3 az-örnek kolu karşılanmadı.
- ~~K4~~ — TAMAMLANDI: üretim modeli LightGBM kalıyor (bkz. "Nihai karar (K4)").
- ~~Aşama C~~ — TAMAMLANDI: fig25–fig29 (TR + `_en`), birleşik karşılaştırma
  tablosu `results/transfer_nn_comparison.csv` (18 satır), `reports/rapor.html`
  Bölüm 19 (+ `rapor.pdf`, 49 sayfa) ve İngilizce sunuma eklenen özet slayt.
- **Açık araştırma soruları:** n≤10'daki NN üstünlüğünün hibrit stratejiyle
  kullanılabilirliği, ıraksama/negatif tahmin düzeltmelerinin etkisi, Steel'in
  tek güç seviyesi ve epoch bazında etkin ağırlık kontrolü. Ayrıntı için bkz.
  "Açık kalan sorular" (Nihai karar bölümü).
