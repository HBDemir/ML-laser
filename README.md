# Lazer Ablasyon Derinliği — Proje Yapısı

Silikon gofret (+ başlangıç aşamasında Stainless Steel) üzerinde lazer parametreleri (güç, tarama hızı, geçiş sayısı) ile ablasyon derinliği arasındaki ilişkinin veri işleme ve makine öğrenmesiyle modellenmesi.

## Klasörler

| Klasör | İçerik |
|---|---|
| `data/metadata/` | Ham deney kayıtları (xlsx) — güç/hız/pass/ölçülen derinlik |
| `data/reviews/` | İnceleme/etiketleme CSV'leri |
| `scripts/` | Tüm Python analiz script'leri (aşağıda sırayla) |
| `results/` | Script çıktısı CSV'ler (model sonuçları, tahminler, tarama sonuçları) |
| `reports/` | Rapor (`rapor.html` / `rapor.pdf`) ve sunum (`sunum.html` / `sunum.pptx`) |
| `process_1/`, `process_2/`, `process_3/` | Her veri/analiz turunun günlüğü (`processdiaryN.md`) ve o turda üretilen görseller (`figures/`) |
| `finn/` | Fiziksel modelleme hattı #1: sonlu-hacim çözücü + öğrenilebilir malzeme katsayıları (FINN) — kendi `README.md`'si var |
| `pinn/` | Fiziksel modelleme hattı #2: sıcaklık alanını doğrudan öğrenen, PDE'yi kayıp fonksiyonuna gömen PINN — kendi `README.md`'si var. FINN ile aynı kök soruna (eşik-tabanlı ablasyon kriterinin kötü koşulluluğu) bağımsız olarak ulaştı, bkz. her iki README |

## Script'ler (çalıştırma sırası, hepsi repo kökünden çalıştırılır)

1. `scripts/ablation_matrix.py` — İlk sürüm, tek güç (1.65 W), GPR ile ızgara doldurma → `process_1/figures/`
2. `scripts/ablation_ml_compare.py` — Tek güç, 6 model karşılaştırması → `process_1/figures/`
3. `scripts/ablation_ml_compare_multipower.py` — Çoklu güç (4 seviye), dedup, confusion matrix → `process_2/` veya `process_3/figures/`
4. `scripts/ablation_eda_noise_analysis.py` — Z-score outlier tespiti + log-dönüşüm testi → `process_3/figures/`
5. `scripts/ablation_ml_compare_extended.py` — 13 model karşılaştırması (XGBoost, LightGBM, CatBoost, vb.) → `process_3/figures/`
6. `scripts/ablation_lightgbm_n_estimators_sweep.py` — LightGBM n_estimators taraması → `process_3/figures/`
7. `scripts/ablation_lightgbm_tuning.py` — LightGBM geniş hiperparametre araması (RandomizedSearchCV) → `results/`
8. `scripts/ablation_final_model.py` — Nihai tuned LightGBM: confusion matrix + tam ızgara tahmini → `results/` + `process_3/figures/`

Her script çalıştırma komutu kendi dosyasının üst yorumunda yazıyor (`python scripts/<dosya>.py`).

## Süreç günlüğü

Her yeni veri/analiz turu bir `process_N/processdiaryN.md` dosyasıyla belgeleniyor — ne geldi, ne değişti, hangi karar alındı. Rapor (`reports/rapor.html`) da aynı mantıkla ilerliyor: her tur yeni bir bölüm olarak ekleniyor, önceki bölümler değiştirilmiyor (ilerleme günlüğü gibi).

En güncel durum için: `process_3/processdiary_3.md` (en son tur) ve `reports/rapor.html`'in son bölümü.
