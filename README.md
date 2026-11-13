# Lazer Ablasyon Derinliği — Proje Yapısı

Silikon gofret ve Stainless Steel üzerinde lazer parametreleri (güç, tarama hızı, geçiş sayısı) ile ablasyon derinliği arasındaki ilişkinin veri işleme ve makine öğrenmesiyle modellenmesi. Üçüncü malzeme (Alüminyum AlMg3) için ölçüm planlanıyor.

**Üretim modeli: tuned LightGBM.** process_4'te dört sinir ağı yaklaşımı (MLP, PINN/FINN, TabPFN, multi-task NN) test edildi, hiçbiri Steel'de LightGBM'i geçemedi — ayrıntı için `process_4/processdiary_4.md` ve rapor Bölüm 19.

## Klasörler

| Klasör | İçerik |
|---|---|
| `data/metadata/` | Ham deney kayıtları (xlsx) — güç/hız/pass/ölçülen derinlik |
| `data/reviews/` | İnceleme/etiketleme CSV'leri |
| `scripts/` | Tüm Python analiz script'leri (aşağıda sırayla) |
| `results/` | Script çıktısı CSV'ler (model sonuçları, tahminler, tarama sonuçları) |
| `reports/` | Rapor (`rapor.html` / `rapor.pdf`) ve sunumlar (`sunum.pptx`, `ML_Sunum_*_EN.pptx`, poster) |
| `notebooks/` | Google Colab notebook'u (GPU'da vektörize NN taraması) |
| `colab_payload/` | Colab'a yüklenen veri paketi (+ `colab_payload.zip`) |
| `process_1/` … `process_4/` | Her turun günlüğü (`processdiary_N.md`) ve o turda üretilen görseller (`figures/`) |

Kök dizindeki `Optical-Thermal Properties of Processed Materials.xlsx`: üç malzemenin 1030 nm'deki optik ve termal özellikleri (soğurma, yansıtıcılık, iletkenlik, difüzivite…). Alüminyum ölçüm planının ve ileride fiziksel-özellik tabanlı modelin kaynak verisi.

## Çalışma ortamları

**Tüm script'ler repo kökünden çalıştırılır** — göreli yol kullanıyorlar.

| Ortam | Komut | Hangi script'ler |
|---|---|---|
| **Sistem Python** (3.14; lightgbm, torch, sklearn kurulu) | `python3 scripts/<dosya>.py` | Diğer hepsi |
| **`.venv-tabpfn`** (Python 3.12 + tabpfn 9.1.0) | aşağıdaki iki `export`'tan sonra `.venv-tabpfn/bin/python scripts/<dosya>.py` | Yalnız `transfer_tabpfn_silicon.py` ve `transfer_tabpfn_steel.py` |
| **Google Colab** (T4 GPU) | `notebooks/mtnn_fewshot_colab.ipynb` + `colab_payload.zip` yüklenir | Yalnız B.2 az-örnek taraması |

TabPFN script'leri token ve sertifika değişkeni olmadan çalışmaz:

```bash
export TABPFN_TOKEN="$(cat .tabpfn_token)"        # gitignored, kişisel PriorLabs anahtarı
export SSL_CERT_FILE=".venv-tabpfn/lib/python3.12/site-packages/certifi/cacert.pem"
```

Token kişiye özeldir ve repoya girmez; ayrıca PriorLabs hesabında `tabpfn-3-5-license-v1.0` lisansının bir kez kabul edilmiş olması gerekir (ux.priorlabs.ai → Account → Licenses).

Colab taraması neden GPU'da: 13 n × 50 tekrar × 2 varyant × 10 init = 13.000 küçük model eğitimi. CPU'da ~17 saat, GPU'da vektörize (K=500 model paralel) eğitimle dakikalar mertebesinde.

## Script'ler

### process_1–3 — LightGBM hattı (çalıştırma sırası)

1. `ablation_matrix.py` — Tek güç (1.65 W), GPR ile ızgara doldurma → `process_1/figures/`
2. `ablation_ml_compare.py` — Tek güç, 6 model karşılaştırması → `process_1/figures/`
3. `ablation_ml_compare_multipower.py` — Çoklu güç (4 seviye), dedup, confusion matrix → `process_2/`, `process_3/figures/`
4. `ablation_eda_noise_analysis.py` — Z-score outlier tespiti + log-dönüşüm testi → `process_3/figures/`
5. `ablation_ml_compare_extended.py` — 13 model karşılaştırması (XGBoost, LightGBM, CatBoost…) → `process_3/figures/`
6. `ablation_lightgbm_n_estimators_sweep.py` — n_estimators taraması → `process_3/figures/`
7. `ablation_lightgbm_tuning.py` — Geniş hiperparametre araması (RandomizedSearchCV) → `results/`
8. `ablation_final_model.py` — **Nihai üretim modeli**: tuned LightGBM, confusion matrix, tam ızgara tahmini, ±0.8 µm tolerans doğruluğu → `results/` + `process_3/figures/`
9. `ablation_steel_transfer.py` — Silicon → Steel LightGBM transfer (zero-shot / steel-only / transfer) → `results/` + `process_3/figures/`
10. `ablation_steel_transfer_sample_size.py` — Transfer kaç örnekle işe yarıyor: az-örnek taraması → `results/` + `process_3/figures/`

### process_4 — NN tabanlı transfer learning

`transfer_common.py` ve `transfer_mtnn_model.py` doğrudan çalıştırılmaz — ortak modüldür, diğerleri import eder. `transfer_common.py` kritik bir ayrım taşır: `metrics()` **pooled**, `metrics_per_fold()` **fold-ortalama** R² hesaplar; Silicon benchmark'ları fold-ortalama, Steel benchmark'ları pooled tanımla üretilmiştir, karıştırılmamalıdır.

| Sıra | Script | Aşama | Ortam | Süre |
|---|---|---|---|---|
| 1 | `freeze_transfer_splits.py` | 0.4 — CV split'lerini dondur | sistem | saniyeler |
| 2 | `verify_transfer_splits.py` | 0.5 — LightGBM referanslarını yeniden üretip doğrula | sistem | ~1 dk |
| 3 | `transfer_tabpfn_silicon.py` | A1 — TabPFN Silicon CV (K1 testi) | **venv-tabpfn** | ~15 sn |
| 4 | `transfer_tabpfn_steel.py` | A2 — TabPFN Steel transfer (`--phase fulldata` / `fewshot`) | **venv-tabpfn** | fulldata ~35 sn, fewshot ~4 saat |
| 5 | `replay_lightgbm_fewshot.py` | A2.3 — LightGBM az-örnek ham değerleri (eşleştirilmiş test için) | sistem | ~70 sn |
| 6 | `analyze_tabpfn_steel_fewshot.py` | A2.3 — İstatistiksel karşılaştırma (yalnız CSV okur) | sistem | saniyeler |
| 7 | `transfer_mtnn_eval.py` | B.1 — Multi-task NN, 5 varyant, tam veri | sistem (torch, CPU) | ~12 dk |
| 8 | `transfer_mtnn_vectorized.py` | B.2 — Vektörize eğitim; asıl tarama Colab'da | sistem / **Colab** | aşağıya bak |
| 9 | `fig_process4_transfer_nn.py` | C1+C2 — Birleşik tablo + fig25–29 (TR + `_en`) | sistem | ~1 dk |
| 10 | `plan_aluminium_measurements.py` | Alüminyum ölçüm noktası planı | sistem | saniyeler |

`transfer_mtnn_vectorized.py` yerelde yalnız doğrulama için çalıştırılır; asıl tarama Colab'dadır:

```bash
python3 scripts/transfer_mtnn_vectorized.py equivalence --payload colab_payload --device cpu  # ~90 sn
python3 scripts/transfer_mtnn_vectorized.py routing     --payload colab_payload --device cpu
```

`equivalence` vektörize kodun sıralı kodla aynı matematiği yaptığını, `routing` ise her modele kendi (n, rep) verisinin gittiğini sınar. Bu iki test Colab notebook'unda da koşar ve **geçmeden tam tarama başlatılmamalıdır** — geçmezse sonuçlar geçersizdir.

### Görsel ve sunum yardımcıları

`fig16_tuning_comparison_en.py`, `fig24_learning_curve_en.py`, `poster_model_comparison.py` — mevcut sonuçlardan İngilizce/poster figürleri üretir, model eğitmez.

## Süreç günlüğü ve ön-kayıt

Her tur bir `process_N/processdiary_N.md` dosyasıyla belgeleniyor — ne geldi, ne değişti, hangi karar alındı. Rapor (`reports/rapor.html`) aynı mantıkla ilerliyor: her tur yeni bir bölüm, önceki bölümler değiştirilmiyor.

**process_4'te ön-kayıt (pre-registration) disiplini uygulandı:** karar kuralları (K1–K4) ve model config'i, hiçbir sonuç üretilmeden önce `processdiary_4.md`'nin başına yazıldı ve sonradan değiştirilmedi. Bu, process_3'te iki kez yaşanan hiperparametre sızıntısına karşı alınan önlem. Ön-kaydın değişmediği `git log -p process_4/processdiary_4.md` ile doğrulanabilir (ilk kayıt: commit `9fea4a1`).

En güncel durum: `process_4/processdiary_4.md` ve `reports/rapor.html`'in son bölümü (Bölüm 20 — Alüminyum ölçüm planı).
