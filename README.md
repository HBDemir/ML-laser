# Lazer Ablasyon Derinliği — Proje Yapısı

Silikon gofret ve Stainless Steel üzerinde lazer parametreleri (güç, tarama hızı, geçiş sayısı) ile ablasyon derinliği arasındaki ilişkinin veri işleme ve makine öğrenmesiyle modellenmesi. Üçüncü malzeme (Alüminyum AlMg3) için ölçüm planlanıyor.

**Üretim modeli: tuned LightGBM.** process_4'te dört sinir ağı yaklaşımı (MLP, PINN/FINN, TabPFN, multi-task NN) test edildi, hiçbiri Steel'de LightGBM'i geçemedi — ayrıntı için `process_4/processdiary_4.md` ve rapor Bölüm 19. process_5'te "belki yalnızca ayar sorunuydu" itirazı 64 konfigürasyonluk sızıntısız bir aramayla ölçüldü ve kapatıldı: ön-kayıtlı eşik geçilmedi (rapor Bölüm 21).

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
| `process_1/` … `process_5/` | Her turun günlüğü (`processdiary_N.md`) ve o turda üretilen görseller (`figures/`) |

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
| 10 | `plan_aluminium_measurements.py` | Alüminyum ölçüm planı v1 — **GEÇERSİZ**, bkz. process_6 | sistem | saniyeler |

### process_6 — Titanyum: malzemeler arası zero-shot genelleme

Ön-kayıt: `process_6/processdiary_6.md`. **Titanyum TEST malzemesidir**; eğitim Silicon + Steel (+ ölçüldüğünde Alüminyum). Titanyum'un ölçülen derinliği model eğitiminde hiç kullanılmaz.

| Sıra | Script | Aşama | Ortam | Süre |
|---|---|---|---|---|
| 1 | `verify_titanium_data.py` | 0 — veri doğrulama + Silicon/Steel regresyon testi | sistem | ~15 sn |
| 2 | `material_properties.py` | 2 — özellikler, fiziksel skalerler, öz-denetim, kapsama kaydı | sistem | ~20 sn |
| 3 | `titanium_zeroshot.py` | 3 — 9 kolun DONDURMA koşusu (**metrik hesaplamaz**) | sistem | ~10 sn |
| 4 | `plan_aluminium_measurements_v2.py` | Alüminyum ölçüm planı (ζ-eşleşmeli) | sistem | ~15 sn |
| 5 | `plan_steel_additional_measurements.py` | Steel ek ölçüm planı (anomali + ζ tavanı + güç ekseni) | sistem | ~15 sn |

`titanium_zeroshot.py` dondurulmuş çıktının üzerine `--force` olmadan yazmaz. Metrikler ayrı bir script'te, tahminler commit edildikten SONRA hesaplanır (ön-kayıt §7).

`plan_aluminium_measurements_v2.py`, v1'i (Bölüm 20) geçersiz kılar: v1 Alüminyum'u test malzemesi varsayıp (log hız, pass) uzayında planlıyordu; Alüminyum artık üçüncü **eğitim** malzemesi ve model **log ζ** uzayında çalışıyor.

### process_5 — MTNN hiperparametre optimizasyonu

Ön-kayıt + sonuçlar: `process_5/processdiary_5.md`. Arama **yalnız Silicon'da** yapılır; Steel'in 44 noktası hiç okunmaz.

| Sıra | Script | Aşama | Ortam | Süre |
|---|---|---|---|---|
| 1 | `mtnn_hpo_space.py` | 2 — 64 config'i çek ve DONDUR → `results/mtnn_hpo_configs.csv` | sistem | saniyeler |
| 2 | `mtnn_g0_check.py` | 3 — G0 regresyon kapısı (`--quick` ile bit-bit karşılaştırma) | sistem | ~1 dk |
| 3 | `mtnn_hpo_silicon.py --mode timing` | 4 — bütçe projeksiyonu | sistem | ~3 dk |
| 4 | `mtnn_hpo_silicon.py --mode noise` | 4 — σ_init (3 init bloğu; **arama sonuçları görülmeden**) | sistem | ~9 dk |
| 5 | `mtnn_hpo_silicon.py --mode search --configs A-B` | 4 — 64 config; 4 paralel süreç × `--threads 2` | sistem | ~3 saat |
| 6 | `mtnn_hpo_silicon.py --mode search --configs ... --seed-block 1` | 5 — ilk 3 config'in taze-init yeniden skoru | sistem | ~20 dk |
| 7 | `mtnn_hpo_silicon.py --mode predictions` | 5 — config #0 + en iyi 3'ün nokta bazlı tahminleri | sistem | saniyeler |

Arama yeniden başlatılabilir: her config bittiğinde `results/mtnn_hpo_silicon_ckpt/block{B}/` altına atomik yazılır, yeniden çalıştırınca bitenler atlanır. `results/mtnn_hpo_configs.csv` parmak izi değişirse süreç durur. Uzun koşular `caffeinate -i` ile sarılmalı.

**Aşama 6 (Steel transferi) koşulmadı** — ön-kayıtlı G1 kriteri geçmediği için dallanma kuralı "DUR" dedi. Steel hold-out hakkı harcanmadan duruyor.

`transfer_mtnn_vectorized.py` yerelde yalnız doğrulama için çalıştırılır; asıl tarama Colab'dadır:

```bash
python3 scripts/transfer_mtnn_vectorized.py equivalence --payload colab_payload --device cpu  # ~90 sn
python3 scripts/transfer_mtnn_vectorized.py routing     --payload colab_payload --device cpu
```

`equivalence` vektörize kodun sıralı kodla aynı matematiği yaptığını, `routing` ise her modele kendi (n, rep) verisinin gittiğini sınar. Bu iki test Colab notebook'unda da koşar ve **geçmeden tam tarama başlatılmamalıdır** — geçmezse sonuçlar geçersizdir.

### Görsel ve sunum yardımcıları

`fig16_tuning_comparison_en.py`, `fig24_learning_curve_en.py`, `poster_model_comparison.py` — mevcut sonuçlardan İngilizce/poster figürleri üretir, model eğitmez.

## Colab: bir kez eğit, yeni malzemeyi az örnekle ekle

`notebooks/laser_adaptive.ipynb` (kopyası `colab_adaptive/laser_adaptive.ipynb`, `colab_adaptive.zip` içinde): Keras NN taban modelini (Si, Al, Steel) bir kez eğitip Drive'a kaydeder, sonra kayıtlı modeli diskten yükleyip Titanyum'u k ∈ {1, 2, 4, 8} grup ile uyarlar (adaptive) ve zero-shot ile sıfırdan (ti_only) eğitimle karşılaştırır; ayrıca taban malzemelerde unutmayı ölçer. CPU yeter, veri `MyDrive/colab_adaptive/`, çıktılar `MyDrive/laser_adaptive_outputs/`. `TRAIN_BASE = False` ile kayıtlı model yeniden eğitilmeden kullanılır. İlk koşu sonuçları: `results/laser_adaptive/colab_run1/`, rapor Bölüm 22.

## Süreç günlüğü ve ön-kayıt

Her tur bir `process_N/processdiary_N.md` dosyasıyla belgeleniyor — ne geldi, ne değişti, hangi karar alındı. Rapor (`reports/rapor.html`) aynı mantıkla ilerliyor: her tur yeni bir bölüm, önceki bölümler değiştirilmiyor.

**process_4 ve process_5'te ön-kayıt (pre-registration) disiplini uygulandı:** karar kuralları ve model config'i, hiçbir sonuç üretilmeden önce günlüğün başına yazıldı ve sonradan değiştirilmedi. Bu, process_3'te iki kez yaşanan hiperparametre sızıntısına karşı alınan önlem.

| Tur | Ön-kayıt içeriği | İlk kayıt | Doğrulama |
|---|---|---|---|
| process_4 | K1–K4 karar kuralları + MTNN config'i | `9fea4a1` | `git log -p process_4/processdiary_4.md` |
| process_5 | G0–G3 kriterleri + arama uzayı + 64 config'in listesi | `7c61ab5` | `git log -p process_5/processdiary_5.md` ve `git log -p results/mtnn_hpo_configs.csv` |

process_5'te config listesi **arama koşulmadan önce** commit edildi; "sonuçları görüp uzayı değiştirdik" iddiasına karşı yapısal kanıt budur. Sonuç bölümü yalnızca ekleme yaptı (156 satır eklendi, 0 satır silindi).

En güncel durum: `process_5/processdiary_5.md` ve `reports/rapor.html`'in son bölümü (Bölüm 21 — MTNN hiperparametre optimizasyonu).
