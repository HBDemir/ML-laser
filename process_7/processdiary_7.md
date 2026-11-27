# Process Diary 7 — Sıralı transfer + continual learning sinir ağı (ÖN-KAYIT)

**Tarih:** 27 Kasım 2026
**Önceki tur:** [../process_6/processdiary_6.md](../process_6/processdiary_6.md)

**NOT:** Bu belge bir **ön-kayıttır (pre-registration)**. Bu çalışmada hiçbir model
test bölmesinde puanlanmadan ÖNCE yazıldı; içindeki hiçbir eşik, formül, ızgara,
seçim kuralı veya karar kuralı sonuçlar görüldükten sonra DEĞİŞTİRİLMEYECEK.
Bu belgede **sonuç veya metrik yoktur**; henüz üretilmedi.

## 1. Neyin testi

Silicon'da ön-eğitilmiş küçük bir MLP'ye malzemeler **TEK TEK** eklenir:
**Si → Steel → Al → Ti.** Her adımda iki şey ölçülür:

- **Transfer:** model yeni malzemeye ne kadar uyum sağlıyor (az veriyle).
- **Continual learning:** model eski malzemeleri ne kadar unutuyor.

**Girdiler:** işlem parametreleri (ζ / Fo / pass üzerinden) + malzeme özellikleri
(FiLM dalı, §5).

**BİRİNCİL iddia:** "Si ön-eğitimi + adaptasyon az veride kazanç sağlıyor mu (**C1**)
ve unutma önleniyor mu (**C3**)."

**Malzeme özelliklerinden zero-shot genelleme BİRİNCİL DEĞİL.** Gerekçe: 3–4
malzemeyle özellik dalı fiilen bir "adlandırılmış malzeme adapter'ı"na dönüşür;
≥3 eğitim malzemesi olmadan özellikten genelleme tanımsızdır (process_6 §1 ile aynı
mantık). Ti zero-shot yine raporlanır, ama yalnız betimleyici (§9).

## 2. Şeffaflık: Ti hold-out'u daha önce kullanıldı

Dürüstlük gereği açıkça kayda geçiyor: **Ti hold-out'u process_6'da KULLANILDI;
sonuçlar görüldü:**

| Kol (process_6) | Ti R² |
|---|---|
| LightGBM Z4, 2mat-v1 | 0.352 |
| LightGBM Z5 [ζ+Fo], 2mat-v2 | 0.614 |
| LightGBM Z3, 2mat-v2 | 0.372 |
| LightGBM yalnız-Al Z3c | 0.604 |

Sonuçları:

- **(a)** Ti üzerindeki **TÜM sonuçlar KEŞİFSEL / BETİMLEYİCİDİR; karar kuralı yok.**
  Ti'nin temiz, tek kullanımlık hold-out niteliği process_6'da tüketildi.
- **(b)** Gövde girdisi olarak **ζ + Fo seçimi, Ti sonuçlarından bilgilenmiş
  olabilir** (Z5'in Ti'de görülen 0.614'ü). Bu açıkça yazılıyor; Steel ve Al
  üzerindeki karar kuralları bu seçimden bağımsız olarak Steel/Al test bölmelerinde
  değerlendirilir, ama seçimin Ti'den etkilenmiş olabileceği gerçeği kalır.

**NN geçmişi tasarımı yönlendirdi** (process_4/5):

- MTNN Steel R² **0.749 < LightGBM 0.807**.
- 64-config HPO **G1'i geçmedi**.
- Tam fine-tune Si'yi **felaket unutuyordu** (V2 Si R² **−118**).
- Early stopping, depth 3 ve lr 3e-3 **zararlı** bulundu.

Bu yüzden: depth 2 sabit, early stopping yok, büyük HPO yok, unutma ölçümü ve
önleme kolları birinci sınıf (§6, §7).

**Kod yazımı sırasında görülen değerler:** 50 epoch'luk smoke ve 20 epoch'luk kuru
koşuların valid R² değerleri konsolda **GÖRÜLDÜ** (örn. smoke'ta fine-tune
kollarında eski malzeme düşüşleri 0.15–0.27). Bu değerler **hiçbir kararı
etkilemedi**; tasarım (kollar, ızgara, kurallar, eşikler) kod yazılmadan önce
sabitti.

## 3. Veri

Dosya listesi: `transfer_common.METADATA_FILES_3MAT_V2`.

| Malzeme | Nokta | Dosya(lar) |
|---|---|---|
| Silicon | 597 | `DatasetMetadata11062025`, `26082025`, `01072026`, `13072026`, `14072026`, `16072026`, `06082025` |
| Steel v2 | 60 | `16072026` + `17072026` (`21072026` hatalı, **kullanılmaz**) |
| Alüminyum | 64 | `24112026` |
| Titanyum | 63 | `16112026` |

- **`25112026` (Steel 1.65/1.85 W) KULLANILMAZ:** seans çapası yok.
- **Steel v2'nin bu çalışmada BİRİNCİL olması**, process_6 §9'daki "v1 birincil"
  kuralından **bilinçli bir ayrılmadır.** Gerekçe: yeni bir çalışma, hatalı olduğu
  bilinen dosyayı kullanmaz (**kullanıcı kararı, 27.11.2026**). process_6'nın
  kendi kuralı o turun içinde geçerli kalır.

## 4. Gruplar ve bölmeler (DONDURULDU, seed 20261127)

Kod: `scripts/continual_common.py`, `scripts/freeze_continual_splits.py`,
`scripts/verify_continual_splits.py`.

| Dosya | İçerik |
|---|---|
| `results/continual_splits.csv` | bölme atamaları (etiketsiz) |
| `results/continual_dev_labels.csv` | dev etiketleri |
| `results/continual_test_labels.csv` | test etiketleri (Colab'a GİTMEZ) |
| `results/continual_replay_buffer.csv` | Si replay tamponu |

### 4.1 Grup tanımı ve sızıntı önleme

- **Steel / Al / Ti:** grup = (güç, hız). Her numune tek (güç, hız) taşır ve tüm
  pass'leri aynı numunededir.
- **Silicon:** numune ↔ (güç, hız) ilişkisinin **union-find bileşeni.**
- **Sızıntı önleme:** bir grubun tüm pass'leri **aynı bölmede**.

### 4.2 Bölme tablosu (grup / nokta)

| Malzeme | Toplam | Test | Dev | Rot 0 (valid) | Rot 1 | Rot 2 |
|---|---|---|---|---|---|---|
| Silicon | 126 / 597 | 32 / 153 | 94 / 444 | 32 / 129 | 31 / 127 | 31 / 188 |
| Steel | 20 / 60 | 5 / 15 | 15 / 45 | 5 / 15 | 5 / 15 | 5 / 15 |
| Al | 16 / 64 | 4 / 16 | 12 / 48 | 4 / 16 | 4 / 16 | 4 / 16 |
| Ti | 22 / 63 | 6 / 17 | 16 / 46 | 6 / 17 | 5 / 14 | 5 / 15 |

Dev, 3 rotasyonla (r0, r1, r2) valid/train'e bölünür; her rotasyonda valid = o
rotasyonun grupları, train = dev'in kalanı.

### 4.3 Stratifikasyon ve bilinen dengesizlikler

Stratifikasyon hiyerarşik: **güç seviyesi > hız terzili** (en büyük kalan yöntemi).
Bilinen dengesizlikler (sonuçtan önce kayda geçiyor):

- **Al test'te 1.65 W yok** (Al'de 1.65 W yalnız 2 grup).
- **Al valid:** r0'da 1.85 W yok, r1'de 1.65 W yok.
- **Si rotasyonları** grup sayısında dengeli, nokta sayısında değil (**r2: 188**).
- **Ti test noktalarının 3/17'si dev özellik aralığı dışında** (hız 10 mm/s,
  log_fo) — Ti ekstrapolasyonu.

### 4.4 Replay tamponu ve test'e tek dokunuş

- **Replay tamponu:** Si dev'den **64 nokta** (güç > hız terzili > pass-bini).
- **Test'e tek dokunuş:** test etiketleri Colab'a **HİÇ gönderilmez**; Colab yalnız
  **tahmin** üretir; puanlama **yerelde bir kez** yapılır.

## 5. Özellikler ve hedef

**Gövde girdisi:** [log ζ (`mp.zeta`, `heat_loss=True`), log Fo, log pass].
Si-train istatistikleriyle standardize edilir; sonraki adımlarda **yeniden fit
EDİLMEZ.**

**Özellik dalı (FiLM):** p = log(özellik) − log(özellik_Si), özellikler
**[A, H_v, α, Tm_K]**.
- Si'de **p = 0** (yapısal): dal ön-eğitimde birim dönüşümdür.
- γ = 1 + W_γ p, β = W_β p; W **sıfır init + L2**.

**Ablasyonlar:** (i) ham [P, log v, pass] girdisi; (ii) 7 ham özellik; (iii) lineer
µm hedefi.

**Hedef:** Si-train standardizasyonlu **log(depth)**; exp ile geri çevrilir.
**Negatif derinlik yapısal olarak imkânsız.**

**Monotonluk kısıtı yok:** Al'de pass-azalması gerçek etki kabul edildi
(process_6 §10.2).

## 6. Mimari ve eğitim

```
Linear(3→64) → SiLU → FiLM(p) → Dropout → Linear(64→64) → SiLU → Dropout → Linear(64→1)
```

- ~**4.5k parametre (FiLM hariç), ~5.0k (FiLM dahil)**, **depth 2 sabit.**
- AdamW, cosine lr, **sabit epoch (early stopping yok)**, grad clip 1.0.
- Huber δ = 1 (standardize log uzayında).
- **10 seed ensemble** (ortalama log tahmin).
- **Iraksama bayrağı:** valid R² < −1.
- Si'de mini-batch 64; küçük malzemelerde full-batch.

## 7. Kollar

Her adım t için, yeni malzeme M_t:

| Kol | Tanım |
|---|---|
| **A0** | Sıfırdan (yalnız M_t dev) |
| **A1** | Naif tam fine-tune (unutma tabanı) |
| **A2** | Gövde donuk; FiLM + head eğitilir |
| **A3** | Gövde donuk; FiLM + residual bottleneck adapter (64→8→64, sıfır init) + head |
| **A4** | Continual: tam fine-tune + replay (Si 64 nokta + önceki küçük malzemelerin train'i) + L2-SP (α‖θ − θ_önceki‖²). Etkin replay ağırlığı ve `epoch_grad_ratio` **loglanır** (process_4 λ hatası; bkz. §7.3) |
| **A5** | Joint üst sınır (görülen tüm malzemelerin dev'i birlikte, sıfırdan) |
| **A6** | Betimleyici: A1 + EWC |

### 7.1 Izgara (önceden sabit)

| Parametre | Değerler |
|---|---|
| FT lr | {3e-4, 1e-3} |
| epoch | {300, 1000} |
| λ_rep | {0.5, 2} |
| α (L2-SP) | {1e-3, 1e-2} |

Kol başına **≤ 16 config.**

**Si ön-eğitimi:** hidden 64, depth 2, lr 1e-3, 1000–1500 epoch; yalnız
dropout ∈ {0.1, 0.2} × wd ∈ {1e-2, 5e-2}, **Si valid** ile seçilir.

### 7.2 Seçim kuralı

- 3 rotasyonun **ortalama valid** sonucu kullanılır.
- **Kol-içi seçim** (her kol, her adım): yeni malzemede valid R² **maksimum**;
  kısıt: her eski malzemede valid R² düşüşü **≤ 0.05.** Iraksayan config'ler
  (herhangi bir rotasyonda ensemble valid R² < −1) kol-içi seçimden **dışlanır.**
- **A_sel = TEK KOL ZİNCİRİ.** Adaylar **A1, A2, A3, A4**; A0 (taban), A5 (tavan
  referansı) ve A6 (betimleyici) aday **değildir.** Her kolun zinciri, o kolun
  kendi kol-içi seçilen config'leriyle kurulur (Steel adımı → Al adımı).
- **Kollar arası seçim:** Steel (adım 1) ve Al (adım 2) 3-rotasyon ortalama valid
  R²'lerinin **ortalaması maksimum** olan aday; yalnız **iki adımda da** kısıtı
  (eski malzeme valid R² düşüşü ≤ 0.05) sağlayan adaylar arasından.
- Hiçbir aday kısıtı sağlamazsa: iki adım üzerinde **maksimum düşüşü en küçük**
  aday seçilir, `constraint_ok = false` etiketiyle.
- **Eşitlik:** A1, A2, A3, A4 sırası.
- Steel veya Al adımında kol-içi seçilen config'i ıraksamış (diverged) olan kol A_sel adayı olamaz; tüm adaylar ıraksamışsa A_sel tanımsızdır ve final fazı koşulmaz (C1/C3 'değerlendirilemedi').
- **Ti adımı seçime katılmaz;** A_sel'in Ti adımı betimleyicidir.
- Seçimden sonra **final model dev'in tamamıyla yeniden eğitilir.**

### 7.3 Uygulama ayrıntıları (kod yazılırken sabitlendi, sonuç görülmeden)

Yukarıdaki maddelerin tanımlamadığı ayrıntılar `scripts/continual_train.py`
yazılırken şöyle sabitlendi. Hiçbiri bir valid veya test sonucuna bakılarak
seçilmedi; yalnız 50 epoch'luk smoke ve 20 epoch'luk kuru koşu çalıştı (§2'deki
şeffaflık notuna bakın).

- **Si ön-eğitimi:** 1500 epoch (plandaki 1000–1500 aralığının üst ucu).
- **A6 (EWC) ızgarası:** Fisher model başına ortalaması 1 olacak şekilde
  normalize edilir; λ_ewc ∈ {1e-3, 1e-2}; ceza λ·ΣF(θ−θ*)² (½ yok). 8 config.
- **A5 (joint):** ızgarasız tek config — Si ön-eğitim tarifi (lr 1e-3, 1500 epoch,
  mini-batch 64, birleşik dev satırları eşit ağırlık).
- **Unutma kısıtı** A1, A2, A3, A4, A6'ya uygulanır; A0 ve A5'e uygulanmaz (düşüş
  yine loglanır). Kısıt Si dahil tüm eski malzemelere uygulanır; düşüş rotasyon
  ortalamaları üzerinden. Hiçbir config kısıtı sağlamazsa en küçük maksimum-düşüşlü
  config seçilir ve `constraint_ok = false` yazılır.
- **Kısıt referansı birikimlidir:** düşüş, malzemenin **kendi adımındaki** valid
  R²'ye göre ölçülür (bir önceki adıma göre değil).
- **A0 da FT ızgarasını** (lr × epoch, 4 config) kullanır; dropout ve weight decay
  Si seçiminden gelir.
- **A4 replay havuzu:** Si replay + önceki küçük malzemelerin train'i **tek Huber
  ortalamasında**, **eşit nokta ağırlığı**. select fazında Si replay noktası
  rotasyona göre **37 / 54 / 37**.
- **EWC (A6):** Fisher, önceki **tüm** train verisinin havuzundan hesaplanır.
- **Etkin λ_rep:** full-batch'te λ_rep doğrudan etkin ağırlıktır; loglanan
  `epoch_grad_ratio` **gradyan-norm oranıdır (teşhis)**, karar girdisi değil.
- **`--ablation`** tek birleşik bayraktır (ham girdi + 7 ham özellik + lineer hedef
  birlikte) ve Faz 1'de **KOŞULMAZ**; Faz 2'de betimleyici olarak koşulur.
- **Final checkpoint parmak izi** seçim dosyasına + script sha'sına + torch
  sürümüne bağlıdır. **Seed başına tahminler** kaydedilir.
- **Replay tamponu rotasyona göre süzülür:** tampondaki Si noktalarından o
  rotasyonun valid'ine düşenler çıkarılır (valid sızıntısını önler; rotasyon 0'da
  64 → 37). Final'de 64'ün hepsi kullanılır.
- **L2-SP** yalnız gövdeyi (W1, b1, W2, b2) çapalar; FiLM ve head'i değil.
- **Adapter** Steel adımında sıfır-init, sonraki adımlarda sıfırlanmadan devam eder;
  konumu ikinci SiLU'dan sonra, dropout'tan önce.
- **Sabitler:** FiLM L2 katsayısı 1e-2 (ΣW² başına); fine-tune'da dropout ve weight
  decay Si seçiminden gelir; grad clip model başına global norm.
- **Tohumlar** (rotasyon, adım)'a bağlı ve tüm kollarda aynı (eşleşik karşılaştırma);
  A4 replay maskeleri ayrı bir RNG akışından (λ_rep = 0 iken A4 ≡ A1, birim testle
  doğrulandı).
- **Ensemble:** `seed_mean_pred` = exp(seed'ler üzerinde ortalama log);
  `seed_std` = seed başına µm tahminlerinin std'si.

## 8. Taban çizgileri

Aynı bölmeler, aynı test, **ayar yok:**

| Taban | Tanım |
|---|---|
| **L0** | LightGBM, malzeme-başına sıfırdan, `FIXED_PARAMS` / `FIXED_ROUNDS`, [log v, pass, P] |
| **L1** | LightGBM havuz, [log ζ, pass] |
| **L2** | LightGBM havuz, [log ζ, log Fo, pass] |
| **A0** | §7'deki sıfırdan NN |

## 9. Kapılar ve karar kuralları

**Ti hariç; Steel ve Al AYRI AYRI değerlendirilir.**

- **G0 — boru hattı** (puanlamadan önce):
  - bölme yeniden üretimi **bit-bit**;
  - grup kesişimi **0**;
  - payload'da test etiketi **0**;
  - manifest sha eşleşmesi;
  - yerel ↔ Colab eşdeğerliği: CPU ≤ 1e-4 µm, GPU ≤ 1e-2 µm.
- **G1 — sağlık** (yalnız valid): Si ön-eğitimi 3-rotasyon ortalama valid R² **≥ 0.60.** Geçmezse
  **DUR**, test'e dokunulmaz.
- **C1 — transfer faydası (BİRİNCİL):** Δ = R²_test(A_sel) − R²_test(A0). A_sel
  tek kol zinciridir (§7.2): **Steel** için adım-1 sonrası, **Al** için adım-2
  sonrası test R²; A0 aynı malzemede.
  - Δ ≥ +0.05 → "fayda"
  - −0.05 < Δ < +0.05 → "fark yok"
  - Δ ≤ −0.05 → "zarar"
  - **Eşleşik grup-bootstrap:** test gruplarından iadeli **aynı yeniden örneklem**
    tüm kollara ve tabanlara uygulanır; 2000 tekrar, seed 20261127, persentil %95
    GA. SST = 0 olan örneklemler atılır ve sayısı raporlanır.
  - **Risk notu:** Steel test 5 grup, Al 4 grup → yalnız **126 / 35** farklı
    çoklu küme; GA kaba.
- **C2 — LightGBM'e karşı:** A_sel − L0: ≥ +0.05 "üstün", ≥ −0.05 "rekabetçi",
  aksi "geride". **Üretim modeli yine LightGBM kalır.**
- **C3 — unutma (BİRİNCİL):** değerlendirme **adım 2 (Al) sonrası**; j ∈ {Si,
  Steel}; düşüş_j = R²_test_j(kendi adımı) − R²_test_j(adım 2). Si'nin "kendi
  adımı" = ön-eğitim modeli, Steel'inki = adım 1 modeli (aynı kol zinciri).
  **Geçme:** A_sel için **her iki j'de** düşüş ≤ 0.05 **VE her iki j'de** A1
  düşüşü > A_sel düşüşü. Geçmezse "**unutma önlenemedi**". A_sel = A1 seçilirse
  ikinci koşul tanım gereği sağlanamaz → C3 "**A_sel = A1, unutma önleme
  kıyaslanamaz**" olarak raporlanır.
- **C4 — sağlamlık:** ıraksama **seed düzeyinde**, final test tahminlerinde,
  yerelde puanlanır: seed başına test R² < −1 olan seed'ler; oran = ıraksak
  (kol, adım, malzeme, seed) / toplam ≤ %2 (A_sel kolu için ayrıca raporlanır).
  neg_frac = 0. Tolerans-düzeltilmiş R² (`transfer_common.metrics` içindeki
  adj_r2; tolerans 0.8 µm, `MEASUREMENT_TOLERANCE_UM`) > 0 (A_sel).

**Unutma metrikleri:** R²_j(t) matrisi; F_j = R²_test_j(kendi adımı) −
R²_test_j(adım 2); BWT = −ortalama_j F_j, j ∈ {Si, Steel}; FWT_t = R²_t(A_sel) −
R²_t(A0).

**Çoklu karşılaştırma:** 2 malzeme × 3 birincil karşılaştırma (P1 A_sel vs A0,
P2 vs L0, P3 vs A1). Bootstrap GA sıfırı kesiyorsa sonuç "**kırılgan**" etiketiyle
raporlanır.

**Ti:** zero-shot (Al adımı sonrası model) ve Ti fine-tune — **yalnız betimleyici**
(§2).

**Metrikler:** `transfer_common.metrics` (pooled R², RMSE, MAE, adj R², tol_acc) +
neg_frac, µm uzayında.

## 10. Colab akışı

**Yerelde:** `scripts/continual_build_payload.py` → `colab_payload_continual/`:
`points.csv` (etiketsiz; malzeme özellikleri de burada, ayrı bir "properties"
dosyası yok), `labels_dev.csv`, `continual_grid.json`, replay,
`smoke_reference.csv`, `continual_train.py` (**tek kaynak**), README,
`MANIFEST.sha256` + git_commit. Birim testler: `scripts/test_continual_train.py`.

**Colab:** `notebooks/continual_colab.ipynb`:

1. torch **2.14.1** pin (kurulamazsa kurulan sürüm kaydedilir).
2. Manifest doğrulama.
3. Determinizm: seed, `use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG`,
   TF32 kapalı.
4. `--phase smoke` — yerel ile eşdeğerlik (G0). **G0 kapısı engelleyicidir;**
   `G0_OVERRIDE` yalnız açıkça ayarlanırsa ve override kayda geçerse kullanılır.
5. `--phase select` — valid metrikleri + `selected_config.json`.
6. `--phase final` — seçim dosyasının sha'sı commit'li olanla **eşleşmeli**; test
   tahminleri üretir, **metrik YOK.** Notebook'ta `RUN_FINAL = False` guard'ı
   vardır; final hücresi bilinçli olarak açılmadan çalışmaz.

Çıktılar indirilir ve `scripts/continual_verify_outputs.py` ile doğrulanır.

## 11. Commit sırası

1. **1a:** bu ön-kayıt + kod + bölmeler + notebook (+ test etiketleri yerel
   dosya); **tahmin YOK.**
   **1b:** temiz ağaçta **yeniden kurulan payload** (MANIFEST `git_commit` = 1a,
   `git_dirty` = False).
2. Seçim fazı çıktıları (**seçim donar**).
3. Final test tahminleri + LightGBM test tahminleri, **metriksiz** (temiz
   worktree, `git_dirty` = False).
4. Yerelde **tek seferlik** puanlama `scripts/continual_eval.py` (`--force` yok) +
   sonuç bölümü.
5. **Faz 2:** few-shot eğrisi (k ∈ {1, 2, 3, 5, tümü} grup × 20 tekrar); Si → Al →
   Steel → Ti sıra duyarlılığı — betimleyici, aynı disiplin.

Sıra `git log` ile doğrulanabilir.

## 12. Kapsam dışı

- Üretim modeli **LightGBM kalır** (K4 yeniden açılmaz).
- `transfer_mtnn_*.py` ve eski `colab_payload/` **değişmez.**
- Büyük HPO yok.
- `material_properties` değiştirilmez.

## 13. Riskler

- **Test küçük** (12–17 nokta) → bootstrap zorunlu, GA geniş olacak.
- Küçük valid'de aşırı uyum (seçim gürültüsü).
- **Ti ekstrapolasyonu** (§4.3).
- **Log hedef bias'ı:** exp geri dönüşümü ortalamayı hafif düşük tahmin edebilir;
  lineer µm ablasyonu raporlanır.
- Colab ortam farkı (GPU/CPU sayısal fark) — G0 eşdeğerlik eşikleri.
- **Replay ağırlığı ölçekleme:** küçük malzeme dev'i Si'den çok küçük; etkin
  λ_rep loglanır (§7).

## 14. Aşamalar

| # | Aşama | Durum |
|---|---|---|
| 0 | Bölmeler (`freeze_continual_splits.py`, `verify_continual_splits.py`) | **tamamlandı** (commit bekliyor) |
| 1 | Ön-kayıt (bu belge) | **tamamlandı** |
| 2 | Eğitim kodu + birim testler | **tamamlandı** |
| 3 | Payload + notebook + smoke eşdeğerliği (G0) | **kısmen** (Colab smoke bekliyor) |
| 4 | Seçim fazı (valid, G1, seçim donar) | bekliyor |
| 5 | LightGBM tabanları (L0–L2) | bekliyor |
| 6 | Final tahminler, METRİKSİZ commit | bekliyor |
| 7 | Puanlama (`continual_eval.py`) + sonuç bölümü | bekliyor |
| 8 | Faz 2 (few-shot eğrisi, sıra duyarlılığı) | bekliyor |

## 15. Ek (27.11.2026): G0 eşdeğerlik sonucu ve override — SEÇİM FAZINDAN ÖNCE

Colab'da `--phase smoke` (hücre 6) koşuldu. Seçim fazı (`--phase select`) henüz
koşulmadı; bu ek, seçim sonuçları görülmeden yazılıp commit edilir.

| Cihaz | max\|Δ\| µm sütunları | max\|Δ\| r2 | Eşik | Sonuç |
|---|---|---|---|---|
| Colab CPU (x86, Python 3.13) | 1.152e-04 | 1.146e-05 | 1e-4 µm | **KALDI (kıl payı)** |
| Colab GPU (CUDA) | 5.395 | 0.786 | 1e-2 µm | **KALDI** |

- **CPU farkı platform kaynaklı ve pratikte önemsiz:** referans Mac ARM'da (Python
  3.12.7) üretildi, Colab x86'da; kayan nokta işlemleri platformlar arası bit-aynı
  değildir. 1.15e-4 µm, ölçüm toleransının (0.8 µm) ~1/7000'i. §9 G0'daki 1e-4 µm
  eşiği aynı platform varsayımıyla konmuştu.
- **GPU farkı eşdeğerlik değil, farklı bir koşudur** (CUDA'da rastgele sayı üretimi
  ve çekirdekler farklı; valid R² değerleri belirgin değişiyor). Bu nedenle
  **GPU KULLANILMAZ.**
- **Karar:** seçim ve final fazları **Colab CPU çalışma zamanında** koşulur;
  `G0_OVERRIDE = True` (çıktıların `env.json`'unda `g0_override = true` olarak kayıtlı).
  G0'ın öteki maddeleri (bölme yeniden üretimi, grup kesişimi, payload'da test etiketi
  yok, manifest sha) geçerli ve değişmedi.
- **Görülenler (şeffaflık):** smoke'un 50 epoch'luk valid R² değerleri (CPU ve GPU)
  bir kez daha konsolda görüldü; §2'deki not geçerli — bunlar hiçbir tasarım veya
  seçim kuralını etkilemedi.

## 16. SONUÇ (27.11.2026): G1 GEÇMEDİ — final koşulmadı, test açılmadı

Seçim fazı Colab CPU'da `bc18eef` paketiyle tam modda koşuldu (10 seed × 3 rotasyon);
çıktılar `results/continual/select/` (commit 2), `continual_verify_outputs.py` PASS
26/26, A_sel bağımsız yeniden hesapla aynı.

**G1 (§9):** Si ön-eğitimi seçilen config (dropout 0.2, wd 0.05) 3-rotasyon ortalama
valid R² = **0.464 < 0.60 → GEÇMEDİ.** Dört config: 0.450 / 0.449 / 0.463 / 0.464.

**Ön-kayıt gereği:** final fazı KOŞULMAZ, test etiketlerine (201 nokta) DOKUNULMAZ,
C1–C4 DEĞERLENDİRİLMEZ. Test kümesi el değmemiş kalır ve yeni bir ön-kayıtla
kullanılabilir.

### 16.1 Valid sonuçları (YALNIZ BETİMLEYİCİ — karar kuralı yok)

3-rotasyon ortalama valid R² / eski malzemelerde maksimum düşüş:

| Kol | Steel (adım 1) | Al (adım 2) | Ti (adım 3) | Kısıt (adım 1 / 2) |
|---|---|---|---|---|
| A0 sıfırdan | **0.709** | **0.399** | 0.699 | uygulanmaz |
| A1 tam fine-tune | 0.700 / 0.076 | 0.089 / 0.054 | 0.695 / 0.397 | ✗ / ✗ |
| A2 gövde donuk | 0.622 / 0.066 | 0.038 / 0.007 | 0.447 / 0.226 | ✗ / ✓ |
| A3 adapter | 0.604 / 0.375 | 0.088 / 0.106 | 0.491 / 0.816 | ✗ / ✗ |
| **A4 replay + L2-SP** | 0.693 / 0.024 | 0.326 / 0.038 | 0.696 / −0.016 | ✓ / ✓ |
| A5 joint (tavan) | 0.671 / −0.019 | −0.127 (ıraksama bayrağı) | 0.674 / −0.034 | — |
| A6 EWC | 0.699 / 0.037 | 0.077 / 0.057 | 0.686 / 0.218 | ✓ / ✗ |

**A_sel = A4** (skor 0.510; iki adımda kısıtı sağlayan tek aday) — yalnız kayıt.

Gözlemler (betimleyici, hipotez üretir, sınamaz):
- Zayıf Si ön-eğitimiyle, sıfırdan eğitim (A0) Steel ve Al valid'de transfer
  kollarından iyi ya da eşit.
- Unutmayı kısıt içinde tutan tek yöntem replay + L2-SP (A4); tam fine-tune, adapter
  ve EWC kısıtı aşıyor.
- Al tüm kollarda zor (en iyi 0.40); joint eğitim Al'de ıraksama gösteriyor.

### 16.2 Sonraki adım (yeni ön-kayıt gerektirir)

G1'in neden geçmediği yalnız valid verisiyle teşhis edilecek: aynı grup bölmelerinde
LightGBM'in Si valid R²'si. ~0.45 ise neden bölmenin katılığı (process_4/5'teki
nokta-bazlı bölmeler sızıntıyla şişmiş olabilir) ve 0.60 eşiği bu bölme için
gerçekçi değildi; belirgin şekilde yüksekse neden NN tasarımı. Eşik bu ön-kayıt içinde
SONRADAN DÜŞÜRÜLMEZ; yeni tasarım yeni ön-kayıtla yapılır.

## 17. Ek (27.11.2026): KULLANICI KARARI — G1'e rağmen tam koşu (KEŞİFSEL), test PUANLANMADAN önce

Kullanıcı, G1 geçmemesine rağmen final fazının koşulup test setinin bir kez
puanlanmasına AÇIKÇA karar verdi ("test açılsın"; test setinin bu koşudan sonra temiz
hold-out olmayacağı kendisine bildirildi). Bu, §9 G1 kuralından **bilinçli sapmadır**;
sonuçlar ön-kayıtlı karar DEĞİL, **KEŞİFSEL** olarak raporlanır.

Sabitlenenler (test görülmeden):
- **Seçim:** commit'li `results/continual/select/selected_config.json` (e7bc93f) —
  A_sel = A4; kol-içi config'ler değişmez; log hedef + Huber (bc18eef kodu).
  §16 sonrası keşifsel denemeler (lineer hedef, tanı) bu koşuya GİRMEZ.
- **Kod:** `bc18eef` paketi, temiz worktree, yerel CPU (§15: platform farkı ≤1.2e-4 µm).
- **Tabanlar:** L0 (LightGBM malzeme başına [log v, pass, P]), L1 (havuz [log ζ, pass]),
  L2 (havuz [log ζ, log Fo, pass]), FIXED_PARAMS/FIXED_ROUNDS, dev'in tamamıyla.
- **Puanlama:** §9 C1–C4 aynen ama BETİMLEYİCİ (eşikler, eşleşik grup-bootstrap
  2000 / seed 20261127 / persentil %95, unutma matrisi, BWT, FWT, seed düzeyi
  ıraksama). Ti tüm durumlarda betimleyici.
- **Sıra:** (1) bu ek; (2) final + LightGBM test tahminleri METRİKSİZ commit;
  (3) değerlendirme script'i sonuç görülmeden commit; (4) tek koşu puanlama + sonuç.
- Bu koşudan sonra `results/continual_test_labels.csv` artık temiz bir hold-out DEĞİLDİR.
