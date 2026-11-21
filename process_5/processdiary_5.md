# Process Diary 5 — MTNN keşifsel hiperparametre optimizasyonu (ÖN-KAYIT)

**Tarih:** 13 Kasım 2026
**Önceki tur:** [../process_4/processdiary_4.md](../process_4/processdiary_4.md)

**NOT:** Bu belge bir **ön-kayıttır (pre-registration)**. Arama sonuçları üretilmeden
ÖNCE yazıldı; içindeki hiçbir sayı, eşik, config veya karar kuralı sonuçlar
görüldükten sonra DEĞİŞTİRİLMEYECEK. process_4'e ek bölüm değil, ayrı bir dosyadır:
"K3'ü yeniden açmıyoruz" ayrımını yapısal olarak görünür kılmak için.

## 1. Amaç ve kapsam dışı

**Soru:** Ön-kayıtlı multi-task NN (MTNN) config'i optimize edilirse ne kadar
iyileşir? (process_3'te iki kez hiperparametre sızıntısı yaşandığı için process_4'te
MTNN config'i ön-kayda alınıp sabit tutulmuştu; hiç optimize edilmedi.)

**Kapsam dışı:**
- **K3 ve K4 kararları yeniden AÇILMAZ.** Bu ayrı bir sorudur: "optimize edilmiş bir
  MTNN ne kadar iyi olabilir?" Üretim modeli LightGBM'dir (Steel R²=0.807); en iyi
  NN şimdilik 0.765.
- **λ ve embed_dim aranmaz.** Silicon-only aramada tanımsızdır: λ Steel kaybının
  ağırlığıdır, embedding malzemeler arası ayrım içindir.
- **Early stopping mekanizma olarak yoktur.** process_3'te zararlı çıkmıştı (MLP
  219 epoch'ta durunca R²=0.516, 2000 epoch'a izin verilince 0.660). Epoch yalnızca
  sabit bir hiperparametre olarak aranır.
- Dondurulmuş split'ler, `make_features`, ölçekleme protokolü, Huber δ=1, AdamW +
  cosine ve 10 bağımsız init sabittir.
- **Ağırlık değil, hiperparametre transfer edilir.** Aşama 6'da Steel modeli sıfırdan
  eğitilir.

**Tasarım:** Arama **yalnız Silicon'da** yapılır; Steel'in 44 noktası arama boyunca
hiç okunmaz. Bulunan tek config Aşama 6'da Steel transferine uygulanır (tek seferlik
hold-out değerlendirmesi, **yalnız V3 Joint** varyantı). Arama **random search**'tür,
sabit RNG tohumlu; Optuna/TPE bilinçli olarak kullanılmaz (adaptif arama config
listesini önceden sabitlemeyi imkânsız kılar ve ön-kaydı zayıflatır).

## 2. Kıyas tabanları (ikisi ayrı ayrı anılacak)

- **0.6694 — ön-kayıtlı config'in Silicon-ONLY CV R²'si.** Bu görevin kıyas tabanıdır.
  Hiçbir CSV'de kayıtlı değildir (ad-hoc kontroldü); arama hattının ilk işi onu
  config #0 olarak yeniden üretmektir (Aşama 4). Gerçek taban, config #0'ın o koşuda
  ÖLÇÜLEN değeridir.
- **0.6734 — V3 Joint'in (Silicon+Steel birlikte) Silicon R²'si**
  (`results/mtnn_steel_transfer.csv`, "3) B2-a Joint"; Steel pooled R²=0.7487). Taban
  DEĞİLDİR. G0 regresyon kapısında referans olarak kullanılır.

Raporlarda iki sayı ayrı ayrı belirtilir.

## 3. Arama uzayı

Tohum: `numpy.random.default_rng(20261113)` (`scripts/mtnn_hpo_space.py` içinde
sabit). Liste `results/mtnn_hpo_configs.csv`'e yazılır ve DONDURULUR.

| Parametre | Değerler | Gerekçe |
|---|---|---|
| hidden | {32, 64, 128, 256} | Ön-kayıt 64; daha geniş ağ underfit hipotezini sınamak için kapasite artırır, 32 küçük yön kontrolüdür |
| depth | {2, 3} | Ön-kayıt 2; 3 kapasite/ifade gücü ekler (veri ~500 satır, daha derin anlamsız) |
| dropout | {0.0, 0.05, 0.1, 0.2, 0.3} | Ön-kayıt 0.3; aşırı düzenlileştirme hipotezi için düşük değerlere açıldı |
| weight_decay | {1e-4, 1e-3, 1e-2, 0.05, 0.1} | Ön-kayıt 0.05; aynı hipotez için alt değerler, 0.1 üst kontrol, log-aralıklı alt değerler |
| lr | {3e-4, 1e-3, 3e-3} | Ön-kayıt 1e-3 ortada; cosine ile birlikte iki yönde yarım-dekad |
| epochs | {500, 1000, 1500, 3000} | Ön-kayıt 1500; underfit hipotezi nedeniyle 3000'e kadar; early stopping yok, epoch sabit hiperparametre |
| batch_size | {32, 64, 128} | Full-batch→mini-batch tek başına 0.574→0.67 kazandırmıştı; adım sayısı etkisi sistematik taranır |
| activation | {SiLU, Tanh} | Pürüzsüz fonksiyon yaklaşımı için iki doğal aday (ReLU türevleri parçalı-lineer, bu veri için uygunsuz) |

**Gerekçe notu (hipotez, sonuç beklentisi değil):** Ön-kayıtlı config **underfit**
(aşırı düzenlileştirilmiş) olabilir, overfit değil. Dayanak: aynı veride LightGBM
0.7413, TabPFN 0.7806, ön-kayıtlı MTNN Silicon-only (0.6694); ayrıca full-batch→mini-batch geçişi tek başına 0.574→0.67 kazandırmıştı.
Bu yüzden uzay düşük dropout / düşük wd / daha çok kapasite+epoch yönüne açıldı.

**Sabitler:** λ=4, embed_dim=8, Huber δ=1.0, AdamW + CosineAnnealingLR(T_max=epochs),
10 bağımsız init (seed 0-9), `lam_mode="epoch_normalized"`.

**Config listesi:** `config_id=0` ön-kayıtlı taban config'tir (elle eklenir, rastgele
değil): hidden=64, depth=2, dropout=0.3, weight_decay=0.05, lr=1e-3, epochs=1500,
batch_size=64, activation=silu. `config_id` 1-63 rastgele çekilir; tekrar eden
çekimler (taban dahil) elenir. Toplam 64 satır (taban + 63 rastgele).

## 4. Bütçe

64 config (taban dahil) + gürültü-tabanı koşuları (taban config'in 3 bağımsız init
bloğu) + ilk 3 config'in taze-init yeniden skoru. 4 süreç paralel CPU, her süreçte
`torch.set_num_threads(2)`. Tahmini ~2.5 saat.

## 5. Sızıntı yargısı (iki iddia ayrı)

1. **Steel iddiası: sızıntı yok.** Seçim sinyali tamamen Silicon'dan gelir; Steel
   arama boyunca hiç okunmaz; Aşama 6 tek seferlik meşru hold-out kullanımıdır.
   process_3'teki hatadan (Steel hiperparametrelerinin 44 noktanın tamamı üzerinden
   seçilmesi) yapısal olarak farklıdır.
2. **Silicon iddiası: winner's curse VAR.** 64 adaydan maksimum alınıyor; tahmini
   yanlılık +0.02–0.05. Nested CV YAPILMAZ (5 kat maliyet, yalnız ikincil sayıyı
   düzeltir, Steel R²'yi etkilemez). Yerine iki zorunlu önlem:
   - **(a)** Raporlanan Silicon R² `selection_biased=True` etiketiyle verilir ve
     LightGBM/TabPFN Silicon kıyas tablosuna KONMAZ.
   - **(b)** İlk 3 config bağımsız init bloğuyla (seed 10-19; arama 0-9 kullanır)
     yeniden skorlanır, nihai sayı bu taze skordan alınır.

## 6. Kabul kriterleri

- **G0 (kapı) — iki parçalı:**
  - **G0a (birincil kapı):** Genişletilmiş `transfer_mtnn_model.py`, eski sürümle
    (`git show ad50f4e:scripts/transfer_mtnn_model.py`) varsayılan argümanlarla
    **bit-bit aynı** tahmin üretmeli (fold0/seed0 Joint; tolerans 0.0). Ölçülen:
    maks fark 0.0, GEÇTİ. Geçmezse hiçbir şey koşulmaz.
  - **G0b (ikincil, bilgi amaçlı):** `results/mtnn_steel_transfer.csv`'deki V3 Joint
    satırı (Silicon 0.6734 / Steel 0.7487; 0.6734 V3 Joint'in Silicon R²'sidir,
    kıyas tabanı (0.6694) DEĞİLDİR) **≤1e-6 R²** içinde yeniden üretilmeli. Ölçülen: Silicon
    9.6e-09, Steel 1.7e-08, GEÇTİ.
  - **G0 değişiklik kaydı (şeffaflık):** G0 toleransı, arama başlatılmadan önce,
    ölçüm aracının çözünürlüğü gerekçesiyle yeniden tanımlandı; sonuçlara bakılarak
    değil. Orijinal kriter (V3 Joint satırını 1e-9 içinde yeniden üretmek) referans
    CSV'nin kendi hassasiyetinin altındaydı: ölçülen farklar 9.6e-09 / 1.7e-08 idi.
    Fark genişletmeden kaynaklanmıyor: eski ve yeni modül bit-bit aynı; sonuç torch
    2.11 / 2.14 ve 1/2/4 thread için değişmiyor (kalan fark referans CSV'nin float32
    koşusundan). Kontrol: `scripts/mtnn_g0_check.py`.
- **G1 (Silicon'da kazanç):** Taban = config #0'ın ölçülen Silicon-only CV R²'si.
  - **G1a:** seçilen config'in taze-init Silicon CV R² ≥ taban + Δ, burada
    **Δ = max(0.03, 4·σ_init)**; σ_init, taban config'in 3 bağımsız init bloğuyla
    ölçülen koşular-arası std'sidir (sonuçlar görülmeden ölçülür).
  - **G1b:** iyileşme 5 fold'un en az 4'ünde aynı işaretli.
  - **G1c:** herhangi bir fold'da R²<0 olan config "ıraksak" sayılır, raporlanır ama
    seçilemez.
- **G2 (Steel'de değer, Aşama 6):** Seviye 1 = Steel pooled R² > 0.765 (şimdiye kadarki
  en iyi NN); Seviye 2 = ≥ 0.789 (TabPFN steel-only); Seviye 3 = ≥ 0.807 VE
  tolerans-düzeltilmiş ≥ 0.822. **Seviye 3'e ulaşılsa bile K3 "geçmedi" olarak kalır
  ve üretim modeli LightGBM'dir; Seviye 3 yalnızca "ayrı bir ön-kayıtla temiz bir
  doğrulama turu hak ediyor" sonucunu doğurur.**
- **G3 (sağlamlık):** Optimize config'in ıraksak koşu ve negatif derinlik tahmini
  oranları, ön-kayıtlı config'inkinden kötü olmamalı (B.2 referansı: MTNN-joint %0.63
  negatif, 6/650 ıraksak).

## 7. Dallanma kuralı

G1 geçmezse DUR. Sonuç şöyle raporlanır: *"64 konfigürasyonluk sızıntısız bir arama,
ön-kayıtlı config'in Silicon'da anlamlı şekilde iyileştirilebilir olmadığını
gösteriyor; dolayısıyla K3'ün negatif sonucu bir ayar artefaktı değildir."* Bu
savunucu bir bulgudur ve K3/K4'ü güçlendirir.

## 8. Aşamalar

1. Ön-kayıt (bu belge). 2. Config listesini dondur (`scripts/mtnn_hpo_space.py`,
`results/mtnn_hpo_configs.csv`). 3. Model modülünü geriye-uyumlu genişlet + G0
(`scripts/transfer_mtnn_model.py`, `scripts/mtnn_g0_check.py`). 4. Arama (config #0
yeniden üretimi, σ_init, 64 config; Silicon-only). 5. Seçim + taze-init yeniden skor
(G1, G3). 6. Steel transferi (yalnız V3 Joint, G2).

---

# SONUÇLAR

**Tarih:** 14 Kasım 2026. Yukarıdaki §1–8 ön-kayıttır ve bu bölüm yazılırken
değiştirilmemiştir (`git log -p process_5/processdiary_5.md`, ilk kayıt `7c61ab5`).

## 9. Aşama 4 — Arama koşusu

`scripts/mtnn_hpo_silicon.py`. 64 config × 5 fold × 10 init = 3200 model eğitimi,
4 paralel süreç (`torch.set_num_threads(2)`), yaklaşık 3 saat.
Çıktılar: `results/mtnn_hpo_silicon.csv` (config başına tüm hiperparametreler,
fold-ortalama Silicon CV R², 5 fold'un tek tek R²'si, RMSE, tolerans doğruluğu,
ıraksama bayrağı), `results/mtnn_hpo_silicon_noise.csv` (gürültü tabanı),
`results/mtnn_hpo_silicon_predictions.csv` (config #0 + en iyi 3'ün nokta bazlı
tahminleri).

### 9.1 Kıyas tabanı ve gürültü tabanı

Config #0 (ön-kayıtlı config) üç bağımsız init bloğuyla koşuldu — **arama
sonuçlarına bakılmadan önce**, ön-kayıt §6'da yazıldığı gibi:

| init bloğu | seed | Silicon-only CV R² |
|---|---|---|
| 0 | 0–9 | 0.669748 |
| 1 | 10–19 | 0.669631 |
| 2 | 20–29 | 0.670319 |

- **Taban = 0.6697** (blok 0, aramanın kullandığı blok). Ön-kayıtta anılan ad-hoc
  değer 0.6694 idi; yeniden üretim onu 4. ondalıkta doğruladı.
- **σ_init = 3.68e-04** (ddof=1). 10 init üzerinden ortalama alındığı için
  koşular-arası dağılım çok dar.
- **Δ = max(0.03, 4·σ_init) = 0.0300** — taban değer bağlayıcı oldu (4σ = 0.0015).
- **G1a eşiği = 0.6697 + 0.0300 = 0.6997.**

### 9.2 64 config'in dağılımı

| | Silicon-only CV R² |
|---|---|
| en iyi (config #18) | 0.6870 |
| taban (config #0) | 0.6697 — sıralama **21/64** |
| medyan | 0.6623 |
| IQR | 0.6402 – 0.6755 |
| en kötü (config #41) | 0.4989 |

Tabanı geçen 20 config, tabanın altında kalan 43 config. **Iraksak config yok**
(hiçbir fold'da R² < 0) — G1c tetiklenmedi.

En iyi 5 (hepsi `depth=2`):

| config | hidden | depth | dropout | wd | lr | epochs | batch | act | R² |
|---|---|---|---|---|---|---|---|---|---|
| 18 | 256 | 2 | 0.20 | 1e-2 | 1e-3 | 1000 | 64 | silu | 0.6870 |
| 37 | 64 | 2 | 0.00 | 0.1 | 1e-3 | 3000 | 128 | silu | 0.6863 |
| 23 | 128 | 2 | 0.30 | 1e-4 | 1e-3 | 1500 | 32 | silu | 0.6848 |
| 32 | 128 | 2 | 0.10 | 0.1 | 3e-3 | 1500 | 128 | silu | 0.6845 |
| 30 | 128 | 3 | 0.10 | 1e-3 | 1e-3 | 1000 | 128 | tanh | 0.6829 |

En kötü 3'ün ortak paterni: `depth=3` + `dropout=0.0` + `lr=3e-3` (config 41, 46, 31).

## 10. Aşama 5 — Seçim ve taze-init yeniden skor (G1)

Ön-kayıt §5(b) uyarınca ilk 3 config, aramanın hiç kullanmadığı init bloğuyla
(seed 10–19) yeniden skorlandı:

| config | arama skoru (seed 0–9) | taze-init (seed 10–19) | seçim yanlılığı | tabana kazanç | G1a (≥0.6997) | G1b (≥4/5 fold) | G1c |
|---|---|---|---|---|---|---|---|
| 18 | 0.6870 | **0.6868** | 0.0002 | +0.0170 | **✗** | 5/5 ✓ | ✓ |
| 37 | 0.6863 | 0.6858 | 0.0006 | +0.0160 | **✗** | 4/5 ✓ | ✓ |
| 23 | 0.6848 | 0.6828 | 0.0020 | +0.0131 | **✗** | 4/5 ✓ | ✓ |

**G1 GEÇMEDİ.** G1b ve G1c geçti; **G1a üç config için de geçmedi** — en iyi taze
skor eşiğin 0.0130 altında. Kazanç gerçek ve tutarlı (5/5 fold'da aynı işaretli,
seçim yanlılığından arınmış), ama ön-kayıtta "anlamlı" için çizilen çizginin
yarısından az: +0.0170 < +0.0300.

Yan bulgu — **winner's curse tahmini fazla kötümsermiş.** Ön-kayıt §5(2) yanlılığı
+0.02–0.05 tahmin ediyordu; ölçülen **0.0002–0.0020**, yani iki mertebe küçük.
Sebep: (a) her config zaten 10 bağımsız init üzerinden ortalanıyor, bu seçim
sinyalindeki gürültüyü büyük ölçüde siliyor; (b) manzara zirvede düz, dolayısıyla
"maksimumu seçmek" gürültü değil gerçek bir sıralama yakalıyor. Bu, yöntemin
kendisi hakkında bir bulgudur; G1 hükmünü değiştirmez (yanlılık sıfır olsaydı bile
kazanç 0.0170'te kalıyor).

Secondary metrikler aynı yönde ve aynı ölçekte küçük: RMSE 3.864 → 3.762 µm,
±0.8 µm tolerans doğruluğu 0.2294 → 0.2396.

## 11. Hiperparametre manzarası — ön-kayıtlı hipotezin çürütülmesi

Ön-kayıt §3'te uzay açık bir hipotezle açılmıştı: *"Ön-kayıtlı config underfit
(aşırı düzenlileştirilmiş) olabilir, overfit değil … bu yüzden uzay düşük dropout /
düşük wd / daha çok kapasite+epoch yönüne açıldı."* 64 config'in sonucu bu
hipotezi desteklemiyor:

| parametre | Spearman ρ (R² ile) | p | yorum |
|---|---|---|---|
| **depth** | **−0.332** | **0.007** | tek anlamlı etki: depth=3 zarar veriyor (ort. 0.640 vs 0.663) |
| lr | −0.208 | 0.099 | 3e-3 çok yüksek (ort. 0.631 vs 0.661 @1e-3) |
| dropout | +0.192 | 0.128 | **daha fazla** düzenlileştirme hafifçe daha iyi |
| weight_decay | +0.113 | 0.376 | aynı yönde, pozitif |
| epochs | −0.092 | 0.471 | 3000 epoch 1000'den kötü |
| hidden | +0.041 | 0.748 | kapasitenin etkisi yok (32→256 ort. fark 0.016) |
| batch_size | −0.000 | 1.000 | etkisiz |

Yani düzenlileştirme katsayıları **pozitif**, kapasite ve epoch nötr/negatif:
ağ underfit değildi. Tek gerçek kazanç ekseni `depth=2`'de kalmak ve `lr=3e-3`'ten
kaçınmak — ön-kayıtlı config ikisini de zaten yapıyordu. `activation` fark
yaratmıyor (silu 0.6523 vs tanh 0.6519 ortalama).

Bu, ön-kayıtlı config'in neden 21/64 sırada olmasına rağmen en iyiden yalnızca
0.017 geride olduğunu açıklıyor: manzara zirvede düz, aşağı yönde ise derin
(0.4989'a kadar). Arama ağırlıklı olarak *kötüleştirme* buldu.

## 12. Karar — ön-kayıt §7 dallanma kuralı uygulandı

G1 geçmediği için **DURULDU. Aşama 6 (Steel transferi, V3 Joint) koşulmadı**; G2 ve
G3 değerlendirilmedi (tanım gereği Aşama 6'ya bağlıydılar). Steel'in 44 noktası bu
turda hiç okunmadı — ön-kayıt §5(1)'deki sızıntısızlık iddiası baştan sona korundu
ve tek seferlik hold-out hakkı **harcanmadan** duruyor.

Ön-kayıtta yazılı sonuç ifadesi aynen geçerlidir:

> *64 konfigürasyonluk sızıntısız bir arama, ön-kayıtlı config'in Silicon'da anlamlı
> şekilde iyileştirilebilir olmadığını gösteriyor; dolayısıyla K3'ün negatif sonucu
> bir ayar artefaktı değildir.*

Bu savunucu bir bulgudur. process_4'te K3'ün geçmemesine ("MTNN Steel'de LightGBM'i
geçemedi") karşı en doğal itiraz *"config'i ön-kayda alıp hiç optimize etmediniz,
belki ayar sorunuydu"* idi. Artık ölçülmüş cevabı var: MTNN'in Silicon'daki ~0.67
tavanı bir ayar artefaktı değil, mimari/veri kaynaklı. Kıyas için aynı veride
LightGBM 0.7413, TabPFN 0.7806 — yani optimize edilmiş MTNN'in en iyi hâli (0.6868)
bile LightGBM'in 0.055 gerisinde.

**Üretim modeli LightGBM olarak kalır.** K3 "geçmedi", K4 değişmedi.

## 13. Raporlama kısıtı

Ön-kayıt §5(a) uyarınca: bu bölümdeki Silicon R² değerleri
**`selection_biased=True`** rejiminde üretilmiştir (64 adaydan maksimum) ve
LightGBM/TabPFN Silicon kıyas tablosuna **konmaz**. Taze-init yeniden skoru
yanlılığı ölçtü ve küçük buldu (≤0.002), ama bu ölçüm config seçiminden *sonra*
yapıldığı için etiket kaldırılmıyor. Tabloya girmeye uygun tek sayı, hiçbir seçim
sürecinden geçmemiş olan ön-kayıtlı config'in değeridir: **0.6697**.

## 14. Açık kalanlar

- **Steel hold-out hakkı harcanmadı.** İleride mimari olarak farklı (ayar değil)
  bir NN denenirse, Aşama 6 ayrı bir ön-kayıtla hâlâ kullanılabilir.
- **Fiziksel-özellik tabanlı mimari** denenmedi. Bu turun bulgusu (tavan ayar
  kaynaklı değil, mimari kaynaklı) bu yönü güçlendiriyor:
  `Optical-Thermal Properties of Processed Materials.xlsx`'teki soğurma/difüzivite
  değerlerini embedding yerine doğrudan girdi yapmak, öğrenilmiş malzeme
  embedding'inden farklı bir hipotezdir.
- **TabPFN Silicon üretim modeli olarak** (K1 geçmişti, 0.7806 > 0.7413) hâlâ
  değerlendirilmedi — process_4'ten devreden açık kalem.
