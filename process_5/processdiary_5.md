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
