# Process Diary 6 — Titanyum: malzemeler arası zero-shot genelleme (ÖN-KAYIT)

**Tarih:** 21 Kasım 2026
**Önceki tur:** [../process_5/processdiary_5.md](../process_5/processdiary_5.md)

**NOT:** Bu belge bir **ön-kayıttır (pre-registration)**. Titanyum üzerinde hiçbir
model tahmini üretilmeden ÖNCE yazıldı; içindeki hiçbir eşik, formül, özellik kümesi
veya karar kuralı sonuçlar görüldükten sonra DEĞİŞTİRİLMEYECEK.

## 1. Neyin testi

Bölüm 20'de yazıldığı gibi: mevcut modellerde malzeme farkı öğrenilen bir embedding
ile kodlanıyor; model Steel'i yalnızca "id=1" olarak biliyor. **İki malzemeyle
fiziksel-özellik tabanlı bir model kurulamaz** — altı özellik ve iki malzeme (iki
nokta) varken model hangi özelliğin etkili olduğunu ayırt edemez. Üçüncü malzeme bu
kapıyı açıyor.

**Test:** Silicon + Steel'den öğren, **Titanyum'u hiç ölçmeden** tahmin et. Bu,
bildiri özetindeki *"scalable framework across different materials"* iddiasının
doğrudan kanıtıdır. Mevcut referans: Silicon modeli Steel'e uygulandığında
R² = −0.2173 (`results/steel_transfer_comparison.csv`, Bölüm 17) — yani malzeme-kör
zero-shot tamamen başarısız.

Titanyum **tek kullanımlık bir hold-out'tur.** Bir kez tahminle karşılaştırıldıktan
sonra temiz zero-shot testi bir daha mümkün değildir. Bu yüzden tüm kollar **tek
seferde** koşulur, tahminler karşılaştırmadan önce commit edilir.

## 2. Şeffaflık: bu ön-kayıt yazılırken Titanyum'un nesi görüldü

Dürüstlük gereği açıkça kayda geçiyor. 21.11.2026'da veri dosyasını doğrulamak için
**Titanyum'un ölçülen derinlik değerleri görüldü**: 63 nokta, 2.6–51.0 µm, ortalama
22.2 µm, ve hız × pass pivot tablosunun tamamı. Ayrıca Steel ile ortak 43 noktada
iki malzemenin derinlikleri yan yana görüldü.

- **Görülmeyen / yapılmayan:** hiçbir model Titanyum'a uygulanmadı, hiçbir tahmin
  üretilmedi, hiçbir hata metriği hesaplanmadı.
- **Bunun testin kanıt değerine etkisi:** ham etiketleri görmek, tahmin üreten
  mekanizmayı etkilemez (modeller Titanyum'u eğitimde hiç görmeyecek), ama
  *tasarım seçimlerini* etkileyebilir. Bu riski sınırlamak için §4'teki özellik
  kümeleri ve §5'teki eşikler, Titanyum'a dair hiçbir model çıktısı yokken burada
  sabitleniyor ve commit ediliyor.
- **Bu bir ihlal değil, kaçınılmaz bir adımdır:** dosyanın şemasını, eksik veri
  durumunu ve mevcut benchmark'ları bozup bozmadığını doğrulamadan veri hattına
  eklenemezdi (`scripts/verify_titanium_data.py`).
- **Ayrıca:** §4'teki fiziksel skalerin fonksiyonel formu, dondurma öncesinde
  **yalnız Silicon ve Steel verisiyle** sağlaması yapılarak düzeltildi; ayrıntı ve
  gerekçe §4.1'de. Titanyum o adımda da kullanılmadı.

## 3. Veri ve kapsam

**Gelen veri:** `data/metadata/16112026_metadata.xlsx`, 63 nokta, malzeme
"Titanium", güç 1.45 W (tek seviye), pass {1, 5, 10}, hız 10–2500 mm/s, spot 15 µm,
step 0.8 µm. Eksik değer yok, tekrar yok, ortalama alınan tekrar ölçüm yok.

**Doğrulama (Aşama 0, tamamlandı):** `scripts/verify_titanium_data.py` — dosyanın
`METADATA_FILES`'a eklenmesi Silicon (597 nokta) ve Steel (44 nokta) çerçevelerini
**bit-bit değiştirmiyor**; maks |fark| = 0. process_1-3'teki 8 `ablation_*.py`
script'inin kendi dosya listeleri BİLEREK değiştirilmedi (geçmiş bölümleri yeniden
üretiyorlar).

**Örtüşme (doğrulandı):** Titanyum'un **63/63 noktası** Silicon'un 1.45 W
ızgarasında, **43/63 noktası** Steel'in ızgarasında birebir aynı (güç, hız, pass)
noktasına düşüyor. Tasarım eşleştirilmiş; §6'da eşli artık analizi planlanıyor.
Steel ızgarası dışındaki Ti hızları: 1200, 2000, 2500 mm/s (Silicon'un aralığı
içinde, ekstrapolasyon yok).

**Beklemede:** Titanyum'un optik/termal özellikleri
`Optical-Thermal Properties of Processed Materials.xlsx`'te **YOK** (dosyada yalnız
Steel 316L, AlMg3, CZ-Si var). Kullanıcı bu satırı ekleyecek. **Özellikler gelmeden
HİÇBİR Titanyum tahmini üretilmez** — malzeme-kör kolları şimdi açıp özellik tabanlı
kolu sonra koşmak, hold-out'a iki kez dokunmak olur.

Gereken alanlar: 1030 nm'de soğurma A ve yansıtıcılık R, termal iletkenlik k
(W/m·K), özgül ısı Cp (J/kg·K), yoğunluk ρ (kg/m³), erime noktası Tm (°C), gizli
füzyon ısısı Lf (kJ/kg), termal difüzivite α (m²/s). **Alaşım mutlaka
belirtilmeli** — saf Ti grade 2 (k ≈ 21 W/m·K) ile Ti-6Al-4V (k ≈ 6.7) arasında
iletkenlik 3 kat farklı; özellik vektörü tamamen değişir.

**Kapsam dışı:**
- **K3/K4 yeniden açılmaz.** Üretim modeli LightGBM'dir (Steel R² = 0.807).
- **Titanyum az-örnek (few-shot) taraması bu turda YOK.** Ti etiketlerini eğitimde
  kullanmak gerekir; zero-shot dondurulup açıldıktan SONRA ayrı bir aşamadır.
- **NN kolu yok.** process_5 MTNN'in tavanının mimari kaynaklı olduğunu gösterdi;
  bu tur LightGBM ile yürür.
- Alüminyum (AlMg3) ölçüm planı (Bölüm 20) ayrı ve hâlâ açık bir kalemdir; gelen
  veri Titanyum'dur, o plan kullanılmamıştır.

## 4. Kollar (hepsi TEK SEFERDE koşulur)

Eğitim her kolda Silicon + Steel'in TAMAMI; Titanyum yalnız tahmin edilir.
Hiperparametreler `transfer_common.FIXED_PARAMS` + `FIXED_ROUNDS` (num_leaves=7,
lr=0.05, 100 round) — bu küme Steel verisine hiç bakılmadan seçilmişti ve şimdi de
Titanyum'a bakılmadan kullanılıyor; **Titanyum'a göre hiçbir ayar yapılmaz.**

### Temel çizgiler (sabır kolları)
- **Z0a** — Silicon+Steel eğitim derinliklerinin ortalaması, sabit tahmin.
- **Z0b** — Steel'in ortalaması, sabit tahmin.

R² tanımı gereği Titanyum'un KENDİ ortalamasına göre normalize olur; Z0 kolları
"malzeme-kör bir sabit ne kadar iyi" sorusunun cevabıdır ve tüm R²'ler bu bağlamda
okunur.

### Malzeme-kör kollar (özellik GEREKTİRMEZ)
Özellikler `make_features`: [log(hız), pass, güç]. Malzeme bilgisi hiç verilmez.
- **Z1** — Silicon+Steel birlikte eğitilir → Ti.
- **Z2** — yalnız Silicon eğitilir → Ti. (Bölüm 17'deki Steel testinin birebir
  Titanyum karşılığı; referans R² = −0.2173.)
- **Z3** — yalnız Steel eğitilir → Ti. (En yakın metal vekili.)

### Fiziksel-özellik tabanlı kollar (özellik GEREKTİRİR)

**Tasarım sorunu ve çözümü — bu ön-kaydın asıl kararı.** Özellikleri ham kolon
olarak vermek işe YARAMAZ: eğitimde yalnızca iki malzeme var, dolayısıyla her özellik
kolonu yalnızca iki farklı değer alır ve malzeme id'sinin kusursuz bir vekilidir.
Model hangi özelliğin etkili olduğunu öğrenemez; Titanyum'a geçerken keyfi bir yönde
ekstrapolasyon yapar. Bu, Bölüm 20'de iki malzeme için yazılan kısıtın aynısıdır ve
üçüncü malzeme eklenmesi EĞİTİM tarafını değiştirmez (Ti eğitimde yok).

Çözüm: özellikleri serbest kolon olarak öğretmek yerine, **fonksiyonel formu
fizikten dayatmak.** Boyutsuz/boyutlu tek bir skaler türetilir; malzeme bu skalerin
İÇİNDE taşınır, böylece iki malzemeyle kalibre edilen ilişki üçüncüsüne taşınabilir.

Birim hacmi kaldırmak için gereken entalpi:

&nbsp;&nbsp;&nbsp;&nbsp;`H_v = ρ · ( Cp · (Tm − T₀) + Lf )`&nbsp;&nbsp;[J/m³],&nbsp;&nbsp;`T₀ = 293 K`

Birim uzunluğa soğurulan enerji `A · P / v`; spot genişliği `d = 15 µm` (tüm
malzemelerde aynı). Enerjinin dağıldığı genişlik, spot ile **ısıl yayılma uzunluğu**
`L_th = sqrt(α · d / v)` (bekleme süresi `τ = d/v` boyunca difüzyon) arasındaki
büyük olandır — ısı spottan hızlı yayılıyorsa enerji daha geniş bir hacme dağılır ve
ablasyona daha azı kalır:

&nbsp;&nbsp;&nbsp;&nbsp;**`ζ = A · P / ( v · max(d, L_th) · H_v )`**&nbsp;&nbsp;[m]&nbsp;&nbsp;(BİRİNCİL)

&nbsp;&nbsp;&nbsp;&nbsp;`ζ_ham = A · P / ( v · d · H_v )`&nbsp;&nbsp;(ısı kaybı terimi YOK, kıyas için)

&nbsp;&nbsp;&nbsp;&nbsp;`Fo = α / ( v · d )`&nbsp;&nbsp;(boyutsuz ısı kaybı sayısı)

- **Z4** (BİRİNCİL) — özellikler [log(ζ), pass]. Eğitim Silicon+Steel → Ti.
- **Z5** — özellikler [log(ζ), log(Fo), pass]. Fo ayrı bir kolon olarak katkı
  sağlıyor mu.
- **Z6** (negatif kontrol, başarısız olması BEKLENİR) — ham özellik kolonları
  [log(hız), pass, güç, A, k, Cp, ρ, Tm, Lf, α]. Yukarıdaki eş-doğrusallık
  argümanının doğruluğunu ölçer. Z6'nın iyi çalışması argümanı çürütür ve
  raporlanır.
- **Z7** (ablasyon kontrolü) — özellikler [log(ζ_ham), pass]. Isı kaybı
  düzeltmesinin gerçekten gerekli olduğunu Titanyum üzerinde de doğrular.

### 4.1 ζ'nin ısı kaybı terimi neden EĞİTİM VERİSİNDEN eklendi (şeffaflık)

Bu ön-kayıt ilk yazıldığında birincil skaler `ζ_ham` idi (ısı kaybı terimi yok).
Dondurulmadan önce formül **yalnız eğitim malzemeleri (Silicon, Steel) üzerinde**
sağlaması yapıldı — Titanyum'a hiç dokunulmadan, hiçbir tahmin üretilmeden — ve
`ζ_ham`'ın iki eğitim malzemesini **ters sıraladığı** görüldü:

| ölçüm (1.45 W'ta 44 eşli nokta) | `ζ_ham` | `ζ` (düzeltmeli) | ölçülen |
|---|---|---|---|
| eşli sıralama uyumu | 11/44 | **32/44** | — |
| medyan oran Silicon/Steel | 2.58 | **0.62** | **0.59** |

`ζ_ham` Silicon'u 44/44 noktada Steel'in üstüne koyuyor, oysa ölçümde Silicon yalnız
11/44'te daha derin. Fiziksel sebep: Silicon'un termal difüzivitesi Steel'in 22 katı
(9e-5 vs 4e-6 m²/s), dolayısıyla soğurulan enerjinin çok daha büyük kısmı iletime
gidiyor; ayrıca Excel'in kendisi Silicon için soğurmayı "Dominated by β" diye
niteliyor (1030 nm, Si'nin ~1100 nm bant aralığına çok yakın), yani %69 "total
absorptivity" ablasyon için etkin kuplaj değil. `L_th` medyanı Silicon'da 33.5 µm
(spot 15 µm'den büyük → kayıp baskın), Steel'de 13.1 µm (spot mertebesinde).

Düzeltmeli `ζ`, **sıfır serbest parametreyle**, Silicon/Steel derinlik oranını 0.62
tahmin ediyor; ölçülen 0.59.

**Bu değişikliğin meşruiyeti ve sınırı:** Değişiklik yalnızca eğitim malzemelerinin
verisiyle yapıldı; Titanyum ne eğitimde ne doğrulamada kullanıldı ve hiçbir Ti
tahmini üretilmedi. Model zaten eğitim verisine kalibre edilecek; fonksiyonel formu
aynı veriyle seçmek ek bir sızıntı yaratmaz. **Ama bedavaya da gelmiyor:** formun
iki eğitim malzemesini doğru sıralaması, üçüncüsünü doğru sıralayacağının garantisi
değildir — iki nokta üzerinden seçilen bir form aşırı uyarlanmış olabilir. Z7 bu
riski ölçmek için var. Bu nedenle T2'nin eşiği `ζ_ham`'ın başarısızlığı görüldükten
sonra GEVŞETİLMEDİ; §5'teki 0.05 R² marjı aynen kaldı.

Formüllerdeki birimler koda `scripts/material_properties.py` içinde tek yerde
yazılır; Tm °C→K, Lf kJ/kg→J/kg, hız mm/s→m/s dönüşümleri orada yapılır ve
Silicon/Steel için elle doğrulanır.

## 5. Karar kuralları (T1–T4)

Birincil metrik: Titanyum'un 63 noktası üzerinde **pooled R²**. Yanında RMSE,
tolerans-düzeltilmiş R²/RMSE ve ±0.8 µm tolerans içi isabet oranı raporlanır.

- **T1 (asgari bar):** Z4'ün Ti R² **> 0**. Yani fiziksel-özellik tabanlı zero-shot,
  Titanyum'un kendi ortalamasını söylemekten iyi. Geçmezse: üç malzemeyle malzemeler
  arası zero-shot genelleme **başarılamadı** (negatif bulgu olarak raporlanır).
- **T2 (asıl iddia):** Z4'ün R²'si, en iyi malzeme-kör kolu (Z1/Z2/Z3'ün maksimumu)
  **en az 0.05 R²** geçmeli. Geçmezse: fiziksel özellikler, malzeme-kör havuzlamanın
  üstüne bir şey katmıyor — yani "framework malzemeler arası ölçeklenebilir" iddiası
  bu veriyle desteklenmiyor.
- **T3 (sağlamlık):** T1 ve T2 geçerse, Z4'ün **tolerans-düzeltilmiş R²'si de > 0**
  olmalı ve negatif derinlik tahmini oranı **≤ %5** kalmalı. Geçmezse kazanç
  "kırılgan" etiketiyle raporlanır.
- **T4 (sonuç):**
  - T1 + T2 + T3 geçer → fiziksel-özellik tabanlı mimari **doğrulandı**; kendi
    ön-kaydıyla ayrı bir tur (dördüncü malzeme Alüminyum ile doğrulama) hak ediyor.
    **Üretim modeli yine LightGBM kalır**; bu ayrı bir yeteneğin kanıtıdır.
  - T1 geçer, T2 geçmez → malzeme-kör havuzlama kadar iyi ama daha iyi değil;
    "özellikler gerekli değil" sonucu raporlanır.
  - T1 geçmez → negatif bulgu. Bölüm 17'nin sonucu (zero-shot malzemeler arası
    çalışmıyor) üçüncü malzemede de doğrulanmış olur.

**Ekstrapolasyon kaydı (sonuçla birlikte zorunlu raporlanır):** Özellikler gelince,
Titanyum'un her özelliğinin Silicon ile Steel'in arasında mı (interpolasyon) yoksa
dışında mı (ekstrapolasyon) olduğu tablo hâlinde verilir. Üç malzemeyle özellik
uzayında yalnız iki eğitim noktası var; Titanyum dışarıda kalıyorsa test
ekstrapolasyondur ve T1'in geçmemesi mimariyi değil veri azlığını suçlar. Bu ayrım
sonuçtan önce burada sabitleniyor.

## 6. Planlanan ek analizler (karar kuralı DEĞİL, betimleyici)

- **Eşli artık analizi:** Ti'nin 63/63 noktası Silicon ızgarasıyla, 43/63'ü Steel
  ızgarasıyla çakışıyor. Aynı (hız, pass) noktasında Ti ölçümü ile Silicon/Steel
  ölçümü karşılaştırılarak malzeme etkisinin büyüklüğü doğrudan ölçülür.
- **Steel'in pass=10, hız ≥600 mm/s anomalisi.** O bölgede Steel 57–118 µm
  gösteriyor (Bölüm 18'de ayrı katman olarak işaretlenmişti); Titanyum aynı
  noktalarda çok daha sığ. Üçüncü malzeme bu kolun fiziksel olarak şüpheli olup
  olmadığına dair bağımsız bir işaret veriyor. Bu bir veri kalitesi sorusudur ve
  T1-T4'ü etkilemez.
- **Keşifsel EDA ve görseller zero-shot DONDURULUP AÇILDIKTAN SONRA yapılır.**

## 7. Dondurma protokolü (tek seferlik dokunuş)

1. Bu ön-kayıt commit edilir (Titanyum tahmini henüz yok).
2. Titanyum özellikleri Excel'e eklenir; `scripts/material_properties.py` yazılır ve
   Silicon/Steel için birimler elle doğrulanır.
3. Tüm kollar (Z0–Z7) **tek koşuda** üretilir; tahminler
   `results/titanium_zeroshot_predictions.csv`'e yazılır ve **metrik hesaplanmadan
   commit edilir.**
4. Ancak ondan sonra metrikler hesaplanır, T1–T4 değerlendirilir, sonuç yazılır.

Adım 3'ün adım 4'ten önce commit edilmiş olması `git log` ile doğrulanabilir
olacaktır — "tahminleri ölçümü gördükten sonra ayarladık" iddiasına karşı yapısal
kanıt budur.

## 8. Aşamalar

| # | Aşama | Durum |
|---|---|---|
| 0 | Veri doğrulama + regresyon testi (`verify_titanium_data.py`) | **tamamlandı** |
| 1 | Ön-kayıt (bu belge) | **tamamlandı** |
| 2 | Ti optik/termal özellikleri + `material_properties.py` | **kullanıcı bekleniyor** |
| 3 | Z0–Z7 tahminlerini üret ve METRİKSİZ commit et | bekliyor |
| 3b | Steel veri düzeltmesi (v2) + duyarlılık tahminleri, METRİKSİZ commit (§9) | **tamamlandı** (de62f64, c52d6e1) |
| 3c | 3-malzemeli (Alüminyum'lu) tahminler, METRİKSİZ commit (§10) | bekliyor |
| 4 | Metrikler + T1–T4 değerlendirmesi + sonuç bölümü | bekliyor |
| 5 | Keşifsel EDA, görseller, rapor bölümü | bekliyor |
| 6 | (koşullu) Titanyum az-örnek taraması — ayrı ön-kayıt | bekliyor |

## 9. Ek ön-kayıt (27.11.2026): Steel verisi düzeltmesi ve v2 duyarlılık analizi

**NOT:** Bu bölüm §1–§8'i DEĞİŞTİRMEZ; yalnız §8 tablosuna bir satır eklendi.
Titanyum'a dair hiçbir model çıktısı veya metrik bu bölüm yazılırken görülmedi.

### 9.1 Ne bulundu

Steel'in **pass=10 / hız ≥ 600 mm/s "anomalisi"** (§6'da anılan) tek bir dosyadan
geliyor: `data/metadata/21072026_metadata.xlsx` (1.45 W, 10–950 mm/s, yalnız
pass 10, step 5.6 µm, 20 satır). Aynı numuneler (Sample date 8092025, aynı Sample
no) başka dosyalarda da ölçülmüş:

- **10–550 mm/s (#1–12):** `16072026` ort. **29.8 µm** vs `21072026` ort.
  **102.2 µm** (~**3.4x**; 12 hızın hepsinde yüksek, 1.1–6.6x).
- **600–950 mm/s (#13–20):** yeni gelen `data/metadata/17072026_metadata.xlsx`
  (1.45 W, pass 1/5/10, step 0.8 µm, 24 satır) pass 10 ort. **19.8 µm** vs
  `21072026` **87.5 µm** (~**4.4x**).
- **Step size tek başına açıklamıyor:** `17072026` ve 23.11 seansındaki tekil
  5.6 µm satırları komşularıyla uyumlu. Sebep (ölçüm/okuma farkı) laboratuvara
  soruldu, **açık**.
- **v1 veri hattında** (`transfer_common.METADATA_FILES`) dedup keep-first
  nedeniyle Steel 44 nokta = `16072026`'dan 36 + `21072026`'dan 8 (600–950,
  pass 10). Dondurulmuş v1 tahminleri (commit c1ebfe9) bu veriyle eğitildi.

### 9.2 Karar: v1 BİRİNCİL kalır

T1–T4 karar kuralları (§5) **yalnız v1 tahminlerine**
(`results/titanium_zeroshot_predictions.csv`) uygulanır; sonuç v1'e göre ilan
edilir. Gerekçe: ön-kayıt v1 için yapıldı; düzeltme kararı ön-kayıttan ve
dondurmadan **sonra** geldi.

### 9.3 v2 = önceden ilan edilmiş DUYARLILIK ANALİZİ

- **Veri:** `METADATA_FILES_V2` (`21072026` çıkarıldı, `17072026` eklendi). Steel
  **60 nokta**: 1.45 W, 20 hız × pass 1/5/10 tam ızgara. Silicon 597 nokta ve Ti
  tasarımı v1 ile birebir aynı.
- **Tahminler:** `results/titanium_zeroshot_v2_{predictions,coverage,meta}.csv`;
  üretim komutu `python3 scripts/titanium_zeroshot.py --data v2`.
- **Yöntem:** aynı kollar Z0–Z7, aynı `FIXED_PARAMS` / `FIXED_ROUNDS`, **hiçbir
  ayar yok**.
- **Raporlama:** metrikler v2 için de aynı şekilde hesaplanır ve **sonuç ne olursa
  olsun v1'in yanında raporlanır.** T1–T4 v2'ye yalnız **BETİMLEYİCİ** olarak
  uygulanır; birincil sonucu değiştirmez.
- **Yorum:** v1–v2 farkı "**Steel veri hatasının Ti zero-shot sonucuna etkisi**"
  olarak okunur.

### 9.4 Şeffaflık

Düzeltme kararı yalnız **Steel'in kendi verisine** (aynı numunelerin iki dosyadaki
ölçümü) dayanıyor; Titanyum'a dair hiçbir model çıktısı veya metrik görülmedi.
**ANCAK** §2'de kayıtlı olduğu üzere Ti'nin derinlikleri ve Steel ile ortak 43
noktada yan yana karşılaştırması ön-kayıt yazılırken görülmüştü ve §6
"Titanyum aynı noktalarda çok daha sığ" diyor. Dolayısıyla `21072026`'yı çıkarmanın
Steel'i o bölgede Titanyum'a benzeteceği **ÖNCEDEN BİLİNİYORDU.**

**v2'nin birincil değil duyarlılık analizi olmasının asıl nedeni budur:** v2'de
görülecek bir iyileşme, kısmen bu önbilgiyle seçilmiş bir veri kararına bağlı
olabilir.

Ayrıca 27.11.2026'daki doğrulama sırasında `scripts/verify_titanium_data.py`
Ti'nin özet derinlik satırını (zaten §2'de kayıtlı olan aralık/ortalama) yeniden
yazdırdı; nokta bazında bakılmadı.

### 9.5 Sıra (§7'nin v2'ye uzantısı)

1. Bu ek bölüm + v2 kodu + `data/metadata/17072026_metadata.xlsx` bir commit'te.
2. Ardından **temiz ağaçta** `--data v2` ile üretilen tahmin dosyaları **hemen
   sonraki commit'te, metriksiz.** Tahmin commit'inin meta'sındaki
   `git_commit_at_run` 1. adımdaki commit'i, `git_dirty` `False` göstermeli.
   Arada hiçbir metrik hesaplanmaz.
3. **Ancak ondan sonra** v1 ve v2 metrikleri aynı değerlendirme script'inde birlikte
   hesaplanır.

Sıra `git log` ile doğrulanabilir.

### 9.6 Kapsam dışı / ileriye dönük

- 23.11 seansı (`24112026` Alüminyum, `25112026` Steel 1.65/1.85 W) bu ekte veri
  hattına **EKLENMEDİ.**
- c1ebfe9'da planlanan **3-malzemeli (Alüminyum'lu) tahminler** ayrı bir adımdır ve
  Steel için v2 verisini kullanır.
- `transfer_common.pass_labels_steel_fewshot`'taki **"10_hi" katmanı** v2 verisinde
  fiziksel anlamını yitiriyor; v2 few-shot'ta kullanılırsa yeniden düşünülmeli.

## 10. Ek ön-kayıt (27.11.2026): 3-malzemeli (Alüminyum'lu) zero-shot

**NOT:** Bu bölüm §1–§9'u DEĞİŞTİRMEZ; yalnız §8 tablosuna bir satır eklendi ve
3b satırının durum sütunu güncellendi. İçerik olarak iki istisna:
- §9.6'daki "3-malzemeli tahminler Steel için v2 verisini kullanır" cümlesi bu
  bölümle **yerini §10.2/§10.3'e bırakır** (Steel için BİRİNCİL v1; v2 duyarlılık).
- §5 T4'teki "dördüncü malzeme Alüminyum ile doğrulama" turu **artık uygulanamaz:**
  Alüminyum EĞİTİM malzemesi oldu (plan v2, 843739e). T4'ün "doğrulandı" dalı için
  bağımsız bir doğrulama malzemesi gerekirse ayrıca ön-kayıtla seçilir.

### 10.1 Bağlam

c1ebfe9'da 2-malzemeli (Silicon + Steel) tahminler **TABAN** olarak donduruldu ve
**açılmadı.** Karar: Alüminyum ölçülünce 3-malzemeli tahminler de dondurulacak ve
**METRİKLER HEPSİ İÇİN BİRDEN açılacak.**

Alüminyum verisi geldi: `data/metadata/24112026_metadata.xlsx` (commit aa499e3),
**64 nokta**, 1.45 / 1.65 / 1.85 W, hız 10–1500 mm/s, pass 1/5/10/20, ölçüm tarihi
23.11.2026. Bu bölüm yazılırken Titanyum'a dair hiçbir model çıktısı/metrik
görülmedi; v1 ve v2 tahmin dosyaları commit'li ama **açılmadı.**

### 10.2 Kullanıcı kararları (tahminlerden ÖNCE, 27.11.2026)

- **Alüminyum'un 64 noktasının HEPSİ kullanılır** (planlı 43 + 21 ek: pass 20, 500
  ve 1500 mm/s).
- **Alüminyum'daki iki örüntü GERÇEK ETKİ kabul edilir; veri temizlenmez:**
  - (a) Bazı noktalarda pass arttıkça derinlik **azalıyor** (örn. 1.85 W / 10 mm/s
    pass 10 = 28.6, pass 20 = 12.2 µm; 1.45 W / 220 mm/s pass 10 = 45.0, pass 20 =
    30.0 µm).
  - (b) Yüksek hızda **daha derin** (örn. 1.85 W / 1500 mm/s pass 5 = 44.2 µm vs
    10 mm/s pass 5 = 38.0; 1.45 W pass 5: 500 mm/s 27.9 vs 10 mm/s 13.5 µm).
  - Bu değerler Alüminyum (eğitim malzemesi) için görüldü; karar Titanyum'a
    bakılmadan verildi.
- **`25112026_metadata.xlsx` (Steel 1.65/1.85 W, 21 nokta) bu koşuya ALINMAZ.**
  Gerekçe: aynı seansta 1.45 W çapası yok; seans etkisi güç etkisinden ayrılamaz.
  Ayrı adım.
- **Steel için BİRİNCİL v1** (§9.2 ile tutarlı): 2→3 malzeme karşılaştırmasında
  yalnız Alüminyum'un eklenmesi değişsin diye. 3-malzeme + Steel v2 = duyarlılık
  analizi.

### 10.3 Tahmin setleri (hepsi metriksiz dondurulur)

| Set | Veri | Rol |
|---|---|---|
| 3mat-v1 | Silicon (597) + Steel v1 (44) + Alüminyum (64) | **BİRİNCİL** 3-malzeme seti |
| 3mat-v2 | Silicon (597) + Steel v2 (60) + Alüminyum (64) | duyarlılık |

Çıktılar: `results/titanium_zeroshot_3mat_{v1,v2}_{predictions,coverage,meta}.csv`.
Komut: `python3 scripts/titanium_zeroshot.py --train 3mat --data {v1,v2}`.

### 10.4 Kollar

Z0–Z7 **aynı tanımlarla** koşulur; "havuz" = Silicon + Steel + Alüminyum.

- **Sağlama kontrolü:** Z2 (yalnız Silicon) ve Z3 (yalnız Steel) 2-malzeme
  setleriyle aynı veriyi kullanır; Z0b/Z2/Z3 `pred_um` değerleri **birebir eşit**
  olmalı (kapsam aşağıda; CSV dosyaları `train_materials` sütunu yüzünden bayt
  düzeyinde aynı olmaz).
- **Ortam:** 3mat-v1 ve 3mat-v2 `.venv-tabpfn` (python 3.12.7, numpy 2.5.3,
  pandas 3.0.6, lightgbm 4.7.0) ile üretilir. 2mat-v1 başka bir ortamda
  (python 3.14.5, numpy 2.4.4, pandas 3.0.2, lightgbm 4.7.0) üretilmişti, ama
  `.venv-tabpfn`'de predictions/coverage dosyaları bayt-aynı yeniden üretildi
  (27.11.2026); ortam farkı tahminleri etkilemiyor.
- **Yeni kol Z3c:** malzeme-kör, yalnız Alüminyum, özellikler
  [log(hız), pass, güç].
- Aynı `FIXED_PARAMS` / `FIXED_ROUNDS`, **hiçbir ayar yok.**
- **Alüminyum özellikleri** (`scripts/material_properties.py`, A = 0.08 vb.)
  c1ebfe9'dan beri, yani Al verisi gelmeden önce sabitlenmiş değerlerdir;
  **değiştirilmedi.**
- Sağlama kontrolünün kapsamı: Z0b, Z2, Z3 `pred_um` sütunları 3mat-v1 ↔ 2mat-v1
  ve 3mat-v2 ↔ 2mat-v2 arasında eşit olmalı. Ölçüm okunmadan, tahmin commit'inden
  ÖNCE kontrol edilir; sonuç commit mesajına yazılır.
- Z6 (ham özellik) artık 3 farklı özellik vektörü görüyor; **negatif kontrol**
  olarak kalır.

### 10.5 Karar kuralları

- **§5 T1–T4 BİRİNCİL olarak 2mat-v1'e uygulanır** (değişmedi).
- **YENİ birincil soru K1** — "üçüncü eğitim malzemesi malzemeler-arası
  genellemeyi iyileştiriyor mu?":
  - R² = §5'teki tanım (pooled R²), aynı 63 Ti noktası üzerinde. Δ = Z4 R²
    (3mat-v1) − Z4 R² (2mat-v1).
  - **Δ ≥ +0.05** → "iyileştiriyor"
  - **−0.05 < Δ < +0.05** → "anlamlı fark yok"
  - **Δ ≤ −0.05** → "kötüleştiriyor"
  - Eşik T2 ile aynı (0.05) ve iki yönde simetrik seçildi.
  - İki R² de < 0 ise K1 etiketi ne olursa olsun T1'in geçmediği birlikte
    raporlanır.
- **K2 (ikincil):** 3mat-v1'de T2 (Z4, en iyi malzeme-kör kolu
  Z1/Z2/Z3/Z3c'nin maksimumunu ≥ 0.05 geçiyor mu) **betimleyici** olarak
  raporlanır.
- **2mat-v2 ve 3mat-v2** sonuçları yalnız **BETİMLEYİCİ**; sonuç ne olursa olsun
  raporlanır.

### 10.6 Önceden yazılmış beklenti (kapsama)

Alüminyum'un ζ aralığı Titanyum'un üst ucuna ulaşmıyor: Al maks log ζ ≈ −10.78 vs
Ti maks −8.54; Ti'nin 27/63 noktası Al'un üst sınırının dışında. (Gerçek 64 Al
noktası ve Ti TASARIMI ile doğrulandı, 27.11.2026; Ti derinliği kullanılmadı.)
Dolayısıyla Al'un katkısının **Ti'nin alt-orta ζ bölgesinde** olması beklenir.

**Betimleyici alt analiz (karar kuralı DEĞİL):** Ti noktaları Al'un ζ aralığının
içinde / dışında diye ikiye ayrılır; K1 farkı her iki alt kümede ayrıca raporlanır.
- **ζ tanımı:** heat_loss=True log ζ (`mp.zeta`, Z4'ün girdisi). ζ_ham (Z7) DEĞİL.
- **Al aralığı:** 3mat-v1 eğitimindeki 64 Al `build_df` noktasının
  [min, max]'ı, kapalı aralık (log ζ ≈ [−13.53, −10.78]).
- Bu tanımla Ti: **36 içeride / 27 dışarıda** (27'si üstte, 0'ı altta).
- Alt kümede R², alt kümenin kendi ortalamasına göre (§5 formülü) hesaplanır.

**Ekstrapolasyon kaydı** (§5) Alüminyum dahil 3 malzemeyle tekrar verilir;
değerlendirme script'i eğitim listesi olarak `material_properties.TRAIN_MATERIALS`
(hâlâ 2 malzeme) değil Silicon + Steel + Alüminyum kullanır.

### 10.7 Sıra (§7 ve §9.5'in uzantısı)

1. Bu bölüm + 3-malzeme kodu **tek commit**, tahmin **YOK.**
2. 3mat-v1 ve 3mat-v2 tahminleri, 1. adım commit'inden açılan **ayrı ve temiz
   birer `git worktree`** içinde üretilir (biri ötekinin izlenmeyen çıktılarını
   kirli saymasın diye), ana ağaca kopyalanır ve **hemen sonraki commit'te
   metriksiz** eklenir. İki setin meta'sında da `git_commit_at_run` = 1. adım
   commit'i, `git_dirty` = `False`.
3. **Ancak ondan sonra DÖRT setin** (2mat-v1, 2mat-v2, 3mat-v1, 3mat-v2) metrikleri
   **tek değerlendirme script'inde birlikte** açılır.

Sıra `git log` ile doğrulanabilir.
