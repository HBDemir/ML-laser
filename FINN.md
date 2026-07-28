# FINN (Finite Volume Neural Network) için Yönetici Denklem Seti — Femtosaniye Lazer Ablasyonu

Bu not, üç kaynaktan çıkarılan silikon termofiziksel verileri ile projede kullanılabilecek bir FINN formülasyonunu birleştirir. FINN, PDE'yi sonlu hacim (finite-volume) korunum yasası olarak sabit tutup, malzemeye özgü bilinmeyen fonksiyonları (k(T), c_p(T), kaynak terimi vb.) sinir ağıyla öğrenen bir mimari olduğu için, "fiziği sabit tut, malzeme katsayılarını öğren" yaklaşımı transfer learning hedefinizle doğrudan örtüşüyor.

## 1. Kaynaklardan Çıkarılan Silikon Verileri

| Özellik | Değer (300 K) | Kaynak |
|---|---|---|
| Erime noktası | 1414 °C | WaferPro |
| SiO₂ erime noktası | 1650 °C | WaferPro |
| Isıl iletkenlik, k | ≈148 W/m·K | UniversityWafer |
| Özgül ısı, c_p | ≈700 J/kg·K | UniversityWafer |
| Isıl genleşme katsayısı, α | ≈2.6×10⁻⁶ /°C | UniversityWafer |
| Isıl difüzivite, D | ≈0.9 cm²/s | UniversityWafer |
| k vs. T davranışı | Sıcaklıkla monoton azalır (fonon saçılması artar); NETZSCH LFA/DSC verisi 100–500 °C aralığında bu azalmayı sürekli olarak doğruluyor | UniversityWafer + NETZSCH |
| Ölçüm yöntemleri (referans, formül türetilmedi) | Laser flash (LFA), DSC, TDTR, 3-omega | NETZSCH, UniversityWafer |

Not: Üç sayfada da kapalı-form bir denklem verilmiyor — sadece tablo değerleri ve ölçüm yöntemleri var. Aşağıdaki denklemler literatürdeki standart ısı transferi/lazer ablasyonu formülasyonlarından derlenmiştir; kaynaklardaki sayısal değerler bu denklemlerdeki katsayıları kalibre etmek için kullanılabilir.

## 2. Önerilen Governing Equation — Makroskopik Enerji Korunumu

FINN'in sonlu hacim çekirdeği için temel korunum yasası (Fourier + kaynak terimi + faz değişimi):

```
ρ(T)·c_p(T)· ∂T/∂t = ∇·(k(T)·∇T) + Q(x,y,z,t) − L_v·∂f_abl/∂t
```

- `ρ(T)`, `c_p(T)`, `k(T)`: malzemeye özgü, sıcaklığa bağlı — FINN'de bunlar **öğrenilebilir modüller** (küçük MLP'ler) olarak parametrize edilir.
- `Q(x,y,z,t)`: hareketli çok geçişli (multi-pass) lazer ısı kaynağı (bkz. §4).
- `L_v·∂f_abl/∂t`: buharlaşma/ablasyon nedeniyle harcanan gizli ısı (faz değişim terimi, bkz. §5).

Sabit kalan kısım (∇·(k∇T) yapısı, korunum yasası) **materyal-bağımsız fiziksel iskelet**; öğrenilen kısım (`k(T)`, `c_p(T)`, `Q` içindeki soğurma katsayısı `A`) **materyale özgü**. Silicon → steel transferinde donduracağınız/yeniden eğiteceğiniz ayrım tam olarak burada.

## 3. Sıcaklığa Bağlı İletkenlik (kalibrasyon formu)

Kullandığınız ampirik form fiziksel olarak tutarlı (fonon-fonon saçılması, Umklapp süreci):

```
k(T) ≈ k₀ · (T/300)^(-n)
```

Silikon için literatürde tipik `k₀ ≈ 148–150 W/m·K`, `n ≈ 1.3–1.5`. NETZSCH'in 100–500 °C LFA verisi bu üssü fit etmek için kullanılabilir (sitede ham veri yok, sadece "sürekli azalma" ifadesi var — ham eğri için LFA 457 veri sayfası istenmeli).

Çelik (steel) için aynı fonksiyonel form geçerli olsa da `k₀` ve `n` çok farklıdır (çelik ~15–50 W/m·K, sıcaklıkla değişimi silikondan daha zayıf) — bu yüzden `k(T)` fonksiyonunu FINN'de **malzeme-koşullu (material-conditioned)** bir alt ağ olarak tanımlamak (girdisine malzeme embedding'i ekleyerek) transfer learning'i kolaylaştırır.

## 4. Hareketli Çok Geçişli Lazer Kaynak Terimi

Gaussian ışın profili + tarama hareketi + çoklu geçiş toplamı:

```
Q(x,y,z,t) = A(T)·(2P)/(π·w₀²) · exp[−2((x−v·t)² + y²)/w₀²] · exp(−μ_a·z) · Σₙ δ(t − n·τ_pass)
```

- `P`: ortalama lazer gücü, `v`: tarama hızı, `w₀`: odak yarıçapı (15 µm), `A(T)`: sıcaklık/malzeme bağımlı soğurma katsayısı, `μ_a`: optik soğurma katsayısı (derinlemesine sönüm), `n`: geçiş sayısı, `τ_pass`: geçişler arası süre.
- 400 kHz tekrarlama hızında ardışık pulslar arasındaki ısı birikimi (heat accumulation) makroskopik modelde önemlidir — tek pulsluk enerji dozunu `f_rep` ile çarparak efektif sürekli kaynağa yaklaştırabilirsiniz.

## 5. Ablasyon Derinliği Kriteri (FINN çıktısı)

İki seçenek, ikisi de FINN'e gömülebilir:

**(a) Eşik-tabanlı (basit, hızlı):** hücre sıcaklığı `T_vap`'a (buharlaşma sıcaklığı) ulaştığında o hücre "ablate edilmiş" sayılır; ablasyon derinliği = T ≥ T_vap koşulunu sağlayan en derin hücrenin z-koordinatı.

**(b) Enerji dengesi (daha doğru):** Faz değişimi entalpi bazlı,
```
f_abl(x,y,t) = 1 eğer ∫Q dt ≥ ρ·(c_p·(T_vap−T₀) + L_m + L_v)
```
Bu form, çok geçişli işlemede kümülatif enerji birikimini doğal olarak hesaba katar (multi-pass datasetinizle uyumlu).

## 6. Femtosaniye Rejimi İçin Not — İki Sıcaklık Modeli (TTM)

350 fs puls süresi, elektron-fonon çiftlenim zaman sabitinden (silikon için ~1–10 ps mertebesinde) kısa olabileceğinden, **tek puls içindeki** enerji depolanması klasik Fourier kanunuyla tam doğru modellenmez. Daha rijit bir fizik istiyorsanız, kaynak terimini tek başına `Q` yerine iki-sıcaklık modeliyle (Two-Temperature Model) besleyebilirsiniz:

```
C_e(T_e)·∂T_e/∂t = ∇·(k_e∇T_e) − g·(T_e−T_l) + S(x,t)
C_l·∂T_l/∂t = g·(T_e−T_l)
```

Burada `T_e`, `T_l` elektron/kafes sıcaklıkları, `g` elektron-fonon çiftlenim katsayısı, `S` soğurulan lazer enerjisi. Pratik öneri: TTM'yi **tek puls ön-işleme adımı** olarak kullanıp, çok-geçişli/makroskopik FINN modeline sadece kafes sıcaklığı `T_l` (§2'deki `T`'ye eşdeğer) ve etkin soğurulan enerji yoğunluğunu besleyin — böylece 400 kHz × çok pas gibi uzun zaman ölçeğinde hesap maliyeti patlamaz.

## 7. Isıl Genleşme / Gerilme (kalite metriği için ikincil denklemler)

```
ε_th = α(T)·(T − T₀)                         (çizgisel genleşme)
σ_th = E/(1−ν) · α(T)·(T − T₀)                (kısıtlanmış termal gerilme, düzlemsel)
```

Bu terimler ablasyon derinliğini doğrudan etkilemez ama "yüksek işleme kalitesi" hedefinizde (çatlak/HAZ riski) ikincil çıktı olarak FINN'e eklenebilir; silikon için `α ≈ 2.6×10⁻⁶ /°C` kaynaklardan alınmıştır, çelik için farklı bir değerle (malzeme-koşullu alt ağ) değiştirilir.

## 8. FINN Mimarisine Haritalama — Transfer/Active Learning Bağlantısı

| FINN bileşeni | Sabit mi, öğrenilen mi? | Transfer stratejisi |
|---|---|---|
| Korunum yasası ∇·(k∇T) yapısı, sonlu hacim ayrıklaştırması | **Sabit** (fiziksel iskelet, tüm malzemelerde aynı) | Değiştirilmez |
| k(T), c_p(T), ρ, A(T) fonksiyonları (küçük MLP) | Öğrenilen, malzeme-koşullu | Silicon'da eğit → steel'e transfer et → az sayıda gerçek steel ölçümüyle fine-tune (active learning döngüsü) |
| Kaynak terimi Q'nun geometrik kısmı (Gaussian profil, tarama) | Sabit (donanım/proses parametresi, malzemeden bağımsız) | Değiştirilmez |
| Ablasyon eşiği (T_vap, L_v) | Malzemeye özgü sabit/öğrenilen skaler | Steel için literatür değeriyle başlat, veriyle rafine et |

Bu ayrım, önceki abstract revizyonunda tanımladığınız iş akışıyla (silicon'da base model → transfer → active learning ile steel'e adaptasyon) birebir uyumludur: FINN'in fiziksel omurgası malzeme-bağımsız kalırken, yalnızca malzeme-özgü katsayı ağları yeniden eğitilir.

## Kaynaklar
- [Understanding Silicon Wafer Melting Point — WaferPro](https://waferpro.com/understanding-silicon-wafer-melting-point/)
- [Silicon Wafer Thermal Conductivity — UniversityWafer](https://www.universitywafer.com/silicon-wafer-thermal-conductivity.html)
- [Silicon Wafer Thermophysical Properties — NETZSCH](https://analyzing-testing.netzsch.com/tr/uygulamalar/fotovoltaik/silicon-wafer-thermophysical-properties)