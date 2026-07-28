# PINN (Physics-Informed Neural Network) için Yönetici Denklem Seti — Femtosaniye Lazer Ablasyonu

Bu not, üç kaynaktan çıkarılan silikon termofiziksel verileri ile projede kullanılabilecek bir PINN formülasyonunu birleştirir. PINN'de ağ, T(x,y,z,t) sıcaklık alanını (ve/veya doğrudan ablasyon derinliğini) tahmin eden bir fonksiyon olarak eğitilir; kayıp fonksiyonuna otomatik türev (autodiff) ile hesaplanan PDE artığı (residual), sınır/başlangıç koşulu artıkları ve gerçek deney verisiyle uyum terimi eklenir. Yani fizik, ağın mimarisine değil **loss fonksiyonuna** gömülür — "fiziği sabit tut, malzeme katsayılarını öğren" yaklaşımı bu yüzden transfer learning hedefinizle doğrudan örtüşüyor: aynı PDE artığı tüm malzemeler için geçerli kalırken, sadece malzeme katsayıları (k(T), c_p(T) vb.) veya bunları üreten alt ağ değişir.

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

PINN'in loss fonksiyonuna gömülecek PDE artığının temeli (Fourier + kaynak terimi + faz değişimi):

```
ρ(T)·c_p(T)· ∂T/∂t = ∇·(k(T)·∇T) + Q(x,y,z,t) − L_v·∂f_abl/∂t
```

PINN kaybı üç bileşenden oluşur:

```
L_total = L_PDE + L_BC/IC + L_data
L_PDE   = mean[ ( ρ·c_p·∂T̂/∂t − ∇·(k(T̂)·∇T̂) − Q + L_v·∂f_abl/∂t )² ]   (autodiff ile kolokasyon noktalarında)
L_data  = mean[ (T̂ − T_ölçülen)² ]  (veya ablasyon derinliği için (d̂_abl − d_ölçülen)²)
```

- `ρ(T)`, `c_p(T)`, `k(T)`: malzemeye özgü, sıcaklığa bağlı — **öğrenilebilir alt modüller** (küçük MLP'ler veya öğrenilebilir parametreli kapalı-form fonksiyonlar, bkz. §3) olarak parametrize edilir; ana ağın `T̂(x,y,z,t)` çıktısı bunları besler.
- `Q(x,y,z,t)`: hareketli çok geçişli (multi-pass) lazer ısı kaynağı (bkz. §4), kolokasyon noktalarında kapalı-form olarak hesaplanıp residual'a eklenir.
- `L_v·∂f_abl/∂t`: buharlaşma/ablasyon nedeniyle harcanan gizli ısı (faz değişim terimi, bkz. §5).

Sabit kalan kısım (`L_PDE`'nin fonksiyonel formu, yani ∇·(k∇T) yapısı) **materyal-bağımsız fiziksel iskelet**; öğrenilen kısım (`k(T)`, `c_p(T)`, `Q` içindeki soğurma katsayısı `A`, ve ana ağın ağırlıkları) **materyale özgü**. Silicon → steel transferinde donduracağınız/yeniden eğiteceğiniz ayrım tam olarak burada.

## 3. Sıcaklığa Bağlı İletkenlik (kalibrasyon formu)

Kullandığınız ampirik form fiziksel olarak tutarlı (fonon-fonon saçılması, Umklapp süreci):

```
k(T) ≈ k₀ · (T/300)^(-n)
```

Silikon için literatürde tipik `k₀ ≈ 148–150 W/m·K`, `n ≈ 1.3–1.5`. NETZSCH'in 100–500 °C LFA verisi bu üssü fit etmek için kullanılabilir (sitede ham veri yok, sadece "sürekli azalma" ifadesi var — ham eğri için LFA 457 veri sayfası istenmeli).

Çelik (steel) için aynı fonksiyonel form geçerli olsa da `k₀` ve `n` çok farklıdır (çelik ~15–50 W/m·K, sıcaklıkla değişimi silikondan daha zayıf) — bu yüzden `k(T)` fonksiyonunu PINN'de **malzeme-koşullu (material-conditioned)** bir alt ağ olarak tanımlamak (girdisine malzeme embedding'i ekleyerek, ya da `k₀`, `n`'i öğrenilebilir skaler parametre yapıp sadece bunları fine-tune ederek) transfer learning'i kolaylaştırır.

## 4. Hareketli Çok Geçişli Lazer Kaynak Terimi

Gaussian ışın profili + tarama hareketi + çoklu geçiş toplamı:

```
Q(x,y,z,t) = A(T)·(2P)/(π·w₀²) · exp[−2((x−v·t)² + y²)/w₀²] · exp(−μ_a·z) · Σₙ δ(t − n·τ_pass)
```

- `P`: ortalama lazer gücü, `v`: tarama hızı, `w₀`: odak yarıçapı (15 µm), `A(T)`: sıcaklık/malzeme bağımlı soğurma katsayısı, `μ_a`: optik soğurma katsayısı (derinlemesine sönüm), `n`: geçiş sayısı, `τ_pass`: geçişler arası süre.
- 400 kHz tekrarlama hızında ardışık pulslar arasındaki ısı birikimi (heat accumulation) makroskopik modelde önemlidir — tek pulsluk enerji dozunu `f_rep` ile çarparak efektif sürekli kaynağa yaklaştırabilirsiniz.

## 5. Ablasyon Derinliği Kriteri (PINN çıktısı)

İki seçenek, ikisi de PINN'in çıktı katmanına veya ek bir residual terimine gömülebilir:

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

Burada `T_e`, `T_l` elektron/kafes sıcaklıkları, `g` elektron-fonon çiftlenim katsayısı, `S` soğurulan lazer enerjisi. Pratik öneri: TTM'yi **tek puls ön-işleme adımı** (ayrı, küçük bir PINN veya klasik sayısal çözücü) olarak kullanıp, çok-geçişli/makroskopik PINN modeline sadece kafes sıcaklığı `T_l` (§2'deki `T`'ye eşdeğer) ve etkin soğurulan enerji yoğunluğunu besleyin — böylece 400 kHz × çok pas gibi uzun zaman ölçeğinde kolokasyon noktası sayısı ve hesap maliyeti patlamaz. İsterseniz TTM denklemlerini de doğrudan ikinci bir PDE-residual bloğu olarak ana loss'a ekleyip uçtan uca eğitebilirsiniz — bu durumda `T_e`, `T_l` ağın ek çıktıları olur.

## 7. Isıl Genleşme / Gerilme (kalite metriği için ikincil denklemler)

```
ε_th = α(T)·(T − T₀)                         (çizgisel genleşme)
σ_th = E/(1−ν) · α(T)·(T − T₀)                (kısıtlanmış termal gerilme, düzlemsel)
```

Bu terimler ablasyon derinliğini doğrudan etkilemez ama "yüksek işleme kalitesi" hedefinizde (çatlak/HAZ riski) ikincil çıktı olarak PINN'e (ek bir residual terimi ve ek çıktı nöronu olarak) eklenebilir; silikon için `α ≈ 2.6×10⁻⁶ /°C` kaynaklardan alınmıştır, çelik için farklı bir değerle (malzeme-koşullu alt ağ) değiştirilir.

## 8. PINN Mimarisine Haritalama — Transfer/Active Learning Bağlantısı

| PINN bileşeni | Sabit mi, öğrenilen mi? | Transfer stratejisi |
|---|---|---|
| PDE residual'ın fonksiyonel formu (∇·(k∇T) yapısı, enerji korunumu) | **Sabit** (fiziksel iskelet, tüm malzemelerde aynı) | Değiştirilmez, `L_PDE` formülü aynen kalır |
| Ana ağın gövdesi (T̂(x,y,z,t) tahmin eden MLP ağırlıkları) | Öğrenilen, çoğunlukla paylaşılabilir | Silicon'da pretrain → steel'e transfer et, gövdeyi dondur/hafif fine-tune |
| k(T), c_p(T), ρ, A(T) fonksiyonları (küçük alt-MLP veya öğrenilebilir skaler parametreler) | Öğrenilen, malzeme-koşullu | Silicon'da eğit → steel'e transfer et → az sayıda gerçek steel ölçümüyle fine-tune (active learning döngüsü, `L_data` ağırlığı artırılarak) |
| Kaynak terimi Q'nun geometrik kısmı (Gaussian profil, tarama) | Sabit (donanım/proses parametresi, malzemeden bağımsız) | Değiştirilmez |
| Ablasyon eşiği (T_vap, L_v) | Malzemeye özgü sabit/öğrenilen skaler | Steel için literatür değeriyle başlat, veriyle rafine et |

Bu ayrım, önceki abstract revizyonunda tanımladığınız iş akışıyla (silicon'da base model → transfer → active learning ile steel'e adaptasyon) birebir uyumludur: `L_PDE`'nin fiziksel formu ve ağ gövdesi malzeme-bağımsız kalırken, yalnızca malzeme-özgü katsayı alt ağları ve `L_data` terimindeki gerçek ölçümler döngüsel olarak güncellenir.

## Kaynaklar
- [Understanding Silicon Wafer Melting Point — WaferPro](https://waferpro.com/understanding-silicon-wafer-melting-point/)
- [Silicon Wafer Thermal Conductivity — UniversityWafer](https://www.universitywafer.com/silicon-wafer-thermal-conductivity.html)
- [Silicon Wafer Thermophysical Properties — NETZSCH](https://analyzing-testing.netzsch.com/tr/uygulamalar/fotovoltaik/silicon-wafer-thermophysical-properties)