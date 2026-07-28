# FINN — 1D Isı İletimi Prototipi (Silicon Wafer)

`FINN.md`'deki governing equation'ın 1D (yalnızca derinlik ekseni), fiziksel iskeleti
sabit tutup malzeme katsayılarını (k(T), c_p(T), soğurma A, optik derinlik μ_a)
öğrenen bir sürümü. Tablo-tabanlı ML pipeline'ından (`scripts/`, `results/`,
`reports/`) tamamen ayrı, farklı bir modelleme yaklaşımı — bu yüzden kendi klasöründe.

## Dosyalar

- `finn_model.py` — Fiziksel çekirdek: `MaterialCoeffs` (öğrenilebilir k/c_p/A/μ_a),
  `FVGrid`, sonlu-hacim yarı-örtük (semi-implicit) çözücü, hareketli Gaussian lazer
  kaynağı, yumuşak/sert eşik tabanlı ablasyon derinliği.
- `train_finn.py` — Veri yükleme (process_3 ile aynı dedup), eğitim döngüsü, grafikler.
- `results/finn_predictions.csv`, `finn_training_history.csv`, `finn_learned_params.csv`
- `figures/` — kayıp eğrisi, öğrenilen k(T)/c_p(T), tahmin vs ölçüm.

## Çalıştırma

```
cd finn
python3 train_finn.py --subset 100 --epochs 25
```

`--subset 0` tüm 597 noktayla eğitir (çok daha yavaş — bkz. "Hesaplama maliyeti").

## İlk sonuç (29.07.2026, subset=100, epochs=25)

- RMSE 55.1 → **14.9 µm** (25 epoch'ta, kayıp eğrisi düzgün azalıyor).
- R² = **-3.31** (hâlâ ortalamayı tahmin etmekten kötü) — tablo-tabanlı ML modelleriyle
  (LightGBM CV R²=0.74) **kıyaslanabilir değil**, bu beklenen bir durum: yalnızca 25
  epoch, 100 örnek alt küme, ve aşağıdaki bilinen kısıtlamalarla ilk prototip.

## Önemli bulgu: eşik-tabanlı ablasyon kriteri kötü koşullu

Sıcaklık alanı, geniş bir hız aralığında (10–3000 mm/s → dwell süresi 3 kat değişiyor)
ya **hiç T_vap'a ulaşmıyor** (derinlik=0) ya da **tüm ızgara boyunca aşıyor** (derinlik=
domain sınırı) — ara bölge dar. Bunun nedeni: FINN.md §5a'daki basit eşik kriterinde
gizli ısı (latent heat) yutulmuyor, yani malzeme T_vap'ı geçtikten sonra da ısınmaya
devam ediyor (gerçekte enerji faz değişimine gidip sıcaklık artışını yavaşlatır).
Bu, gradyanların çoğu örnekte doygunlaşmasına (sıfıra yakın) neden oluyor — eğitim
15-20 epoch boyunca yavaş ilerliyor, sonra bazı örnekler doygunluktan çıkınca hızlanıyor.

**Öğrenilen k(T) ve c_p(T) bunu kısmen telafi ediyor ama fiziksel olarak şüpheli:**
öğrenilen c_p(T), 3500 K'de literatürün ~8 katına (5600 J/kg·K) çıkıyor — bu gerçek bir
malzeme özelliği değil, modelin "aşırı ısınmayı yavaşlatma" için bulduğu bir işe yarar
ama fizik-dışı bir kısayol (gizli ısı yutucusunun eksikliğini c_p şişirerek telafi ediyor).

## Önerilen sonraki adım

FINN.md §5b'deki **enerji-dengesi (latent heat) ablasyon kriterine** geçmek: malzeme
T_vap'a ulaştığında enerjinin bir kısmı faz değişimine gitsin (gizli ısı L_v, L_m),
sıcaklık artışı doğal olarak yavaşlasın. Bu, hem fiziksel olarak daha doğru hem de
eğitim için çok daha iyi koşullu bir kayıp yüzeyi verir (runaway/doygunluk problemi
kökten çözülür). İkinci öncelik: pass'ler arası bekleme süresi varsayımı (şu an
art arda, bekleme yok) gerçek tarama zamanlamasıyla kalibre edilmeli.

## Bilinçli kısıtlamalar (bkz. `finn_model.py` docstring'i)

- Yalnızca 1D (derinlik ekseni), lateral (x,y) ısı yayılımı yok.
- k(T), c_p(T) küçük-parametreli fiziksel form (MLP değil) — 597 nokta ile
  kısıtlanan bir ters problemde tam MLP büyük olasılıkla underdetermined olur.
- 400 kHz tekil pulslar çözülmüyor, makroskopik/zaman-ortalamalı kaynak kullanıldı
  (FINN.md §6'nın önerdiği gibi).
- ρ (yoğunluk) sabit, yalnızca k/c_p/A/μ_a öğreniliyor.
- T_vap = 3538 K (silikon kaynama noktası, FINN.md dışı literatür değeri) sabit.

## Hesaplama maliyeti

Pass sayısına göre gruplanmış batched simülasyon (~12 adım/pass, örtük 60×60 çözüm).
100 örnek × 25 epoch ≈ 23 saniye (CPU). Tüm 597 noktayla tam eğitim ~5-6× daha
yavaş olur; büyük `--epochs` ile tam veri kalibrasyonu ayrı, uzun bir koşu olarak
planlanmalı.
