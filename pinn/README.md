# PINN — Physics-Informed Neural Network Prototipi (Silicon Wafer)

`PINN_guide.md`'deki formülasyonun ilk uygulaması: `finn/`'den farklı olarak ızgara/
sonlu-hacim çözücü yok — sıcaklık alanı `T(z,t;P,v,pass)` doğrudan bir sinir ağıyla
(`TemperatureNet`) parametrize ediliyor, governing equation otomatik türevle
hesaplanan bir PDE-rezidüel kaybı olarak `L_total = L_PDE + L_IC/BC + L_data`'ya giriyor.

## Dosyalar

- `pinn_model.py` — `TemperatureNet` (5 girdi: z_norm, τ, P_norm, v_norm, pass_norm →
  T), `MaterialCoeffs` (finn/'deki ile aynı, bilinçli kod tekrarı — bkz. docstring),
  kaynak terimi, ablasyon derinliği çıkarımı.
- `train_pinn.py` — Kolokasyon noktalarında PDE/IC/BC kaybı + veri kaybı, birleşik eğitim.
- `results/`, `figures/` — eğitim geçmişi, öğrenilen parametreler, tahminler, grafikler.

## Çalıştırma

```
cd pinn
python3 train_pinn.py --subset 80 --epochs 150
```

## Karşılaşılan ve düzeltilen bir hata: çıktı kalibrasyonu

İlk denemede ağın başlangıç çıktısı her zaman T0 (300K) civarında dar bir aralıkta
kalıyordu (T_vap=3538K'ye hiç yaklaşmıyordu) — bu yüzden veri kaybının gradyanı
tam sıfırdı, ağ hiçbir şey öğrenemiyordu. **Çözüm:** `TemperatureNet.calibrate()`
— eğitim öncesi bir kerelik, ham ağ çıktısını rastgele girdilerde örnekleyip
sıfır-ortalama/birim-varyansa normalize ediyor. Bu, seed'den bağımsız olarak
başlangıçta örneklerin bir kısmının T_vap'ı aşmasını garantiliyor (bkz. kod içi
yorumlar). Bu düzeltmeden sonra veri kaybı gerçekten hareket etmeye başladı.

## Sonuç (29.07.2026, subset=80, epochs=150)

- Eğitim **kararlı bir noktaya yakınsıyor** (RMSE epoch 40'tan itibaren 15.3 µm'de
  sabitleniyor, 110+ epoch boyunca fizik kayıpları iyileşse bile bozulmuyor).
- **Ama bu kararlı nokta dejenere bir çözüm:** model **her örnek için tam olarak 0 µm
  derinlik** tahmin ediyor (`results/pinn_predictions.csv`'de `depth_pred_soft_um` ve
  `depth_pred_hard_um` sütunlarının tamamı 0.0). RMSE=15.3µm, sadece "hiç ablasyon
  yok" tahmininin doğal hatası — R²=-3.925, FINN'in R²=-3.31'ine yakın ama ikisi de
  anlamlı bir kalibrasyon değil.

## Çapraz doğrulanmış bulgu: FINN ile aynı kök neden

`finn/README.md`'de belgelenen sorunla **birebir aynı mekanizma**: eşik-tabanlı
ablasyon kriterinde (§5a, gizli ısı yok) malzeme T_vap'ı geçtikten sonra da ısınmaya
devam ediyor — bu, optimizasyon açısından "ya hiç ablasyon yok ya da kontrolsüz
ısınma" arasında dar/kötü-koşullu bir geçiş bölgesi yaratıyor. PINN'in kolokasyon-
noktası tabanlı eğitiminde bu, ağın en kolay/güvenli çözüme (her yerde soğuk kal,
IC/BC/PDE kayıplarını ucuza tatmin et) çökmesine yol açtı. **İki farklı mimari
(sonlu-hacim FINN ve kolokasyon-tabanlı PINN) bağımsız olarak aynı sonuca vardı** —
bu, sorunun mimariden değil, ablasyon kriterinin fiziksel formülasyonundan
kaynaklandığını güçlü şekilde doğruluyor.

## Önerilen sonraki adım (her iki mimari için ortak)

FINN.md / PINN_guide.md §5b'deki **enerji-dengesi (latent heat) ablasyon kriterine**
geçmek: `f_abl = 1 eğer ∫Q dt ≥ ρ·(c_p·(T_vap−T0) + L_m + L_v)`. Bu, enerjinin bir
kısmının faz değişimine gitmesini sağlayarak T_vap sonrası kontrolsüz ısınmayı
doğal olarak durdurur — hem daha doğru fizik hem de eğitim için çok daha iyi
koşullu (dejenere çözüme çökmeyen) bir kayıp yüzeyi verir.

İkincil: veri/fizik kayıp ağırlıklarının (`--w-data`, `--w-pde` vb.) dikkatli
dengelenmesi veya kademeli ağırlıklandırma (curriculum: önce yalnızca veri kaybıyla
ısındır, sonra fizik kayıplarını kademeli ekle) da bu tuzağı azaltabilir — ama kök
neden §5b'ye geçmeden tam çözülmez.

## Bilinçli kısıtlamalar

`finn/README.md` ile aynı liste geçerli (1D, MLP yerine düşük-parametreli k(T)/c_p(T),
makroskopik/zaman-ortalamalı kaynak, sabit ρ, art arda pass'ler — bekleme yok).
