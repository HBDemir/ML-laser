# PINN — Physics-Informed Neural Network Prototipi (Silicon Wafer)

`PINN_guide.md`'deki formülasyonun uygulaması: `finn/`'den farklı olarak ızgara/
sonlu-hacim çözücü yok — sıcaklık alanı `T(z,t;P,v,pass)` doğrudan bir sinir ağıyla
(`TemperatureNet`) parametrize ediliyor, governing equation otomatik türevle
hesaplanan bir PDE-rezidüel kaybı olarak `L_total = L_PDE + L_IC/BC + L_data`'ya giriyor.

## Dosyalar

- `pinn_model.py` — `TemperatureNet` (5 girdi: z_norm, τ, P_norm, v_norm, pass_norm →
  T), `MaterialCoeffs` (finn/'deki ile aynı + §5b gizli ısıları L_m, L_v), kaynak
  terimi, **kapalı-form enerji-dengesi ablasyon derinliği** (`energy_balance_depth_um`).
- `train_pinn.py` — Kolokasyon noktalarında PDE/IC/BC kaybı + kapalı-form veri kaybı.
- `results/`, `figures/` — eğitim geçmişi, öğrenilen parametreler, tahminler, grafikler.

## Çalıştırma

```
cd pinn
python3 train_pinn.py --subset 0 --epochs 300 --batch-size 60 --lr 5e-3
```

(`--subset 0` = tüm 597 nokta; hızlı deneme için `--subset 100 --epochs 150`.)

## v1 → v2: §5a'dan §5b'ye geçiş

**v1 (eşik-tabanlı, §5a):** Veri kaybı, `T(z,t)` ağının `T_max(z)` profilinden
yumuşak-eşikle çıkarılan derinlikle hesaplanıyordu. Sonuç: **dejenere çözüm** —
model her örnek için 0 µm derinlik tahmin etmeye çöktü (R²=-3.93). `finn/`'de
(sonlu-hacim mimarisi) da **bağımsız olarak aynı sonuç** bulundu — iki farklı
mimarinin aynı köke varması, sorunun mimariden değil, gizli ısı içermeyen basit
eşik kriterinin kötü koşulluluğundan kaynaklandığını doğruladı.

**v2 (enerji-dengesi, §5b):** Matematiksel bir gözlem işi kökten değiştirdi:
kaynak terimi `Q(z,t)=μ_a·A·I(t)·exp(-μ_a z)` z ve t'de ayrışabilir olduğu için,
biriken enerji de ayrışıyor: `E(z) = E(0)·exp(-μ_a z)`. Eşik koşulunu
`E(z) ≥ E_thresh` için z'ye çözünce **kapalı-form bir derinlik formülü** çıkıyor:

```
z_abl = max(0, ln(E(0)/E_thresh) / μ_a)
E(0)  = pass_count · μ_a · A · [P/(w0·v)·√(2/π)]     (tek-geçiş Gaussian doz integrali,
                                                        sayısal integrasyonla doğrulandı)
E_thresh = ρ·(∫c_p dT + L_m + L_v)                    (T0→T_vap duyulur ısı + gizli ısılar)
```

Bu formül **T(z,t) ağına veya zaman-adımlı çözüme hiç ihtiyaç duymadan**, doğrudan
öğrenilebilir katsayılardan (A, μ_a, L_m, L_v, c_p) hesaplanıyor — sürekli, türevlenebilir,
ve ne "hiç ablasyon" ne "sınırsız ısınma" gibi patolojik uçlara sıkışmıyor. `T(z,t)`
ağı hâlâ var ama artık yalnızca PDE-rezidüel (ısı iletimi fiziği tutarlılığı, k(T)/c_p(T)
öğrenimi) için — derinlik tahmininin *birincil* kaynağı değil.

## Sonuç (29.07.2026, tüm veri, subset=0, epochs=300)

- **R² = 0.409, RMSE = 5.19 µm** — v1'in dejenere çözümünden (R²=-3.93) sonra ilk
  kez **gerçek, pozitif bir kalibrasyon** elde edildi.
- Eğitim düzgün ve kararlı yakınsıyor (~epoch 40-50'de RMSE 5.2µm'ye oturuyor, 250
  epoch boyunca bozulmuyor) — `figures/fig_pinn_loss_curves.png`.
- Tahmin-ölçüm grafiği (`figures/fig_pinn_pred_vs_measured.png`): düşük derinliklerde
  (0-15µm) diyagonale yakın, yüksek derinliklerde (20-40µm) bir miktar sıkışma/
  hafife alma var — logaritmik formülün doğal bir sınırlaması (sadece 8 skaler
  parametreyle — k0,n,cp0,cp_b,A,μ_a,L_m,L_v — 597 noktalık, çok değişkenli bir
  ilişkiyi özetlemeye çalışıyor).
- **Tablo-tabanlı ML (LightGBM CV R²=0.74) ile hâlâ kıyaslanamaz** ama artık aynı
  kategoride değil — 7-8 fiziksel anlamlı parametreyle R²=0.41'e ulaşmak, yüzlerce
  ağaç bölünmesi kullanan LightGBM'e kıyasla dikkat çekici bir parametre verimliliği.
- Öğrenilen parametreler (tüm veri): `A≈0.80` (soğurma), `μ_a≈342000 /m` (~2.9 µm
  penetrasyon derinliği), `L_m≈0.77 MJ/kg`, `L_v≈5.6 MJ/kg` (literatürden düşük ama
  aynı büyüklük mertebesinde — veri tarafından serbestçe fitlendi), `k0≈86 W/mK`,
  `c_p` T ile azalan bir eğilim öğrendi (literatürün tersi yönde — muhtemelen A ve
  μ_a ile dejenere/telafi edici bir kombinasyon, tek başına güvenilir yorumlanmamalı).

## Sonraki adımlar

1. **Parametre özdeşlenebilirliği (identifiability):** A, μ_a, L_m, L_v, cp birbirini
   telafi edebilecek şekilde etkileşiyor olabilir (aynı derinliği farklı kombinasyonlarla
   üretebilirler) — hangi kombinasyonların gerçekten kısıtlandığını görmek için
   parametre korelasyon/duyarlılık analizi yapılmalı.
2. Yüksek derinliklerdeki sıkışmayı gidermek için `A(T)` veya `μ_a`'yı sabit skaler
   yerine T'ye (veya güç/hıza) bağlı hafif bir fonksiyon yapmak denenebilir.
3. Silicon → Stainless Steel transfer öğrenimi (bkz. PINN_guide.md §8) — bu formülün
   malzeme-koşullu hale getirilmesi (A, μ_a, k0, n, cp0, L_m, L_v malzeme embedding'i
   ile üretilmesi) ve az sayıda çelik ölçümüyle fine-tune edilmesi.
4. T(z,t) ağının PDE-rezidüel katkısının gerçekte veri kaybını ne kadar iyileştirdiğini
   görmek için `--w-pde 0` ile bir ablasyon (kontrol) koşusu yapılabilir.

## Bilinçli kısıtlamalar

`finn/README.md` ile aynı liste geçerli (1D, düşük-parametreli k(T)/c_p(T), makroskopik/
zaman-ortalamalı kaynak, sabit ρ, art arda pass'ler — bekleme yok, malzeme kaybı/
kütle çıkarımı modellenmiyor — enerji dozu tüm pass'lerde aynı yüzeyden birikiyor
varsayılıyor).
