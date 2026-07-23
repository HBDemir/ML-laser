# Process Diary 1 — Proje kurulumu, tek-güç → çoklu-güç ML, ilk GitHub push

**Tarih aralığı:** 24 Haziran 2026 – 9 Temmuz 2026
**Girdi verisi:** `DatasetMetadata11062025.xlsx` (132), `26082025_metadata.xlsx` (300), `01072026_metadata.xlsx` (45) — toplam 477 ölçüm, tek malzeme (Silicon Wafer)

## Yapılanlar

1. **Veri keşfi** — 3 metadata dosyası ve 5 review CSV'si (`review_Burak/Ecem/Seydi/alpta/sema.csv`) incelendi. Review dosyalarının iki ayrı inceleme turu olduğu görüldü (555 örnek / 3 kişi, 636 örnek / 2 kişi), toplam ilerleme ~%18.

2. **Tek-güç ML pipeline'ı (Power = 1.65 W)**
   - `ablation_matrix.py`: 31 tarama hızı × 3 geçiş sayısı ızgarası (93 hücre), 14 eksik hücre Gauss Süreci Regresyonu ile dolduruldu.
   - `ablation_ml_compare.py`: 6 model karşılaştırıldı (Linear, Poly d=3, SVR, RF, GBR, GPR). En iyi: **Polinom Regresyon (d=3)**, Stratified CV R²=0.889, RMSE=2.34 µm.
   - Çıktılar: `fig1`–`fig6` grafikleri, `ablation_predictions.csv`, `ablation_grid_predictions.csv`, `ml_comparison_results.csv`.

3. **Rapor ve sunum** — `rapor.html` (sonradan `rapor.pdf`) ve `sunum.html` (sonradan `sunum.pptx`) oluşturuldu. Kullanıcı isteği üzerine review/etiketleme bölümü kapsam dışına alındı, veri işleme + ML odaklı hale getirildi.

4. **Çoklu güç genişletmesi** — Metadata'daki `Range(micron)` sütununun profilometre ayarı değil, **gerçek ölçülen ablasyon derinliği** olduğu teyit edildi. `ablation_ml_compare_multipower.py` yazıldı:
   - Özellik seti `log(hız) + pass` → `log(hız) + pass + güç` olarak genişledi.
   - 4 güç seviyesi (1.45/1.60/1.65/1.85 W) birlikte modellendi, train/test ve CV güce göre stratify edildi.
   - En iyi model değişti: **Gradient Boosting**, CV R²=0.754, RMSE=3.49 µm (Polinom Regresyon çoklu güçte 6. sıraya düştü — tek güçte iyi çalışan yüzey diğer güçlere ekstrapole olmuyor).
   - Çıktılar: `fig7`–`fig9`, `ml_comparison_results_multipower.csv`.
   - Rapor/sunuma "Çoklu Güç Seviyesine Genişletme" bölümü eklendi (rapor 10 bölüme, sunum 13 slayta çıktı).

5. **GitHub'a ilk push** — `gh` CLI kurulup cihaz koduyla giriş yapıldı, repo oluşturuldu: **https://github.com/HBDemir/ML-laser** (public). Tek commit, 29 dosya.

## Bilinen kısıtlar (bu tur sonunda)
- Çoklu güç modelinde doğruluk tek-güç modeline göre düşük (0.754 vs 0.889) — düşük hızlarda (≤500 mm/s) belirgin ölçüm sıçramaları var.
- 1.45 W diğer güçlere göre daha az veriyle temsil ediliyordu (45 ölçüm).
- Tekil (güç, hız, pass) kombinasyonlarının büyük çoğunluğu tek ölçüme dayanıyor, tekrarlanabilirlik belirsizliği nicelenemiyor.

→ Devamı: [processdiary_2.md](processdiary_2.md)
