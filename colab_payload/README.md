# colab_payload — Aşama B.2 (MTNN az-örnek taraması) Colab veri paketi

Repodaki mevcut verilerin Colab için paketlenmiş hâli (xlsx okumaya gerek yok).
Hiçbir şey yeniden üretilmedi; dosyalar `results/` altındaki kaynaklardan kopyalandı/ayıklandı.

| Dosya | İçerik | Kaynak |
|---|---|---|
| `silicon_features_targets.csv` | 597 Silicon noktası: `point_index, power, scan_speed, pass_count, depth_um` | `results/transfer_splits_silicon.csv` (fold sütunu atıldı) |
| `steel_features_targets.csv` | 44 Steel noktası, aynı sütunlar | `results/transfer_splits_steel_full.csv` (fold sütunu atıldı) |
| `transfer_splits_steel_fewshot.csv` | Dondurulmuş split'ler: 13 n x 50 rep x 44 nokta = 28.600 satır (`n, rep, point_index, power, scan_speed, pass_count, depth_um, split`) | `results/transfer_splits_steel_fewshot.csv` |
| `lightgbm_fewshot_raw.csv` | LightGBM referansı, (n, rep) bazlı R²/RMSE (650 satır) | `results/lightgbm_fewshot_raw.csv` |
| `lightgbm_fewshot_raw_predictions.csv` | LightGBM nokta-bazlı tahminler | `results/lightgbm_fewshot_raw_predictions.csv` |

Eğitim kodu paketin içinde değil; notebook'un 3. kod hücresi
`transfer_mtnn_vectorized.py`'yi (repodaki `scripts/` kopyası) Colab'a yazar.
Özellikler kodda üretilir: `[log(scan_speed), pass_count, power]` (transfer_common.make_features ile aynı).

Notebook: `notebooks/mtnn_fewshot_colab.ipynb`. Çıktılar: `results/mtnn_fewshot_predictions.csv`,
`results/mtnn_fewshot_raw.csv`.
