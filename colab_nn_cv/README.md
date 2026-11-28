# colab_nn_cv — grup bazlı 5-fold CV notebook girdileri

- `raw_points.csv`, `material_properties.csv`: `colab_nn` ile aynı girdiler.
- `laser_nn_colab_cv.ipynb`: notebook (notebooks/ içindekinin kopyası). Dış döngü 5-fold grup CV (4 malzeme birlikte), her fold'da iç valid ile ayar seçimi, Ti az-örnek eğrisi; raporlar OOF tabanlıdır (R², RMSE, MAE + 0.8 µm ölçüm toleransı: adj_r2, adj_rmse, tol_accuracy).

## Colab adımları
1. Zip'i açın; `raw_points.csv` ve `material_properties.csv` dosyalarını Drive'da `MyDrive/` (ya da `MyDrive/colab_nn_cv/`) altına koyun.
2. `laser_nn_colab_cv.ipynb`'yi Colab'da açın (Drive'dan veya Dosya > Not defterini yükle). Çalışma zamanı: CPU (GPU gerekmez).
3. İlk hücrede `FAST = False` olduğundan emin olun (duman testi için `True`, ~30 s).
4. Çalışma zamanı > Tümünü çalıştır. Drive izni istenir. Beklenen süre: ~40 dk (fold başına ~8 dk, aralık 35–50 dk).
5. Bağlantı koparsa: yeniden bağlanıp "Tümünü çalıştır" — `laser_nn_outputs_cv/fold_cache/` içindeki biten fold'lar atlanır. Ayarları (epoch, seed, R_REP, N_REPEATS, FAST) değiştirirseniz önce `MyDrive/laser_nn_outputs_cv` klasörünü silin (uyumsuzlukta hata verir).
6. Çıktılar: `MyDrive/laser_nn_outputs_cv/` (folds.csv, oof_base.csv, ti_curve_oof.csv, base_selection_per_fold.json, env.json, *.csv özetleri, PNG'ler). Bu klasörü indirip paylaşın.
