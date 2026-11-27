# Colab payload — Si -> Steel -> Al -> Ti continual learning

Test etiketi bu pakette YOK. Çalıştırma `notebooks/continual_colab.ipynb` ile yapılır.

## Adımlar (Colab)
1. Runtime > Change runtime type > GPU (T4 yeterli).
2. `colab_payload_continual.zip` dosyasını Google Drive'a yükle (örn. `MyDrive/continual/`).
3. Notebook'u aç; 3. hücrenin üstündeki `DRIVE_DIR` / `ZIP_NAME` değişkenlerini ayarla.
4. Hücreleri sırayla çalıştır: ortam -> torch pin -> Drive+zip -> MANIFEST doğrulama
   (uyuşmazlıkta durur) -> payload testleri -> smoke (CPU, ve GPU varsa CUDA)
   `smoke_reference.csv` ile karşılaştırma -> `--phase select`.
5. `--phase select` kesilirse aynı hücreyi tekrar çalıştır: ckpt (Drive) ile kaldığı
   yerden sürer. Çıktılar `DRIVE_DIR/continual_out/select/`; zip'lenip indirilir.
6. Yerelde: `python scripts/continual_verify_outputs.py <indirilen select klasörü>`.
7. SEÇİM commit'lendikten SONRA (commit 2) son hücreyi çalıştır: `--phase final
   --selection <commit'li selected_config.json>`; çıktı zip'i indirilir ve yerelde
   `continual_verify_outputs.py --selection <commit'li dosya>` ile doğrulanır.

## Dosyalar
points.csv (etiketsiz öznitelikler + bölme), labels_dev.csv (yalnız dev etiketleri),
replay_buffer.csv, continual_train.py (tek kaynak), continual_grid.json,
test_continual_train.py (transfer_common'a bağlı test payload'da atlanır),
smoke_reference.csv (yerel CPU referansı), MANIFEST.sha256.

Not: continual_train.py CSV'leri `continual_splits.csv`, `continual_dev_labels.csv`,
`continual_replay_buffer.csv` adlarıyla bekler; notebook bu adlarla bir çalışma
dizini (`work/results`) hazırlar (içerik/sha aynı).
