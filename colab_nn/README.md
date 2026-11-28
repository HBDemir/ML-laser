# colab_nn — Colab notebook girdileri

- `raw_points.csv`: ham ölçüm satırları (tc.METADATA_FILES_3MAT_V2; 21072026 ve 25112026 hariç). Sütunlar: material, power_W, scan_speed_mms, pass_count, depth_um, sample_date, sample_no, source_file.
- `material_properties.csv`: A, R, k, Cp, rho, Tm_C (°C), Lf (J/kg), alpha (m²/s) + sabitler `SPOT_M` = 15e-6 m (spot çapı), `T0_K` = 293 K (ortam sıcaklığı) (her satırda tekrarlanır).
- `laser_nn_colab.ipynb`: notebook (notebooks/ içindekinin kopyası).

Yeniden üretim: `python scripts/export_colab_raw.py`
