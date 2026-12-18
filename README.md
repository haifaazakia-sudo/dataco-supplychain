# Tugas Besar Analitika Data — DataCo

**Program Studi S1 Teknik Industri, UPN “Veteran” Jakarta**  
**Kelompok:** Haifa, Clarissa, Hazim (lengkapi kelas/nomor kelompok dan dosen pengampu sebelum pengumpulan)

## Struktur folder
- `data_raw/`: salinan data sumber yang dianonimkan untuk distribusi. Baris transaksi tetap dipertahankan, tetapi kolom email, nama, password, alamat, kode pos, kota/state pelanggan, dan koordinat dihapus. File access log berisi IP tidak disertakan karena tidak digunakan.
- `data_clean/`: data agregat per pesanan, kamus data, dan label cluster.
- `analysis/`: skrip reproduksi, log cleaning, tabel hasil, grafik, metrik model, dan prediksi holdout.
- `app/`: model terlatih, metadata, metrik, dan aplikasi Streamlit.
- `report/`: laporan Word/PDF, proposal, presentasi, dan workbook.
- `evidence/`: instrumen uji pengguna, log kontribusi, catatan eksperimen, dan checklist final.

## Cara menjalankan dari awal
1. Pastikan Python 3.10+ terpasang.
2. Buat virtual environment (opsional tetapi disarankan): `python -m venv .venv`.
3. Aktifkan environment, lalu jalankan `pip install -r requirements.txt`.
4. Dari folder proyek, jalankan `python analysis/run_analysis.py`. Skrip membaca `data_raw/DataCo_dataset_anonymized.zip`, melakukan agregasi, audit, EDA, pengujian statistik, melatih model, dan menulis hasil ke folder `analysis/`, `data_clean/`, dan `app/`.
5. Jalankan dashboard dengan `streamlit run app/app.py`.

## Sumber data dan target
Dataset: **DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS**, Constante, Silva, dan Pereira (2019), Mendeley Data, V5, DOI: https://doi.org/10.17632/8gx2fvg2k6.5. Lisensi pada halaman Mendeley Data: CC BY 4.0. Dataset yang dianalisis mencakup 180.519 baris item, 65.752 Order Id unik, periode 2015-01-01 s.d. 2018-01-31.

Unit analisis adalah satu `Order Id`. Pesanan dengan `Delivery Status = Shipping canceled` dikeluarkan dari denominator tingkat keterlambatan. Target `is_late=1` bila `Delivery Status = Late delivery`; selain itu 0 untuk pesanan yang tidak dibatalkan. Fitur model hanya menggunakan mode pengiriman, market, customer segment, jam/hari/bulan pemesanan, hari pengiriman terjadwal, nilai item agregat, kuantitas, dan jumlah baris item. Kolom hasil pengiriman aktual, status akhir, dan label sumber tidak digunakan sebagai fitur.

## Pembagian data dan seed
Data diurutkan menurut `order_dt` dan `Order Id`; 80% paling awal menjadi data latih dan 20% paling akhir menjadi data uji. Seed model: 42. Preprocessing kategorikal dan numerik berada di dalam `Pipeline`/`ColumnTransformer`, sehingga di-fit pada data latih. Model yang dibandingkan: DummyClassifier, LogisticRegression, RandomForestClassifier.

## Catatan interpretasi
- Model menghasilkan skor risiko, bukan kepastian; skor belum dikalibrasi secara khusus.
- Kategori prioritas di dashboard adalah kategori demonstrasi, bukan ambang operasional yang tervalidasi.
- Dataset berakhir Januari 2018; uji pada data baru diperlukan sebelum penerapan.
- Uji dua pengguna, bukti revisi dashboard, dan biaya intervensi aktual belum tersedia. Gunakan formulir pada `evidence/` untuk mencatat kegiatan nyata; jangan mengisi hasil fiktif.
- Nilai pesanan mengikuti satuan dataset; metadata sumber tidak memastikan mata uang, sehingga laporan tidak mengasumsikan IDR/USD.

## Pembagian kontribusi (rancangan, konfirmasi oleh kelompok)
- **Haifa:** koordinator, perumusan masalah/KPI, validasi definisi target, interpretasi hasil, laporan final dan presentasi.
- **Clarissa:** kamus data, audit kualitas, EDA dan visualisasi, pemeriksaan konsistensi angka, dokumentasi.
- **Hazim:** skrip Python/pipeline model, evaluasi teknis, dashboard Streamlit, README dan pengujian input.

## Penggunaan AI
AI digunakan sebagai alat bantu penyusunan struktur, penulisan kode awal, interpretasi dan penyuntingan bahasa. Seluruh hasil numerik dihasilkan ulang melalui skrip Python yang disertakan; kelompok wajib memeriksa kode, angka, asumsi, sumber, dan narasi sebelum pengumpulan serta menyatakan penggunaan AI sesuai kebijakan dosen.
