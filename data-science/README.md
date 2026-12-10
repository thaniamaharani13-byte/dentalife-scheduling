# Data Science — Dasbor Analitik Jadwal Klinik Dentalife

Bagian Data Science untuk proyek capstone ASAH 2026 Tim A26-CS287, *Sistem Penjadwalan Praktik Terintegrasi untuk Mendukung Transparansi dan Efisiensi Operasional Klinik Dentalife*.

Dasbor Streamlit ini menampilkan hasil notebook 02 (EDA) dan notebook 03 (model risiko pembatalan). Semua angka dihitung ulang dari `janji_bersih.csv` sesuai filter. Dengan filter bawaan, hasilnya sama dengan notebook 02.

> **Data dummy (sintetis).** Data dibuat tim sebagai pengganti data pasien asli. Jadwal praktik, durasi tindakan, dan pola pembatalan adalah asumsi tim, bukan kondisi nyata Klinik Dentalife.

## Struktur folder

Folder ini adalah bagian **Data Science** di repo `dentalife-scheduling`. Bagian lain (frontend, backend) berada di folder masing-masing.

```text
dentalife-scheduling/
├── data-science/                       # <- folder ini
│   ├── dashboard/
│   │   ├── dashboard.py                # aplikasi Streamlit
│   │   ├── requirements.txt            # library untuk dasbor (dibaca Streamlit Cloud)
│   │   ├── janji_bersih.csv                # output notebook 02
│   │   ├── model_prediksi_batal.joblib     # output notebook 03
│   │   ├── model_prediksi_batal_info.json  # ambang kategori & hasil evaluasi model
│   │   └── model_koefisien.json            # cadangan koefisien model (lihat catatan)
│   ├── data/
│   │   ├── janji_dummy.csv                 # output notebook 01
│   │   └── pesan_pasien_dummy.csv          # output notebook 01 (untuk tim Gen AI)
│   ├── notebooks/
│   │   ├── 01_data_dummy_capstone.ipynb
│   │   ├── 02_EDA_janji_capstone.ipynb
│   │   └── 03_model_prediksi_pembatalan.ipynb
│   ├── README.md
│   └── url.txt                     # alamat dasbor setelah deploy
├── frontend/                       # (tim Full-stack)
└── backend/                        # (tim Full-stack / Gen AI)
```

## Isi dasbor

| Bagian | Pertanyaan bisnis | Isi |
|---|---|---|
| KPI | - | Janji tercatat, janji terlaksana, tingkat batal, utilisasi jam praktik, pasangan jadwal bentrok |
| PB1 · Jam & Hari Sibuk | Kapan jadwal paling padat dan kapan masih banyak waktu kosong? | Jumlah janji dan utilisasi per jam, peta hari × jam, tabel per hari |
| PB2 · Beban Dokter | Apakah beban kerja antar-dokter seimbang? | Total jam terpakai vs utilisasi per dokter |
| PB3 · Pembatalan | Janji dengan ciri apa yang paling sering dibatalkan? | Tingkat batal per faktor (pasien baru, lead time, hari, sesi, keperluan, dokter, asal pencatatan) dengan selang kepercayaan 95%, ditambah alasan pembatalan |
| PB4 · Jadwal Bentrok | Apakah semua janji yang bertumpuk bisa ditemukan? | Daftar pasangan bentrok, baris uji yang terdeteksi, janji di luar jam praktik, unduhan skenario uji untuk tim Full-stack |
| Risiko Pembatalan | - | Skor dan kategori risiko (Tinggi/Sedang/Rendah) untuk janji setelah 2 Des 2026, unduhan CSV, kalkulator risiko satu janji |

Filter di sidebar: rentang tanggal (1 Sep - 2 Des 2026) dan dokter. Tab Risiko Pembatalan hanya mengikuti filter dokter.

## Cara menjalankan di laptop

1. Buka terminal pada folder `data-science`.
2. Instal dependensi:

   ```bash
   python -m pip install -r dashboard/requirements.txt
   ```

3. Jalankan dasbor:

   ```bash
   python -m streamlit run dashboard/dashboard.py
   ```

4. Browser akan membuka `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud

1. Pastikan folder ini sudah ada di branch `main` repo `dentalife-scheduling`.
2. Di [share.streamlit.io](https://share.streamlit.io), pilih **Create app**, lalu isi:
   - *Repository*: `ZAYORA/dentalife-scheduling`, *Branch*: `main`
   - *Main file path*: `data-science/dashboard/dashboard.py`
   - *Advanced settings* → *Python version*: **3.12**
3. Setelah aplikasi aktif, salin alamatnya ke `url.txt`.

## Catatan tentang model

- `dashboard/requirements.txt` mengunci `scikit-learn==1.6.1`, sama dengan versi saat model dilatih di notebook 03. File `.joblib` sering gagal dimuat di versi scikit-learn yang berbeda.
- Jika file `.joblib` tetap gagal dimuat, dasbor otomatis menghitung skor dari `model_koefisien.json`. File ini berisi koefisien dari pipeline yang sama (Logistic Regression, fitur pasien baru + lead time). Skornya sudah dicek sama persis dengan `prediksi_janji_mendatang.csv` dari notebook 03, termasuk ambang kategori 0,173 / 0,0998. Sumber skor yang sedang dipakai tertulis di bagian **Tentang model** pada tab Risiko Pembatalan.
- Jika model dilatih ulang, perbarui ketiga file model di folder `dashboard/` sekaligus.
- Kategori risiko adalah **prioritas konfirmasi ulang**, bukan kepastian bahwa janji akan batal.

## Cara membaca PB3

Batang biru tua menandai kelompok yang tetap di atas rata-rata setelah selang kepercayaannya dikoreksi untuk banyaknya kelompok yang dibandingkan (koreksi Bonferroni). Pada data ini, hanya **pasien baru** yang lolos. Hasil ini sejalan dengan notebook 02, yang menyimpulkan bahwa perbedaan antarhari, keperluan, dan asal pencatatan bisa terjadi karena kebetulan.
