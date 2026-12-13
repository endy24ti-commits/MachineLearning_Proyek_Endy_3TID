# Prediksi Depresi dengan Random Forest (Streamlit)

Proyek UAS Machine Learning - Endy Irawan S (2455301059), Politeknik Caltex Riau.
Aplikasi ini untuk pembelajaran dan **bukan alat diagnosis**.

## Isi folder
- `app.py` - aplikasi Streamlit
- `requirements.txt` - dependensi
- `.streamlit/config.toml` - tema tampilan (folder ini ikut diunggah ke GitHub)
- `depression_siap_model.csv` - data hasil preprocessing (CGPA berskala 0-10)

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratis (Streamlit Community Cloud)
1. Buat repository GitHub (publik), unggah `app.py`, `requirements.txt`, `depression_siap_model.csv`, `README.md`.
2. Buka https://share.streamlit.io lalu login dengan GitHub.
3. Klik **Create app** -> pilih repository, branch `main`, main file `app.py` -> **Deploy**.
4. Salin link aplikasi (`https://nama-app.streamlit.app`) dan cantumkan di laporan, PPT, serta Classroom.

Jika CSV tidak ada di repo, aplikasi akan menyediakan tombol unggah file.
