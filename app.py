"""Prediksi Depresi (Random Forest) - Proyek UAS Machine Learning
Endy Irawan S | NIM 2455301059 | Politeknik Caltex Riau
Hanya untuk pembelajaran, BUKAN alat diagnosis."""
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

DATA_FILE = "depression_siap_model.csv"
ACCENT = "#2563EB"
SLEEP = ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"]
SLEEP_ID = {"Less than 5 hours": "Kurang dari 5 jam", "5-6 hours": "5-6 jam",
            "7-8 hours": "7-8 jam", "More than 8 hours": "Lebih dari 8 jam"}

st.set_page_config(page_title="Prediksi Depresi", page_icon="🧠", layout="centered")

st.markdown(f"""
<style>
  .block-container {{ max-width: 920px; padding-top: 2.2rem; padding-bottom: 3rem; }}
  [data-testid="stToolbar"], footer {{ visibility: hidden; }}
  header[data-testid="stHeader"] {{ background: transparent; }}
  .hero {{ padding: 1.4rem 1.6rem; border-radius: 14px; background: {ACCENT}; color: #fff; margin-bottom: 1rem; }}
  .hero h1 {{ margin: 0; font-size: 1.7rem; font-weight: 700; color: #fff; padding: 0; }}
  .hero p {{ margin: .35rem 0 0; font-size: .92rem; opacity: .9; color: #fff; }}
  .note {{ padding: .7rem 1rem; border-radius: 10px; background: #EFF6FF; border: 1px solid #BFDBFE;
           color: #1E3A8A; font-size: .88rem; margin-bottom: 1rem; }}
  .sec {{ font-size: .78rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
          color: #64748B; margin: .2rem 0 .4rem; }}
  .stat {{ background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: .9rem 1rem; }}
  .stat .l {{ font-size: .78rem; color: #64748B; }}
  .stat .v {{ font-size: 1.5rem; font-weight: 700; color: #0F172A; }}
  .res {{ border-radius: 14px; padding: 1.2rem 1.4rem; margin-top: .6rem; border: 1px solid; }}
  .res .t {{ font-size: .85rem; font-weight: 600; }}
  .res .p {{ font-size: 2.4rem; font-weight: 800; line-height: 1.1; margin: .2rem 0 .5rem; }}
  .res .bar {{ height: 8px; background: rgba(15,23,42,.1); border-radius: 99px; overflow: hidden; }}
  .res .bar > div {{ height: 100%; border-radius: 99px; }}
  .res .d {{ font-size: .88rem; margin-top: .7rem; }}
  .res.yes {{ background: #FEF2F2; border-color: #FECACA; color: #7F1D1D; }}
  .res.yes .bar > div {{ background: #DC2626; }}
  .res.no {{ background: #F0FDF4; border-color: #BBF7D0; color: #14532D; }}
  .res.no .bar > div {{ background: #16A34A; }}
  div[data-baseweb="tab-list"] {{ gap: .4rem; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Melatih model Random Forest...")
def train(_df, key):
    X, y = _df.drop(columns="Depression"), _df["Depression"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(Xtr, ytr)
    p = rf.predict(Xte)
    m = {"Accuracy": accuracy_score(yte, p), "Precision (Yes)": precision_score(yte, p),
         "Recall (Yes)": recall_score(yte, p), "F1 (Yes)": f1_score(yte, p)}
    return rf, list(X.columns), m, confusion_matrix(yte, p), (len(Xtr), len(Xte), 1 - yte.mean())


def fix_cgpa_scale(d):
    """Slider CGPA berskala 0-10 (sesuai laporan). Jika CSV berskala 0-1 (hasil
    pembagian ganda di notebook), kalikan 10 agar skalanya sama dengan input."""
    d = d.copy()
    if d["CGPA"].max() <= 1.0:
        d["CGPA"] = (d["CGPA"] * 10).round(2)
    return d


def get_data():
    if os.path.exists(DATA_FILE):
        return fix_cgpa_scale(pd.read_csv(DATA_FILE))
    st.warning(f"File `{DATA_FILE}` tidak ditemukan. Unggah file tersebut untuk melanjutkan.")
    up = st.file_uploader("Unggah depression_siap_model.csv", type="csv")
    return fix_cgpa_scale(pd.read_csv(up)) if up else None


def stat(label, value):
    return f'<div class="stat"><div class="l">{label}</div><div class="v">{value}</div></div>'


st.markdown("""
<div class="hero">
  <h1>Prediksi Depresi dengan Random Forest</h1>
  <p>Proyek UAS Machine Learning &middot; Endy Irawan S (2455301059) &middot; Politeknik Caltex Riau</p>
</div>
<div class="note">Aplikasi ini hanya untuk <b>pembelajaran</b> dan <b>bukan alat diagnosis</b>.
Hasilnya menggambarkan pola pada dataset survei, bukan kondisi kesehatan Anda yang sebenarnya.</div>
""", unsafe_allow_html=True)

df = get_data()
if df is None:
    st.stop()
rf, cols, metrics, cm, info = train(df, len(df))

tab1, tab2, tab3 = st.tabs(["Prediksi", "Kinerja Model", "Tentang"])

with tab1:
    with st.container(border=True):
        st.markdown('<div class="sec">Profil</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Jenis kelamin", ["Female", "Male"],
                              format_func=lambda x: {"Female": "Perempuan", "Male": "Laki-laki"}[x])
        age = c2.slider("Usia", 18, 60, 30)
        status = c3.selectbox("Status", ["Working Professional", "Student"],
                              format_func=lambda x: {"Working Professional": "Pekerja", "Student": "Pelajar/Mahasiswa"}[x])
        c4, c5 = st.columns(2)
        degree = c4.selectbox("Jenjang pendidikan", ["SMA", "Sarjana", "Magister", "Doktor"], index=1)
        if status == "Student":
            cgpa = c5.slider("CGPA (skala 0-10)", 5.0, 10.0, 7.5, 0.1)
        else:
            cgpa = 0.0
            c5.caption("CGPA otomatis 0 untuk pekerja (sesuai preprocessing).")

    with st.container(border=True):
        st.markdown('<div class="sec">Kebiasaan</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        sleep = c1.selectbox("Durasi tidur", SLEEP, index=2, format_func=lambda x: SLEEP_ID[x])
        diet = c2.selectbox("Pola makan", ["Unhealthy", "Moderate", "Healthy"], index=1,
                            format_func=lambda x: {"Unhealthy": "Tidak sehat", "Moderate": "Sedang", "Healthy": "Sehat"}[x])
        hours = c3.slider("Jam kerja/belajar per hari", 0, 12, 6)

    with st.container(border=True):
        st.markdown('<div class="sec">Tekanan dan kondisi</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        pressure = c1.slider("Tekanan akademik/kerja", 1, 5, 3)
        satisf = c2.slider("Kepuasan belajar/kerja", 1, 5, 3)
        fin = c3.slider("Tekanan finansial", 1, 5, 3)
        c4, c5 = st.columns(2)
        fam = c4.selectbox("Riwayat keluarga penyakit mental", ["No", "Yes"],
                           format_func=lambda x: {"No": "Tidak", "Yes": "Ada"}[x])
        sui = c5.selectbox("Pernah punya pikiran bunuh diri?", ["No", "Yes"],
                           format_func=lambda x: {"No": "Tidak", "Yes": "Pernah"}[x],
                           help="Fitur sensitif; pada eksperimen laporan, fitur ini sangat memengaruhi model.")

    if st.button("Prediksi", type="primary", use_container_width=True):
        row = {"Gender": int(gender == "Male"), "Age": age,
               "Working Professional or Student": int(status == "Student"), "CGPA": cgpa,
               "Sleep Duration": SLEEP.index(sleep) + 1,
               "Dietary Habits": {"Unhealthy": 1, "Moderate": 2, "Healthy": 3}[diet],
               "Have you ever had suicidal thoughts ?": int(sui == "Yes"),
               "Work/Study Hours": hours, "Financial Stress": fin,
               "Family History of Mental Illness": int(fam == "Yes"),
               "Pressure": float(pressure), "Satisfaction": float(satisf),
               "Stress_Gap": float(pressure - satisf)}
        for lv in ["Doktor", "Magister", "SMA", "Sarjana"]:
            row[f"Degree_Level_{lv}"] = int(degree == lv)
        x = pd.DataFrame([row]).reindex(columns=cols, fill_value=0)
        prob = float(rf.predict_proba(x)[0, 1])
        yes = prob >= 0.5
        title = "Prediksi model: Yes (mirip responden berlabel depresi)" if yes else "Prediksi model: No (mirip responden tanpa label depresi)"
        desc = ("Jika Anda atau orang di sekitar Anda merasa tertekan, pertimbangkan berbicara dengan orang yang "
                "dipercaya atau tenaga profesional kesehatan mental.") if yes else \
               "Ini hasil model pada dataset pembelajaran, bukan diagnosis medis."
        st.markdown(f"""
<div class="res {'yes' if yes else 'no'}">
  <div class="t">{title}</div>
  <div class="p">{prob*100:.1f}%</div>
  <div class="bar"><div style="width:{prob*100:.1f}%"></div></div>
  <div class="d">Probabilitas label &quot;Yes&quot; menurut model. {desc}</div>
</div>""", unsafe_allow_html=True)

with tab2:
    st.markdown(f"Data latih **{info[0]}** baris &middot; data uji **{info[1]}** baris &middot; "
                f"baseline (tebak &quot;No&quot; semua) **{info[2]*100:.1f}%**", unsafe_allow_html=True)
    cc = st.columns(4)
    for c, (k, v) in zip(cc, metrics.items()):
        c.markdown(stat(k, f"{v:.4f}"), unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="sec">Confusion matrix</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=13,
                    color="white" if v > cm.max() / 2 else "#0F172A")
        ax.set_xticks([0, 1], ["No", "Yes"]); ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        for s in ax.spines.values(): s.set_visible(False)
        plt.tight_layout(); st.pyplot(fig)
    with b:
        st.markdown('<div class="sec">Feature importance</div>', unsafe_allow_html=True)
        imp = pd.Series(rf.feature_importances_, index=cols).sort_values()
        fig2, ax2 = plt.subplots(figsize=(4.4, 3.6))
        ax2.barh(imp.index, imp.values, color=ACCENT)
        ax2.tick_params(labelsize=6.5)
        for s in ["top", "right"]: ax2.spines[s].set_visible(False)
        plt.tight_layout(); st.pyplot(fig2)
    st.caption("Feature importance menunjukkan fitur yang banyak dipakai model, bukan bukti sebab-akibat.")

with tab3:
    with st.container(border=True):
        st.markdown("""
**Dataset** &nbsp;Depression Survey/Dataset for Analysis (Kaggle, Suman Sharma), 2.556 baris, target `Depression` (Yes/No).

**Algoritma** &nbsp;Random Forest (100 pohon, `random_state=42`), pembagian data 80:20 stratified.

**Hasil di laporan** &nbsp;accuracy 95,9%, precision Yes 0,9487, recall Yes 0,8132, F1 Yes 0,8757
(cross-validation 5-fold: recall Yes rata-rata 0,7626).

**Keterbatasan** &nbsp;Data tidak seimbang (82,2% No dan 17,8% Yes). Definisi label dan cara pengumpulan data tidak
dijelaskan lengkap. Skala CGPA dan pengisian CGPA pekerja dengan 0 adalah asumsi preprocessing.
Hasil bukan diagnosis dan bukan bukti hubungan sebab-akibat.
""", unsafe_allow_html=True)
