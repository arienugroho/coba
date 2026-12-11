# ==============================================================================
# APLIKASI DEPLOYMENT & TESTING MODEL CRISP-DM (STREAMLIT)
# Studi Kasus : Student Performance (Prediksi Risiko Akademik Siswa)
# Arsitektur  : Scikit-Learn Pipeline + RandomForestClassifier(class_weight='balanced')
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
)

# ------------------------------------------------------------------------------
# 1. KONFIGURASI HALAMAN & GAYA TAMPILAN
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Deployment & Testing CRISP-DM: Student Performance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 0.85rem;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# 2. GENERATOR DATASET SINTETIS BERBASIS KARAKTERISTIK KAGGLE STUDENT PERFORMANCE
#    (Dapat diganti dengan pd.read_csv('Student_performance_data _.csv') lokal)
# ------------------------------------------------------------------------------
@st.cache_data
def load_student_performance_data(n_samples: int = 2392, random_state: int = 42) -> pd.DataFrame:
    """
    Membuat dataset Student Performance yang mencerminkan distribusi dataset Kaggle
    beserta ketidakseimbangan kelas (Imbalanced Class) untuk menguji efektivitas
    Pipeline + class_weight='balanced'.
    Target:
      - 0 = Aman / Performa Baik (GPA >= 2.0) -> Kelas Mayoritas (~76%)
      - 1 = Berisiko Akademik (GPA < 2.0)     -> Kelas Minoritas (~24%)
    """
    rng = np.random.default_rng(random_state)

    age = rng.integers(15, 19, size=n_samples)
    gender = rng.choice(["Male", "Female"], size=n_samples)
    ethnicity = rng.choice(
        ["Caucasian", "African American", "Asian", "Other"],
        p=[0.50, 0.21, 0.20, 0.09],
        size=n_samples,
    )
    parental_education = rng.choice(
        ["None", "High School", "Some College", "Bachelor's", "Higher"],
        p=[0.10, 0.30, 0.38, 0.17, 0.05],
        size=n_samples,
    )
    study_time = np.round(rng.uniform(0.5, 20.0, size=n_samples), 1)
    absences = rng.integers(0, 30, size=n_samples)
    tutoring = rng.choice(["Yes", "No"], p=[0.30, 0.70], size=n_samples)
    parental_support = rng.choice(
        ["None", "Low", "Moderate", "High", "Very High"],
        p=[0.10, 0.20, 0.35, 0.25, 0.10],
        size=n_samples,
    )
    extracurricular = rng.choice(["Yes", "No"], p=[0.38, 0.62], size=n_samples)
    sports = rng.choice(["Yes", "No"], p=[0.30, 0.70], size=n_samples)
    music = rng.choice(["Yes", "No"], p=[0.20, 0.80], size=n_samples)
    volunteering = rng.choice(["Yes", "No"], p=[0.16, 0.84], size=n_samples)

    # Simulasi perhitungan GPA realistis (0.00 - 4.00) berdasarkan ke-12 fitur
    support_bonus = np.select(
        [
            parental_support == "None",
            parental_support == "Low",
            parental_support == "Moderate",
            parental_support == "High",
            parental_support == "Very High",
        ],
        [0.0, 0.15, 0.30, 0.45, 0.60],
    )
    edu_bonus = np.select(
        [
            parental_education == "None",
            parental_education == "High School",
            parental_education == "Some College",
            parental_education == "Bachelor's",
            parental_education == "Higher",
        ],
        [0.0, 0.04, 0.08, 0.12, 0.16],
    )
    tutoring_bonus = np.where(tutoring == "Yes", 0.25, 0.0)
    extra_bonus = np.where(extracurricular == "Yes", 0.10, 0.0)
    sports_bonus = np.where(sports == "Yes", 0.06, 0.0)
    music_bonus = np.where(music == "Yes", 0.07, 0.0)
    vol_bonus = np.where(volunteering == "Yes", 0.04, 0.0)
    noise = rng.normal(0, 0.26, size=n_samples)

    gpa = (
        2.25
        + (study_time * 0.048)
        - (absences * 0.072)
        + support_bonus
        + edu_bonus
        + tutoring_bonus
        + extra_bonus
        + sports_bonus
        + music_bonus
        + vol_bonus
        + noise
    )
    gpa = np.clip(np.round(gpa, 2), 0.0, 4.0)

    # Target biner untuk Deteksi Dini Risiko Akademik (Kelas Minoritas = 1)
    academic_risk = (gpa < 2.0).astype(int)

    df = pd.DataFrame(
        {
            "Age": age,
            "Gender": gender,
            "Ethnicity": ethnicity,
            "ParentalEducation": parental_education,
            "StudyTimeWeekly": study_time,
            "Absences": absences,
            "Tutoring": tutoring,
            "ParentalSupport": parental_support,
            "Extracurricular": extracurricular,
            "Sports": sports,
            "Music": music,
            "Volunteering": volunteering,
            "GPA_Aktual": gpa,
            "AcademicRisk": academic_risk,
        }
    )

    # Sisipkan sedikit missing values (NaN) agar Pipeline Imputer teruji nyata
    missing_idx_study = rng.choice(df.index, size=25, replace=False)
    missing_idx_supp = rng.choice(df.index, size=20, replace=False)
    df.loc[missing_idx_study, "StudyTimeWeekly"] = np.nan
    df.loc[missing_idx_supp, "ParentalSupport"] = np.nan

    return df


# ------------------------------------------------------------------------------
# 3. PEMBANGUNAN PIPELINE + CLASS WEIGHT (BEBAS DATA LEAKAGE)
# ------------------------------------------------------------------------------
@st.cache_resource
def train_deployment_pipeline(n_estimators: int = 150, max_depth: int = 8):
    """
    Membangun dan melatih Scikit-Learn Pipeline lengkap menggunakan 12 fitur prediktor
    (StudentID dibuang di Data Preparation; GPA & GradeClass menjadi target):
    1. Train-Test Split terlebih dahulu (80% Train, 20% Hold-out Test Set).
    2. ColumnTransformer (Imputer + StandardScaler untuk numerik, Imputer + OneHotEncoder untuk kategorikal).
    3. RandomForestClassifier dengan class_weight='balanced' untuk menangani ketidakseimbangan kelas.
    """
    df = load_student_performance_data()

    feature_cols = [
        "Age",
        "Gender",
        "Ethnicity",
        "ParentalEducation",
        "StudyTimeWeekly",
        "Absences",
        "Tutoring",
        "ParentalSupport",
        "Extracurricular",
        "Sports",
        "Music",
        "Volunteering",
    ]
    X = df[feature_cols]
    y = df["AcademicRisk"]

    # Isolasi Hold-Out Test Set sejak awal (Stratified agar proporsi kelas terjaga)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_features = ["Age", "StudyTimeWeekly", "Absences"]
    categorical_features = [
        "Gender",
        "Ethnicity",
        "ParentalEducation",
        "Tutoring",
        "ParentalSupport",
        "Extracurricular",
        "Sports",
        "Music",
        "Volunteering",
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Pipeline Utama + Class Weight Balanced
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    class_weight="balanced",  # Menyeimbangkan bobot kelas minoritas (Berisiko)
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Validasi silang internal (Stratified 5-Fold CV) pada X_train
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model_pipeline, X_train, y_train, cv=cv, scoring="f1")

    # Fit model final pada seluruh X_train
    model_pipeline.fit(X_train, y_train)

    # Evaluasi objektif pada Hold-Out Test Set
    y_pred = model_pipeline.predict(X_test)
    y_proba = model_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "cv_f1_mean": float(np.mean(cv_f1)),
        "cv_f1_std": float(np.std(cv_f1)),
        "test_f1": float(f1_score(y_test, y_pred)),
        "test_recall": float(recall_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred)),
        "test_roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Aman (GPA >= 2.0)", "Berisiko (GPA < 2.0)"],
            output_dict=True,
        ),
        "class_distribution": y.value_counts().to_dict(),
    }

    return model_pipeline, metrics, feature_cols


# ------------------------------------------------------------------------------
# 4. HEADER & SIDEBAR KONFIGURASI MODEL
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <div style="font-size: 0.8rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #a5b4fc;">
            CRISP-DM Fase 6: Deployment &amp; Interactive Testing GUI
        </div>
        <h1 style="margin: 0.25rem 0; font-size: 1.75rem;">
            🎓 Sistem Peringatan Dini Risiko Akademik Siswa
        </h1>
        <p style="margin: 0; font-size: 0.92rem; color: #cbd5e1;">
            Arsitektur Model: <code>Scikit-Learn Pipeline</code> + <code>RandomForestClassifier(class_weight='balanced')</code>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Parameter Model Pipeline")
    st.caption("Model dilatih menggunakan `Pipeline` terisolasi untuk mencegah *Data Leakage* dan `class_weight='balanced'` untuk menangani kelas minoritas.")

    n_estimators = st.slider("Jumlah Pohon (`n_estimators`)", min_value=50, max_value=300, value=150, step=25)
    max_depth = st.slider("Kedalaman Maksimal (`max_depth`)", min_value=3, max_value=15, value=8, step=1)
    decision_threshold = st.slider(
        "Ambang Batas Keputusan Risiko (Threshold)",
        min_value=0.20,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Turunkan threshold (mis. 0.40) jika kampus ingin lebih sensitif menangkap siswa berisiko (Recall lebih tinggi).",
    )

    st.divider()
    st.info(
        "**Mengapa `class_weight='balanced'`?**\n\n"
        "Jumlah siswa berisiko (GPA < 2.0) lebih sedikit dibanding siswa aman (~24% vs 76%). "
        "Penalti bobot otomatis mencegah model bias ke kelas mayoritas."
    )

# Jalankan / muat Pipeline terlatih
try:
    pipeline, eval_metrics, feature_columns = train_deployment_pipeline(n_estimators, max_depth)
except Exception as err:
    st.error(f"Terjadi kesalahan saat membangun Pipeline model: {err}")
    st.stop()

# ------------------------------------------------------------------------------
# 5. TABS UTAMA GUI DEPLOYMENT & TESTING
# ------------------------------------------------------------------------------
tab_single, tab_batch, tab_audit = st.tabs(
    [
        "🧑‍🎓 1. Testing Prediksi Individu (Real-Time)",
        "📂 2. Batch Testing via Upload CSV",
        "📊 3. Ringkasan Evaluasi Pipeline & Class Weight",
    ]
)

# ==============================================================================
# TAB 1: TESTING PREDIKSI INDIVIDU (FORM INTERAKTIF)
# ==============================================================================
with tab_single:
    st.subheader("Simulasi Input Data Siswa Baru (Inferensi Langsung ke Pipeline)")
    st.write(
        "Masukkan profil akademik siswa di bawah ini. Data mentah akan otomatis melewati tahap "
        "**Imputasi &rarr; Scaling / One-Hot Encoding &rarr; Prediksi Model** di dalam `Pipeline`."
    )

    col_form, col_result = st.columns([1.15, 1], gap="large")

    with col_form:
        with st.form("student_testing_form"):
            st.markdown("##### 1. Demografi & Latar Belakang Keluarga")
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Usia Siswa (Age)", min_value=14, max_value=22, value=17, step=1)
                gender = st.selectbox("Jenis Kelamin (Gender)", options=["Female", "Male"])
            with c2:
                ethnicity = st.selectbox(
                    "Etnis (Ethnicity)",
                    options=["Caucasian", "African American", "Asian", "Other"],
                )
                parental_education = st.selectbox(
                    "Pendidikan Orang Tua (ParentalEducation)",
                    options=["None", "High School", "Some College", "Bachelor's", "Higher"],
                    index=2,
                )

            st.markdown("##### 2. Kebiasaan Belajar & Dukungan")
            c3, c4 = st.columns(2)
            with c3:
                study_time = st.slider(
                    "Jam Belajar / Minggu (StudyTimeWeekly)",
                    min_value=0.0,
                    max_value=25.0,
                    value=6.5,
                    step=0.5,
                )
                absences = st.slider(
                    "Ketidakhadiran (Absences)",
                    min_value=0,
                    max_value=30,
                    value=16,
                    step=1,
                )
            with c4:
                tutoring = st.selectbox("Bimbingan Belajar (Tutoring)", options=["No", "Yes"])
                parental_support = st.selectbox(
                    "Dukungan Orang Tua (ParentalSupport)",
                    options=["None", "Low", "Moderate", "High", "Very High"],
                    index=1,
                )

            st.markdown("##### 3. Aktivitas Non-Akademik")
            c5, c6, c7, c8 = st.columns(4)
            with c5:
                extracurricular = st.selectbox("Extracurricular", options=["No", "Yes"])
            with c6:
                sports = st.selectbox("Sports", options=["No", "Yes"])
            with c7:
                music = st.selectbox("Music", options=["No", "Yes"])
            with c8:
                volunteering = st.selectbox("Volunteering", options=["No", "Yes"])

            submitted = st.form_submit_button("🔍 Jalankan Prediksi Risiko Akademik (12 Fitur)", use_container_width=True, type="primary")

    with col_result:
        # Susun 1 baris DataFrame mentah persis seperti 12 fitur dataset Kaggle
        input_df = pd.DataFrame(
            [
                {
                    "Age": age,
                    "Gender": gender,
                    "Ethnicity": ethnicity,
                    "ParentalEducation": parental_education,
                    "StudyTimeWeekly": study_time,
                    "Absences": absences,
                    "Tutoring": tutoring,
                    "ParentalSupport": parental_support,
                    "Extracurricular": extracurricular,
                    "Sports": sports,
                    "Music": music,
                    "Volunteering": volunteering,
                }
            ]
        )

        # Prediksi probabilitas kelas minoritas (1 = Berisiko Akademik)
        risk_prob = float(pipeline.predict_proba(input_df)[0][1])
        is_at_risk = risk_prob >= decision_threshold

        st.markdown("#### Hasil Inferensi Model Pipeline")
        if is_at_risk:
            st.error(
                f"### ⚠️ STATUS: BERISIKO AKADEMIK (GPA < 2.0)\n"
                f"**Probabilitas Risiko:** `{risk_prob * 100:.1f}%` (Threshold: `{decision_threshold * 100:.0f}%`)"
            )
            st.progress(min(1.0, risk_prob))
            st.warning(
                "**Rekomendasi Tindakan Intervensi (Business Action):**\n"
                "- Jadwalkan sesi konseling dengan dosen/guru wali minggu ini.\n"
                "- Daftarkan siswa ke program *peer tutoring* wajib.\n"
                "- Lakukan pemantauan kehadiran harian & komunikasi dengan orang tua."
            )
        else:
            st.success(
                f"### ✅ STATUS: PERFORMA AMAN (GPA ≥ 2.0)\n"
                f"**Probabilitas Risiko:** `{risk_prob * 100:.1f}%` (Threshold: `{decision_threshold * 100:.0f}%`)"
            )
            st.progress(min(1.0, risk_prob))
            st.info(
                "**Rekomendasi Tindakan:**\n"
                "- Pertahankan pola jam belajar mingguan dan kehadiran saat ini.\n"
                "- Pantau berkala pada evaluasi tengah semester berikutnya."
            )

        with st.expander("Lihat Payload Input Mentah yang Dikirim ke Pipeline"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: BATCH TESTING VIA UPLOAD CSV
# ==============================================================================
with tab_batch:
    st.subheader("Pengujian Massal (Batch Prediction) untuk Data Satu Kelas / Angkatan")
    st.write(
        "Unggah file CSV berisi data siswa baru untuk memprediksi status risiko secara serentak, "
        "atau gunakan template data uji yang disediakan di bawah ini."
    )

    sample_batch = load_student_performance_data(n_samples=25, random_state=99)[feature_columns]
    csv_template = sample_batch.to_csv(index=False).encode("utf-8")

    col_dl, col_up = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="⬇️ Unduh Template CSV (25 Siswa)",
            data=csv_template,
            file_name="template_uji_siswa_baru.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_up:
        uploaded_file = st.file_uploader("Upload File CSV Data Siswa", type=["csv"])

    batch_df = None
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            missing_cols = [c for c in feature_columns if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Kolom wajib berikut tidak ditemukan pada file CSV: {missing_cols}")
                batch_df = None
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")
    else:
        st.caption("Menampilkan pratinjau hasil *batch testing* menggunakan 25 sampel data uji bawaan:")
        batch_df = sample_batch.copy()

    if batch_df is not None:
        probs = pipeline.predict_proba(batch_df[feature_columns])[:, 1]
        preds = np.where(probs >= decision_threshold, "Berisiko (GPA < 2.0)", "Aman (GPA >= 2.0)")

        result_df = batch_df.copy()
        result_df["Probabilitas_Risiko (%)"] = np.round(probs * 100, 1)
        result_df["Prediksi_Status"] = preds

        risk_count = int((probs >= decision_threshold).sum())
        safe_count = len(result_df) - risk_count

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Siswa Diuji", f"{len(result_df)} siswa")
        m2.metric("Terdeteksi Berisiko", f"{risk_count} siswa", delta="Prioritas Intervensi", delta_color="inverse")
        m3.metric("Status Aman", f"{safe_count} siswa")

        st.dataframe(result_df, use_container_width=True)

        result_csv = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Hasil Prediksi Batch (CSV)",
            data=result_csv,
            file_name="hasil_prediksi_risiko_siswa.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 3: AUDIT EVALUASI PIPELINE & CLASS WEIGHT
# ==============================================================================
with tab_audit:
    st.subheader("Verifikasi Kualitas Model (`Pipeline` + `class_weight='balanced'`)")
    st.write(
        "Menampilkan hasil validasi silang internal (*Stratified 5-Fold CV*) dan pengujian pada "
        "**20% Hold-Out Test Set** untuk memastikan kelas minoritas (*Berisiko Akademik*) terdeteksi dengan baik."
    )

    dist = eval_metrics["class_distribution"]
    st.caption(
        f"Distribusi Kelas Dataset: **Aman (0)** = `{dist.get(0, 0)}` siswa | "
        f"**Berisiko (1 - Minoritas)** = `{dist.get(1, 0)}` siswa (`class_weight='balanced'` aktif)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("CV F1-Score (Mean ± Std)", f"{eval_metrics['cv_f1_mean']:.3f} ± {eval_metrics['cv_f1_std']:.3f}")
    k2.metric("Test Recall (Kelas Berisiko)", f"{eval_metrics['test_recall']:.3f}")
    k3.metric("Test Precision (Kelas Berisiko)", f"{eval_metrics['test_precision']:.3f}")
    k4.metric("Test ROC-AUC Score", f"{eval_metrics['test_roc_auc']:.3f}")

    c_cm, c_rep = st.columns([1, 1.3], gap="large")
    with c_cm:
        st.markdown("#### Confusion Matrix (Hold-Out Test Set)")
        cm = eval_metrics["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Aktual: Aman (0)", "Aktual: Berisiko (1)"],
            columns=["Prediksi: Aman (0)", "Prediksi: Berisiko (1)"],
        )
        st.dataframe(cm_df, use_container_width=True)
        st.caption(
            "Fokus utama deteksi dini akademik adalah meminimalkan **False Negative** "
            "(siswa berisiko yang lolos terdeteksi aman)."
        )

    with c_rep:
        st.markdown("#### Classification Report Detail")
        rep_df = pd.DataFrame(eval_metrics["classification_report"]).transpose()
        st.dataframe(rep_df.style.format("{:.3f}", na_rep="-"), use_container_width=True)