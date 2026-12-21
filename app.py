
"""
Aplikasi Streamlit: Analisis PCR (Principal Component Regression)
Topik: frekuensi memasak sarapan sendiri dalam seminggu.

Logika analisis diambil dari notebook EDA_PCR_HC3.ipynb.
"""
import io
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import streamlit as st
from scipy.stats import shapiro, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Analisis Frekuensi Memasak Sarapan Sendiri",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;}
    h1 {font-weight: 700; letter-spacing: -0.01em;}
    h2, h3 {font-weight: 650;}
    [data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.28);
        border-left: 4px solid #5E1914;
        border-radius: 6px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.8;}
    .subjudul {font-size: 1.05rem; opacity: 0.78; margin-top: -0.6rem; margin-bottom: 1.2rem; max-width: 62rem;}
    .hero {
        background: #5E1914; color: #FFFFFF; padding: 2rem 2.2rem; border-radius: 8px;
        margin-bottom: 1.4rem;
    }
    .hero h1 {color: #FFFFFF; margin: 0 0 .4rem 0; font-size: 2rem;}
    .hero p {margin: 0; font-size: 1.05rem; line-height: 1.55; max-width: 52rem; color: #FFFFFF;}
    </style>
    """,
    unsafe_allow_html=True,
)
sns.set_theme(style="whitegrid")

# ----------------------------------------------------------------------------
# Konstanta data (sama dengan notebook)
# ----------------------------------------------------------------------------
DEFAULT_FILE = "data_mentah_eda_final_2___1_.xlsx"

Y_COL = "Berapa kali dalam 1 minggu, Anda memasak sarapan sendiri?"
X_SPEARMAN_COLS = [
    "Pukul berapa biasanya Anda mulai menyiapkan sarapan?",
    "Berapa menit waktu yang biasanya Anda perlukan untuk memasak sarapan?",
    "Berapa rata-rata biaya yang Anda keluarkan untuk membuat sarapan dalam sekali masak?",
    "Seberapa besar pengaruh keterbatasan waktu di pagi hari terhadap keputusan Anda untuk memasakan sarapan di rumah?",
    "Seberapa yakin Anda dengan kemampuan memasak Anda di rumah?",
    "Berapa kali dalam 1 minggu, Anda tidak memasak sarapan karena bahan makanan di rumah tidak tersedia/habis ?",
    "Berapa rata-rata biaya yang Anda keluarkan untuk membeli bahan makanan dalam 1 minggu?",
    "Dalam berapa hari bahan makanan untuk membuat sarapan habis tanpa tersisa kurun waktu 1 minggu?",
    "Berapa kali dalam 1 minggu Anda memilih memasak sarapan di rumah karena harga makanan di luar lebih mahal?",
    "Berapa biaya yang dapat Anda hemat ketika memasak sarapan di rumah daripada membeli sarapan di luar rumah?",
    "Berapa kali dalam 1 minggu Anda menyiapkan sarapan untuk dibawa sebagai bekal?",
    "Dalam 1 minggu, berapa jumlah/jenis menu makanan berbeda yang Anda buat untuk sarapan?",
]
X_COLS = [
    "Seberapa yakin Anda dengan kemampuan memasak Anda di rumah?",
    "Berapa kali dalam 1 minggu, Anda tidak memasak sarapan karena bahan makanan di rumah tidak tersedia/habis ?",
    "Berapa kali dalam 1 minggu Anda memilih memasak sarapan di rumah karena harga makanan di luar lebih mahal?",
    "Berapa kali dalam 1 minggu Anda menyiapkan sarapan untuk dibawa sebagai bekal?",
]
XN = ["X1", "X2", "X3", "X4"]
ALPHA = 0.05


# ----------------------------------------------------------------------------
# Fungsi bantu tampilan
# ----------------------------------------------------------------------------
def show_df(df, fmt=None, height=None, index=True):
    """Tampilkan DataFrame selebar kontainer, dengan format angka opsional."""
    obj = df
    if fmt:
        obj = df.style.format(fmt, na_rep="NA")
    kwargs = {"height": height} if height else {}
    if not index:
        kwargs["hide_index"] = True
    try:
        st.dataframe(obj, width="stretch", **kwargs)
    except Exception:
        st.dataframe(obj, use_container_width=True, **kwargs)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def page_header(judul, subjudul=None):
    st.title(judul)
    if subjudul:
        st.markdown(f'<p class="subjudul">{subjudul}</p>', unsafe_allow_html=True)


def fmt_p(p):
    return f"{p:.4g}" if pd.notna(p) else "NA"


# ----------------------------------------------------------------------------
# Pemuatan data
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Membaca file Excel ...")
def read_excel_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(data))


@st.cache_data(show_spinner="Membaca file Excel ...")
def read_excel_path(path: str) -> pd.DataFrame:
    return pd.read_excel(path)


def find_default_file():
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.getcwd()):
        path = os.path.join(folder, DEFAULT_FILE)
        if os.path.exists(path):
            return path
    return None


# ----------------------------------------------------------------------------
# Seluruh analisis (mengikuti urutan dan logika notebook)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Menjalankan analisis PCR, mohon tunggu ...")
def run_analysis(df_raw: pd.DataFrame) -> dict:
    R = {}

    # ---- Sel 1: korelasi Spearman ------------------------------------------
    kolom_diperlukan = X_SPEARMAN_COLS + [Y_COL]
    kolom_tidak_ada = [k for k in kolom_diperlukan if k not in df_raw.columns]
    if kolom_tidak_ada:
        return {"error": "Kolom berikut tidak ditemukan di data mentah. Periksa kembali ejaan nama kolom:\n- "
                + "\n- ".join(kolom_tidak_ada)}

    data_spearman = df_raw[kolom_diperlukan].copy().apply(pd.to_numeric, errors="coerce")
    hasil = []
    for i, kol_x in enumerate(X_SPEARMAN_COLS, start=1):
        pasangan = data_spearman[[kol_x, Y_COL]].dropna()
        if len(pasangan) < 3:
            rho, p_value = np.nan, np.nan
        else:
            rho, p_value = spearmanr(pasangan[kol_x], pasangan[Y_COL])

        nilai_abs = abs(rho) if pd.notna(rho) else np.nan
        if pd.isna(nilai_abs):
            kekuatan = "Tidak dapat dihitung"
        elif nilai_abs < 0.20:
            kekuatan = "Sangat lemah"
        elif nilai_abs < 0.40:
            kekuatan = "Lemah"
        elif nilai_abs < 0.60:
            kekuatan = "Sedang"
        elif nilai_abs < 0.80:
            kekuatan = "Kuat"
        else:
            kekuatan = "Sangat kuat"
        if pd.isna(rho):
            arah = "Tidak dapat ditentukan"
        elif rho > 0:
            arah = "Positif"
        elif rho < 0:
            arah = "Negatif"
        else:
            arah = "Tidak ada arah"
        if pd.isna(p_value):
            signifikansi = "Tidak dapat ditentukan"
        elif p_value < 0.05:
            signifikansi = "Signifikan"
        else:
            signifikansi = "Tidak signifikan"

        hasil.append({
            "Variabel": f"X{i}",
            "Indikator X": kol_x,
            "Variabel Y": Y_COL,
            "N valid": len(pasangan),
            "Koefisien Spearman (rho)": rho,
            "p-value (2-tailed)": p_value,
            "Arah hubungan": arah,
            "Kekuatan hubungan": kekuatan,
            "Signifikansi (alpha = 0,05)": signifikansi,
        })
    tabel_spearman = pd.DataFrame(hasil)
    valid_p = tabel_spearman["p-value (2-tailed)"].notna()
    tabel_spearman["p-value BH"] = np.nan
    tabel_spearman["Signifikan setelah BH (5%)"] = False
    if valid_p.any():
        reject_bh, p_adj_bh, _, _ = multipletests(
            tabel_spearman.loc[valid_p, "p-value (2-tailed)"], alpha=0.05, method="fdr_bh")
        tabel_spearman.loc[valid_p, "p-value BH"] = p_adj_bh
        tabel_spearman.loc[valid_p, "Signifikan setelah BH (5%)"] = reject_bh
    R["tabel_spearman"] = tabel_spearman
    R["hasil_signifikan"] = tabel_spearman[
        tabel_spearman["p-value (2-tailed)"] < 0.05].sort_values("p-value (2-tailed)")

    # ---- Sel 2-4: seleksi variabel -----------------------------------------
    df_sel = df_raw[X_COLS + [Y_COL]].copy()
    rows = []
    for selected_col in X_COLS:
        original_position = X_SPEARMAN_COLS.index(selected_col) + 1
        row = tabel_spearman.loc[tabel_spearman["Variabel"] == f"X{original_position}"].iloc[0]
        rows.append({
            "Prediktor PCR": f"X{len(rows) + 1}",
            "Indikator asal Spearman": f"X{original_position}",
            "Indikator": selected_col,
            "rho Spearman": row["Koefisien Spearman (rho)"],
            "p-value": row["p-value (2-tailed)"],
            "p-value BH": row["p-value BH"],
            "Signifikan setelah BH": bool(row["Signifikan setelah BH (5%)"]),
        })
    R["selected_spearman_check"] = pd.DataFrame(rows)
    R["df_sel_head"] = df_sel.head()

    df = df_sel.rename(columns={X_COLS[0]: "X1", X_COLS[1]: "X2", X_COLS[2]: "X3", X_COLS[3]: "X4", Y_COL: "Y"})

    # ---- Sel 5: cleaning ---------------------------------------------------
    df = df.apply(pd.to_numeric, errors="coerce")
    R["missing_before"] = df.isna().sum().to_frame("Jumlah missing")
    R["n_duplikat"] = int(df.duplicated().sum())
    n_awal = len(df)
    df = df.dropna(subset=XN + ["Y"]).reset_index(drop=True)
    R["n_awal"], R["n_akhir"] = n_awal, len(df)
    if len(df) < 5:
        return {"error": "Data bersih kurang dari 5 baris; 5-fold cross-validation tidak dapat dijalankan."}
    R["minmax"] = df.agg(["min", "max"]).T.rename(columns={"min": "Minimum", "max": "Maksimum"})
    constant_cols = [c for c in XN if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        return {"error": f"Variabel X berikut konstan setelah cleaning: {constant_cols}. "
                         "Periksa data dan tentukan penanganannya sebelum melanjutkan PCR."}
    R["df"] = df

    # ---- Sel 6-9: EDA -------------------------------------------------------
    desc = df.describe().T
    desc["skewness"] = df.skew(numeric_only=True)
    desc["kurtosis"] = df.kurtosis(numeric_only=True)
    R["desc"] = desc
    R["corr"] = df[XN + ["Y"]].corr(method="pearson")

    # ---- Sel 10: standardisasi ---------------------------------------------
    X = df[XN].copy()
    y = df["Y"].copy()
    scaler_full = StandardScaler()
    X_std = scaler_full.fit_transform(X)
    X_std_df = pd.DataFrame(X_std, columns=XN, index=df.index)
    R.update(X=X, y=y, scaler_full=scaler_full, X_std=X_std,
             std_mean=X_std_df.mean().to_frame("Mean"),
             std_sd=X_std_df.std(ddof=0).to_frame("Std deviasi"))

    # ---- Sel 11-12: PCA ----------------------------------------------------
    pca_full = PCA(n_components=len(XN))
    pca_full.fit(X_std)
    pc_names = [f"PC{i}" for i in range(1, len(XN) + 1)]
    explained = pca_full.explained_variance_ratio_ * 100
    cumulative = np.cumsum(explained)
    ev = pd.DataFrame({
        "Eigenvalue": pca_full.explained_variance_,
        "Explained Variance (%)": explained,
        "Kumulatif (%)": cumulative}, index=pc_names)
    loadings = pd.DataFrame(pca_full.components_.T, index=XN, columns=pc_names)
    R.update(pc_names=pc_names, cumulative=cumulative, ev=ev, loadings=loadings)

    # ---- Sel 13: CV untuk memilih K ----------------------------------------
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    hasil_cv = []
    for k in range(1, len(XN) + 1):
        pipeline = make_pipeline(StandardScaler(), PCA(n_components=k), LinearRegression())
        y_pred_cv = cross_val_predict(pipeline, X, y, cv=kf)
        hasil_cv.append({
            "Jumlah PC": k,
            "CV RMSE": np.sqrt(mean_squared_error(y, y_pred_cv)),
            "CV MAE": mean_absolute_error(y, y_pred_cv),
            "CV R²": r2_score(y, y_pred_cv),
            "Kumulatif Variansi (%)": cumulative[k - 1]})
    cv_table = pd.DataFrame(hasil_cv).set_index("Jumlah PC")
    k_kaiser = int((ev["Eigenvalue"] > 1).sum())
    idx_80 = np.flatnonzero(cumulative >= 80)
    k_80 = int(idx_80[0] + 1) if len(idx_80) else None
    K = int(cv_table["CV RMSE"].idxmin())
    R.update(cv_table=cv_table, k_kaiser=k_kaiser, k_80=k_80, K=K)

    # ---- Sel 14: nested CV -------------------------------------------------
    X_nested = X.reset_index(drop=True)
    y_nested = pd.Series(np.asarray(y, dtype=float)).reset_index(drop=True)
    outer_cv = KFold(n_splits=5, shuffle=True, random_state=2026)
    oof_pred = np.full(len(y_nested), np.nan)
    selected_k_outer = []
    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_nested), start=1):
        X_train, X_test = X_nested.iloc[train_idx], X_nested.iloc[test_idx]
        y_train = y_nested.iloc[train_idx]
        inner_cv = KFold(n_splits=5, shuffle=True, random_state=1000 + fold)
        inner_rmse = {}
        for k in range(1, len(XN) + 1):
            pipe = make_pipeline(StandardScaler(), PCA(n_components=k), LinearRegression())
            pred_inner = cross_val_predict(pipe, X_train, y_train, cv=inner_cv)
            inner_rmse[k] = np.sqrt(mean_squared_error(y_train, pred_inner))
        k_best = min(inner_rmse, key=inner_rmse.get)
        selected_k_outer.append(k_best)
        outer_model = make_pipeline(StandardScaler(), PCA(n_components=k_best), LinearRegression())
        outer_model.fit(X_train, y_train)
        oof_pred[test_idx] = outer_model.predict(X_test)
    R["nested_summary"] = pd.DataFrame({
        "Metrik": ["Nested CV RMSE", "Nested CV MAE", "Nested CV R²"],
        "Nilai": [np.sqrt(mean_squared_error(y_nested, oof_pred)),
                  mean_absolute_error(y_nested, oof_pred),
                  r2_score(y_nested, oof_pred)]})
    R.update(selected_k_outer=selected_k_outer, oof_pred=oof_pred, y_nested=y_nested)

    # ---- Sel 15-17: model PCR ----------------------------------------------
    pca = PCA(n_components=K).fit(X_std)
    pcs = [f"PC{i + 1}" for i in range(K)]
    Z = pd.DataFrame(pca.transform(X_std), columns=pcs)
    model = sm.OLS(y.values, sm.add_constant(Z)).fit()
    y_hat = model.predict(sm.add_constant(Z, has_constant="add"))
    residuals = y.to_numpy() - np.asarray(y_hat)
    R.update(pca=pca, Z=Z, model=model, y_hat=y_hat, residuals=residuals,
             model_summary=str(model.summary()))

    R["metrics_insample"] = pd.DataFrame({"Nilai": {
        "R² in-sample": r2_score(y, y_hat),
        "Adjusted R²": model.rsquared_adj,
        "RMSE in-sample": np.sqrt(mean_squared_error(y, y_hat)),
        "MAE in-sample": mean_absolute_error(y, y_hat),
        "F-statistic": model.fvalue,
        "p-value uji F": model.f_pvalue}})
    R["metrics_cv"] = cv_table.loc[[K], ["CV RMSE", "CV MAE", "CV R²", "Kumulatif Variansi (%)"]]

    R["coef_pc"] = pd.DataFrame({
        "Koefisien": model.params, "Std. Error": model.bse,
        "t-statistic": model.tvalues, "p-value": model.pvalues})
    gamma = np.asarray(model.params)[1:]
    beta_std = pca.components_.T @ gamma
    beta_original = beta_std / scaler_full.scale_
    intercept_original = float(model.params.iloc[0] - np.dot(beta_original, scaler_full.mean_))
    R["coef_x"] = pd.DataFrame({
        "Koefisien terstandardisasi": beta_std,
        "Koefisien pada skala asli": beta_original}, index=XN)
    R["beta_std"] = beta_std
    persamaan = f"Ŷ = {intercept_original:.4f}"
    for col, beta in zip(XN, beta_original):
        tanda = "+" if beta >= 0 else "−"
        persamaan += f" {tanda} {abs(beta):.4f}({col})"
    R["persamaan"] = persamaan
    R["interpretasi"] = [
        f"Setiap kenaikan 1 satuan {c}, Y diperkirakan {'meningkat' if b > 0 else 'menurun'} sebesar {abs(b):.3f}."
        for c, b in zip(XN, beta_original)]

    # ---- Sel 19-30: uji asumsi dan diagnostik ------------------------------
    y_array = np.asarray(y, dtype=float).reshape(-1)
    y_pred = np.asarray(model.fittedvalues, dtype=float).reshape(-1)
    residual = np.asarray(model.resid, dtype=float).reshape(-1)
    X_design = np.asarray(model.model.exog, dtype=float)
    n = len(y_array)
    R.update(y_array=y_array, y_pred=y_pred, residual=residual, X_design=X_design, n=n)

    shapiro_stat, shapiro_p = shapiro(residual)
    R.update(shapiro_stat=shapiro_stat, shapiro_p=shapiro_p)

    Z_vif = pd.DataFrame(np.asarray(Z), columns=list(Z.columns))
    Z_vif_const = sm.add_constant(Z_vif, has_constant="add")
    R["vif_table"] = pd.DataFrame([
        {"Variabel": nama, "VIF": variance_inflation_factor(Z_vif_const.to_numpy(), j)}
        for j, nama in enumerate(Z_vif.columns, start=1)])

    bp = het_breuschpagan(residual, X_design)
    white = het_white(residual, X_design)
    R.update(bp=bp, white=white)
    R["hetero_table"] = pd.DataFrame([
        {"Uji": "Breusch-Pagan", "LM Statistic": bp[0], "LM p-value": bp[1],
         "F Statistic": bp[2], "F p-value": bp[3]},
        {"Uji": "White", "LM Statistic": white[0], "LM p-value": white[1],
         "F Statistic": white[2], "F p-value": white[3]}])

    R["dw"] = sm.stats.stattools.durbin_watson(residual)
    reset = linear_reset(model, power=2, use_f=True)
    R["reset"] = reset

    influence = OLSInfluence(model)
    cooks_d = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag
    student_resid = influence.resid_studentized_external
    cook_cutoff = 4 / n
    cook_table = pd.DataFrame({
        "Observasi_ke": np.arange(1, n + 1),
        "Cooks_Distance": cooks_d,
        "Leverage": leverage,
        "Studentized_Residual": student_resid})
    cook_table["Status_pemeriksaan"] = np.where(
        cook_table["Cooks_Distance"] > cook_cutoff,
        "Perlu diperiksa lebih lanjut", "Tidak melewati batas penyaringan")
    cook_flag = cooks_d > cook_cutoff
    R.update(cooks_d=cooks_d, cook_cutoff=cook_cutoff, cook_flag=cook_flag,
             cook_table=cook_table.sort_values("Cooks_Distance", ascending=False))

    model_hc3 = model.get_robustcov_results(cov_type="HC3")
    nama_parameter = model.model.exog_names
    R["model_hc3"] = model_hc3
    R["hc3_table"] = pd.DataFrame({
        "Koefisien OLS": np.asarray(model.params),
        "SE OLS": np.asarray(model.bse),
        "P-value OLS": np.asarray(model.pvalues),
        "Koefisien HC3": np.asarray(model_hc3.params),
        "SE HC3": np.asarray(model_hc3.bse),
        "t HC3": np.asarray(model_hc3.tvalues),
        "P-value HC3": np.asarray(model_hc3.pvalues)}, index=nama_parameter)
    R["hc3_inference"] = pd.DataFrame({
        "Koefisien": np.asarray(model_hc3.params),
        "SE robust HC3": np.asarray(model_hc3.bse),
        "t robust HC3": np.asarray(model_hc3.tvalues),
        "p-value robust HC3": np.asarray(model_hc3.pvalues),
        "CI 95% bawah": np.asarray(model_hc3.conf_int())[:, 0],
        "CI 95% atas": np.asarray(model_hc3.conf_int())[:, 1]}, index=nama_parameter)

    if cook_flag.sum() > 0 and (n - cook_flag.sum()) > X_design.shape[1]:
        X_sens = X_design[~cook_flag, :]
        y_sens = y_array[~cook_flag]
        model_sens_ols = sm.OLS(y_sens, X_sens).fit()
        model_sens_hc3 = model_sens_ols.get_robustcov_results(cov_type="HC3")
        R["sensitivity_table"] = pd.DataFrame({
            "Koefisien PCR penuh": np.asarray(model.params),
            "Koefisien sensitivitas": np.asarray(model_sens_ols.params),
            "P-value HC3 penuh": np.asarray(model_hc3.pvalues),
            "P-value HC3 sensitivitas": np.asarray(model_sens_hc3.pvalues)}, index=nama_parameter)
        R["n_sens"] = len(y_sens)
    else:
        R["sensitivity_table"] = pd.DataFrame()
        R["n_sens"] = None

    R["ringkasan_uji"] = pd.DataFrame([
        ["Normalitas Shapiro-Wilk", shapiro_p, "p-value > 0,05",
         "Tidak ada bukti kuat penyimpangan normalitas" if shapiro_p > ALPHA else "Residual terindikasi tidak normal"],
        ["Breusch-Pagan", bp[1], "p-value > 0,05",
         "Tidak ada bukti kuat heteroskedastisitas" if bp[1] > ALPHA else "Terdapat heteroskedastisitas"],
        ["White Test", white[1], "p-value > 0,05",
         "Tidak ada bukti kuat heteroskedastisitas" if white[1] > ALPHA else "Terdapat heteroskedastisitas"],
        ["Durbin-Watson", R["dw"], "Mendekati 2", "Lihat nilai dan struktur/urutan data"],
        ["Ramsey RESET", float(reset.pvalue), "p-value > 0,05",
         "Tidak ada bukti kuat kesalahan spesifikasi" if reset.pvalue > ALPHA else "Ada indikasi kesalahan spesifikasi"],
        ["Cook's Distance", int(cook_flag.sum()), "Jumlah observasi > 4/n",
         f"Periksa {int(cook_flag.sum())} observasi; jangan otomatis dihapus"],
    ], columns=["Pengujian", "Nilai", "Pedoman", "Interpretasi"])

    return R


def build_excel(R) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        R["tabel_spearman"].to_excel(w, sheet_name="Spearman", index=False)
        R["ev"].to_excel(w, sheet_name="Eigenvalue PCA")
        R["loadings"].to_excel(w, sheet_name="Loading PCA")
        R["cv_table"].to_excel(w, sheet_name="CV jumlah PC")
        R["coef_pc"].to_excel(w, sheet_name="Koefisien PC")
        R["coef_x"].to_excel(w, sheet_name="Koefisien X")
        R["hc3_inference"].to_excel(w, sheet_name="Inferensi HC3")
        R["ringkasan_uji"].to_excel(w, sheet_name="Ringkasan uji", index=False)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Halaman: Beranda
# ----------------------------------------------------------------------------
def page_beranda(R, df_raw):
    st.markdown(
        """
        <div class="hero">
          <h1>Analisis Faktor yang Memengaruhi Keputusan Seseorang untuk Memasak Sarapan Di Rumah</h1>
          <p>Faktor apa saja yang berkaitan dengan seberapa sering mahasiswa memasak sarapan sendiri
          dalam satu minggu?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Jumlah Responden", R["n_akhir"])
    k2.metric("Jumlah Variabel X", len(XN))
    k3.metric("Komponen Terpilih", R["K"])
    k4.metric("R² in-sample", f"{R['model'].rsquared:.3f}")
    k5.metric("R² nested CV", f"{R['nested_summary'].loc[2, 'Nilai']:.3f}")

    st.write("")
    kiri, kanan = st.columns([1.15, 1])
    with kiri:
        st.subheader("Alur analisis")
        alur = pd.DataFrame({
            "Menu": ["Data", "Korelasi Spearman", "Eksplorasi Data", "Analisis PCA",
                     "Pemilihan Komponen", "Hasil Regresi PCR", "Uji Asumsi", "Kesimpulan Analisis"],
            "Isi": [
                " Tampilan data, kualitas data, dan variabel dipilih",
                "Seleksi awal 12 indikator terhadap Y",
                "Statistik deskriptif, box plot, scatter plot, korelasi Pearson",
                "Standardisasi, eigenvalue, scree plot, loading",
                "Cross-validation dan nested CV",
                "Ringkasan model, evaluasi, koefisien, dan persamaan",
                "Normalitas, VIF, heteroskedastisitas, RESET, Cook's D, HC3",
                "Ringkasan seluruh hasil dan unduhan tabel",
            ]})
        show_df(alur, index=False)

    with st.expander("Variabel yang digunakan dalam model"):
        peta = pd.DataFrame({
            "Kode": XN + ["Y"],
            "Pertanyaan pada kuesioner": X_COLS + [Y_COL],
            "Peran": ["Prediktor"] * 4 + ["Variabel respons"]})
        show_df(peta, index=False)


# ----------------------------------------------------------------------------
# Halaman: Data
# ----------------------------------------------------------------------------
def page_data(R, df_raw):
    page_header("Data", "Gambaran data yang dipakai, kualitas datanya, dan variabel yang masuk ke model.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Baris data mentah", df_raw.shape[0])
    c2.metric("Kolom data mentah", df_raw.shape[1])
    c3.metric("Jumlah Data Bersih", R["n_akhir"])

    tab1, tab2, tab3 = st.tabs(["Tampilan data", "Kualitas data", "Variabel terpilih"])
    with tab1:
        st.caption("Hanya kolom yang dipakai dalam analisis. Kolom identitas responden tidak digunakan.")
        kolom_analisis = X_SPEARMAN_COLS + [Y_COL]
        ringkas = df_raw[kolom_analisis].copy()
        ringkas.columns = [f"X{i}" for i in range(1, 13)] + ["Y"]
        show_df(ringkas.head(20))
        with st.expander("Keterangan Variabel"):
            kamus = pd.DataFrame({
                "Variabel": [f"X{i}" for i in range(1, 13)] + ["Y"],
                "Pertanyaan": X_SPEARMAN_COLS + [Y_COL]})
            show_df(kamus, index=False)
    with tab2:
        a, b = st.columns(2)
        with a:
            st.markdown("**Missing value pada X dan Y terpilih**")
            show_df(R["missing_before"])
            st.metric("Baris dengan kombinasi nilai X dan Y yang sama", R["n_duplikat"])
        with b:
            st.markdown("**Nilai minimum dan maksimum**")
            show_df(R["minmax"])
            st.caption(f"Baris sebelum cleaning: {R['n_awal']}. Baris setelah menghapus missing: {R['n_akhir']}. "
                       f"Baris dihapus: {R['n_awal'] - R['n_akhir']}.")
    with tab3:
        show_df(R["selected_spearman_check"],
                {"rho Spearman": "{:.4f}", "p-value": "{:.6g}", "p-value BH": "{:.6g}"}, index=False)


# ----------------------------------------------------------------------------
# Halaman: Korelasi Spearman
# ----------------------------------------------------------------------------
def page_spearman(R, df_raw):
    page_header("Korelasi Spearman",
                "Hubungan 12 indikator dengan frekuensi memasak sarapan sendiri (Y), "
                "dengan koreksi pengujian berganda Benjamini-Hochberg.")
    t = R["tabel_spearman"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Indikator diuji", len(t))
    c2.metric("Signifikan (p < 0,05)", int((t["p-value (2-tailed)"] < 0.05).sum()))
    c3.metric("Signifikan setelah BH", int(t["Signifikan setelah BH (5%)"].sum()))

    tab1, tab2, tab3 = st.tabs(["Tabel lengkap", "Heatmap", "Indikator signifikan"])
    with tab1:
        tampil = t.drop(columns=["Variabel Y"])
        show_df(tampil, {"Koefisien Spearman (rho)": "{:.4f}", "p-value (2-tailed)": "{:.6g}",
                         "p-value BH": "{:.6g}"}, index=False)
    with tab2:
        plot_sp = t.set_index("Variabel")[["Koefisien Spearman (rho)"]].copy()
        fig, ax = plt.subplots(figsize=(5, 6.5))
        sns.heatmap(plot_sp, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, center=0,
                    linewidths=0.5, cbar_kws={"label": "Koefisien Spearman (rho)"}, ax=ax)
        ax.set_title("Korelasi Spearman 12 Indikator dengan Y")
        ax.set_xlabel("Koefisien korelasi")
        ax.set_ylabel("Variabel X")
        fig.tight_layout()
        kiri, _ = st.columns([1, 1])
        with kiri:
            show_fig(fig)
    with tab3:
        st.write("Indikator yang memiliki korelasi Spearman signifikan dengan Y (alpha = 0,05):")
        hs = R["hasil_signifikan"]
        if hs.empty:
            st.warning("Tidak ada variabel yang signifikan pada taraf 5%.")
        else:
            show_df(hs[["Variabel", "Indikator X", "N valid", "Koefisien Spearman (rho)",
                        "p-value (2-tailed)", "Arah hubungan", "Kekuatan hubungan"]],
                    {"Koefisien Spearman (rho)": "{:.4f}", "p-value (2-tailed)": "{:.6g}"}, index=False)


# ----------------------------------------------------------------------------
# Halaman: EDA
# ----------------------------------------------------------------------------
def page_eda(R, df_raw):
    page_header("Eksplorasi Data", "Sebaran, hubungan, dan korelasi antara X1 sampai X4 dengan Y.")
    df = R["df"]
    tab1, tab2, tab3, tab4 = st.tabs(["Statistik deskriptif", "Box plot", "Scatter plot", "Korelasi Pearson"])
    with tab1:
        show_df(R["desc"])
    with tab2:
        fig, axes = plt.subplots(1, 5, figsize=(17, 4))
        for ax, col in zip(axes, XN + ["Y"]):
            sns.boxplot(y=df[col], ax=ax, color="#8ecae6")
            ax.set_title(col)
            ax.set_xlabel("")
            ax.set_ylabel("Nilai")
        fig.suptitle("Box plot X1-X4 dan Y", y=1.04)
        fig.tight_layout()
        show_fig(fig)
    with tab3:
        rng = np.random.default_rng(42)
        fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=True)
        for ax, col in zip(axes, XN):
            x_plot = df[col].to_numpy() + rng.uniform(-0.08, 0.08, len(df))
            y_plot = df["Y"].to_numpy() + rng.uniform(-0.08, 0.08, len(df))
            ax.scatter(x_plot, y_plot, alpha=0.55, color="#219ebc", edgecolors="white", linewidths=0.4)
            slope, intercept = np.polyfit(df[col].to_numpy(), df["Y"].to_numpy(), 1)
            xs = np.linspace(df[col].min(), df[col].max(), 50)
            ax.plot(xs, slope * xs + intercept, color="crimson")
            ax.set_title(f"{col} terhadap Y")
            ax.set_xlabel(col)
            ax.set_ylabel("Y")
        fig.suptitle("Scatter plot X terhadap Y", y=1.04)
        fig.tight_layout()
        show_fig(fig)
    with tab4:
        a, b = st.columns([1, 1.2])
        with a:
            show_df(R["corr"], "{:.3f}")
        with b:
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            sns.heatmap(R["corr"], annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
            ax.set_title("Matriks Korelasi Pearson")
            fig.tight_layout()
            show_fig(fig)


# ----------------------------------------------------------------------------
# Halaman: PCA
# ----------------------------------------------------------------------------
def page_pca(R, df_raw):
    page_header("Principal Component Analysis", "Standardisasi prediktor, variansi tiap komponen, dan loading.")
    ev, loadings = R["ev"], R["loadings"]
    tab1, tab2, tab3 = st.tabs(["Standardisasi", "Eigenvalue dan variansi", "Loading"])
    with tab1:
        a, b = st.columns(2)
        with a:
            st.markdown("**Rata-rata X setelah standardisasi** (mendekati 0)")
            show_df(R["std_mean"], "{:.6f}")
        with b:
            st.markdown("**Standar deviasi populasi** (mendekati 1)")
            show_df(R["std_sd"], "{:.6f}")
    with tab2:
        show_df(ev, {"Eigenvalue": "{:.4f}", "Explained Variance (%)": "{:.2f}", "Kumulatif (%)": "{:.2f}"})
        n_pc = len(XN)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        axes[0].plot(range(1, n_pc + 1), ev["Eigenvalue"], marker="o", color="#470202")
        axes[0].axhline(1, color="crimson", linestyle="--", label="Eigenvalue = 1")
        axes[0].set_xticks(range(1, n_pc + 1))
        axes[0].set_xlabel("Komponen utama")
        axes[0].set_ylabel("Eigenvalue")
        axes[0].set_title("Scree plot")
        axes[0].legend()
        axes[1].bar(R["pc_names"], ev["Explained Variance (%)"], color="#8ecae6", label="Per komponen")
        axes[1].plot(R["pc_names"], ev["Kumulatif (%)"], marker="o", color="#023047", label="Kumulatif")
        axes[1].axhline(80, color="crimson", linestyle="--", label="Acuan 80%")
        axes[1].set_ylabel("Explained variance (%)")
        axes[1].set_title("Variansi yang dijelaskan PCA")
        axes[1].legend()
        fig.tight_layout()
        show_fig(fig)
    with tab3:
        a, b = st.columns([1, 1.3])
        with a:
            show_df(loadings, "{:.3f}")
        with b:
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.heatmap(loadings, annot=True, fmt=".3f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
            ax.set_title("Loading PCA")
            fig.tight_layout()
            show_fig(fig)


# ----------------------------------------------------------------------------
# Halaman: Pemilihan jumlah PC
# ----------------------------------------------------------------------------
def page_pilih_pc(R, df_raw):
    page_header("Pemilihan Jumlah Komponen Utama",
                "Jumlah PC dipilih dari RMSE terkecil pada 5-fold cross-validation, lalu diperiksa dengan Nilai R² Validasi.")
    cv_table, K = R["cv_table"], R["K"]

    tab1, tab2 = st.tabs(["Cross-validation", "Nested cross-validation"])
    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("PC dengan eigenvalue > 1", R["k_kaiser"])
        c2.metric("PC untuk variansi ≥ 80%", R["k_80"] if R["k_80"] is not None else "Tidak tercapai")
        c3.metric("PC dengan CV RMSE minimum (dipakai)", K)

        a, b = st.columns([1.1, 1])
        with a:
            show_df(cv_table, {"CV RMSE": "{:.4f}", "CV MAE": "{:.4f}", "CV R²": "{:.4f}",
                               "Kumulatif Variansi (%)": "{:.2f}"})
        with b:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(cv_table.index, cv_table["CV RMSE"], marker="o", color="#023047")
            ax.scatter([K], [cv_table.loc[K, "CV RMSE"]], s=130, color="crimson",
                       label=f"RMSE minimum: {K} PC", zorder=3)
            ax.set_xticks(cv_table.index)
            ax.set_xlabel("Jumlah PC")
            ax.set_ylabel("RMSE (5-fold CV)")
            ax.set_title("Pemilihan Jumlah PC berdasarkan RMSE")
            ax.legend()
            fig.tight_layout()
            show_fig(fig)
    with tab2:
        st.caption("Pemilihan jumlah PC diulang di dalam tiap fold latih, sehingga estimasi performa tidak "
                   "memakai informasi dari data uji.")
        a, b = st.columns([1, 1.1])
        with a:
            show_df(R["nested_summary"], {"Nilai": "{:.4f}"}, index=False)
            st.markdown(f"**Jumlah PC terpilih pada tiap outer fold:** {R['selected_k_outer']}")
            st.caption("PC dapat berbeda antar-fold karena dipilih ulang hanya dari data training fold.")
        with b:
            y_n, oof = R["y_nested"], R["oof_pred"]
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(y_n, oof, alpha=0.7)
            lo, hi = min(float(y_n.min()), float(oof.min())), max(float(y_n.max()), float(oof.max()))
            ax.plot([lo, hi], [lo, hi], "r--", label="Prediksi = aktual")
            ax.set_xlabel("Y aktual")
            ax.set_ylabel("Prediksi out-of-fold")
            ax.set_title("Nested CV: Aktual vs Prediksi")
            ax.legend()
            fig.tight_layout()
            show_fig(fig)


# ----------------------------------------------------------------------------
# Halaman: Model PCR
# ----------------------------------------------------------------------------
def page_model(R, df_raw):
    page_header("Hasil Regresi PCR", f"Regresi OLS pada {R['K']} komponen utama, lalu dikembalikan ke skala variabel asli.")
    model, K, y, y_hat = R["model"], R["K"], R["y"], R["y_hat"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nilai R²", f"{model.rsquared:.4f}")
    c2.metric("Adjusted R²", f"{model.rsquared_adj:.4f}")
    c3.metric("p-value uji F", f"{model.f_pvalue:.4g}")
    c4.metric("Jumlah Komponen Digunakan", K)

    tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan OLS", "Evaluasi", "Koefisien", "Persamaan"])
    with tab1:
        st.code(R["model_summary"], language="text")
    with tab2:
        a, b = st.columns(2)
        with a:
            st.markdown("**Metrik in-sample**")
            show_df(R["metrics_insample"], "{:,.6f}")
        with b:
            st.markdown(f"**Metrik 5-fold CV untuk {K} PC**")
            show_df(R["metrics_cv"], "{:.4f}", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].scatter(y, y_hat, alpha=0.65, color="#219ebc", edgecolors="white")
        lim_min = min(float(np.min(y)), float(np.min(y_hat)))
        lim_max = max(float(np.max(y)), float(np.max(y_hat)))
        padding = 0.05 * (lim_max - lim_min if lim_max > lim_min else 1)
        lim = [lim_min - padding, lim_max + padding]
        axes[0].plot(lim, lim, "r--", label="Prediksi = aktual")
        axes[0].set_xlim(lim)
        axes[0].set_ylim(lim)
        axes[0].set_xlabel("Y aktual")
        axes[0].set_ylabel("Y prediksi")
        axes[0].set_title("Aktual vs prediksi (in-sample)")
        axes[0].legend()
        axes[1].scatter(y_hat, R["residuals"], alpha=0.65, color="#219ebc", edgecolors="white")
        axes[1].axhline(0, color="crimson", linestyle="--")
        axes[1].set_xlabel("Y prediksi")
        axes[1].set_ylabel("Residual")
        axes[1].set_title("Residual vs prediksi")
        fig.tight_layout()
        show_fig(fig)
    with tab3:
        st.markdown("**Koefisien pada komponen utama**")
        show_df(R["coef_pc"], "{:.4f}")
        st.markdown("**Koefisien pada variabel asli**")
        a, b = st.columns([1, 1.2])
        with a:
            show_df(R["coef_x"], "{:.4f}")
        with b:
            beta_std = R["beta_std"]
            fig, ax = plt.subplots(figsize=(7, 3.6))
            warna = ["#219ebc" if v >= 0 else "#e76f51" for v in beta_std]
            ax.barh(XN, beta_std, color=warna)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Koefisien terstandardisasi")
            ax.set_title("Representasi Koefisien PCR pada Variabel Asli")
            fig.tight_layout()
            show_fig(fig)
    with tab4:
        st.markdown("**Persamaan PCR pada skala variabel asli**")
        st.code(R["persamaan"], language="text")
        st.markdown("**Interpretasi (ceteris paribus)**")
        for baris in R["interpretasi"]:
            st.markdown(f"- {baris}")
        status = "signifikan" if model.f_pvalue < .05 else "TIDAK signifikan"
        st.info(f"Model menjelaskan {model.rsquared * 100:.2f}% variasi Y (Adj R² = {model.rsquared_adj:.3f}); "
                f"model {status} secara simultan (uji F, p = {model.f_pvalue:.4f}).")


# ----------------------------------------------------------------------------
# Halaman: Uji asumsi dan diagnostik
# ----------------------------------------------------------------------------
def page_asumsi(R, df_raw):
    page_header("Uji Asumsi dan Diagnostik", "Pemeriksaan asumsi model regresi pada komponen utama, termasuk inferensi robust HC3.")
    residual, y_pred, n = R["residual"], R["y_pred"], R["n"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah observasi", n)
    c2.metric("Komponen utama", ", ".join(R["Z"].columns))
    c3.metric("Alpha pengujian", ALPHA)

    tabs = st.tabs(["Normalitas", "Multikolinearitas", "Heteroskedastisitas", "Autokorelasi",
                    "Spesifikasi", "Cook's Distance", "Robust HC3", "Sensitivitas", "Ringkasan uji"])

    with tabs[0]:
        a, b, c = st.columns(3)
        a.metric("Statistik Shapiro-Wilk", f"{R['shapiro_stat']:.6f}")
        b.metric("P-value", fmt_p(R["shapiro_p"]))
        with c:
            if R["shapiro_p"] > ALPHA:
                st.success("Tidak ada bukti kuat residual menyimpang dari normalitas")
            else:
                st.warning("Terdapat bukti residual menyimpang dari normalitas")
        g1, g2 = st.columns(2)
        with g1:
            fig, ax = plt.subplots(figsize=(6, 4.2))
            sm.qqplot(residual, line="45", fit=True, ax=ax)
            ax.set_title("Q-Q Plot Residual Model PCR")
            fig.tight_layout()
            show_fig(fig)
        with g2:
            fig, ax = plt.subplots(figsize=(6, 4.2))
            sns.histplot(residual, kde=True, color="#4C78A8", ax=ax)
            ax.set_title("Histogram Residual Model PCR")
            ax.set_xlabel("Residual")
            fig.tight_layout()
            show_fig(fig)

    with tabs[1]:
        show_df(R["vif_table"], {"VIF": "{:.4f}"}, index=False)
        st.caption("Pedoman praktis: VIF < 5 umumnya tidak menunjukkan multikolinearitas serius.")

    with tabs[2]:
        show_df(R["hetero_table"], {"LM Statistic": "{:.4f}", "LM p-value": "{:.6g}",
                                    "F Statistic": "{:.4f}", "F p-value": "{:.6g}"}, index=False)
        for nama_uji, p in [("Breusch-Pagan", R["bp"][1]), ("White", R["white"][1])]:
            if p < ALPHA:
                st.warning(f"{nama_uji}: terdapat bukti heteroskedastisitas (p-value < 0,05).")
            else:
                st.success(f"{nama_uji}: tidak ditemukan bukti kuat heteroskedastisitas (p-value >= 0,05).")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(y_pred, residual, alpha=0.65)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_title("Residual vs Fitted - Pemeriksaan Heteroskedastisitas")
        ax.set_xlabel("Nilai Prediksi")
        ax.set_ylabel("Residual")
        fig.tight_layout()
        kiri, _ = st.columns([1, 1])
        with kiri:
            show_fig(fig)

    with tabs[3]:
        st.metric("Durbin-Watson", f"{R['dw']:.6f}")
        st.caption("Interpretasi awal: nilai yang mendekati 2 tidak menunjukkan indikasi kuat autokorelasi orde pertama. "
                   "Sesuaikan relevansi uji ini dengan struktur/urutan data penelitian.")

    with tabs[4]:
        reset = R["reset"]
        a, b, c = st.columns(3)
        a.metric("F-statistic", f"{float(reset.fvalue):.6f}")
        b.metric("P-value", fmt_p(float(reset.pvalue)))
        with c:
            if reset.pvalue > ALPHA:
                st.success("Tidak ditemukan bukti kuat kesalahan spesifikasi yang diuji")
            else:
                st.warning("Terdapat indikasi kemungkinan kesalahan spesifikasi model")

    with tabs[5]:
        flag = R["cook_flag"]
        a, b = st.columns(2)
        a.metric("Batas penyaringan 4/n", f"{R['cook_cutoff']:.6f}")
        b.metric("Observasi di atas batas", int(flag.sum()))
        st.markdown("Observasi yang perlu diperiksa: " + (str((np.where(flag)[0] + 1).tolist()) if flag.sum() else "tidak ada"))
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.stem(np.arange(1, n + 1), R["cooks_d"])
        ax.axhline(R["cook_cutoff"], color="red", linestyle="--", label=f"4/n = {R['cook_cutoff']:.4f}")
        ax.set_title("Cook's Distance Model PCR")
        ax.set_xlabel("Nomor observasi")
        ax.set_ylabel("Cook's Distance")
        ax.legend()
        fig.tight_layout()
        show_fig(fig)
        st.markdown("**10 observasi dengan Cook's Distance terbesar**")
        show_df(R["cook_table"].head(10), {"Cooks_Distance": "{:.6f}", "Leverage": "{:.6f}",
                                           "Studentized_Residual": "{:.4f}"}, index=False)

    with tabs[6]:
        st.markdown("**Perbandingan OLS dan HC3**")
        show_df(R["hc3_table"], "{:.6f}")
        st.caption("R-squared OLS tetap. HC3 tidak mengubah residual atau hasil p-value Breusch-Pagan/White.")
        st.markdown("**Inferensi robust HC3**")
        show_df(R["hc3_inference"], "{:.6f}")
        mh = R["model_hc3"]
        st.info(f"Uji F robust HC3: F = {float(mh.fvalue):.4f}; p-value = {float(mh.f_pvalue):.6g}")

    with tabs[7]:
        st.caption("Model pembanding, bukan model utama.")
        if R["sensitivity_table"].empty:
            st.info("Analisis sensitivitas tidak dijalankan: tidak ada observasi terindikasi atau jumlah data tersisa tidak memadai.")
        else:
            st.markdown(f"Jumlah observasi pada model pembanding: **{R['n_sens']}**")
            show_df(R["sensitivity_table"], "{:.6f}")

    with tabs[8]:
        tbl = R["ringkasan_uji"].copy()
        tbl["Nilai"] = tbl["Nilai"].apply(lambda v: f"{v:.6g}")
        show_df(tbl, index=False)


# ----------------------------------------------------------------------------
# Halaman: Ringkasan akhir
# ----------------------------------------------------------------------------
def page_ringkasan(R, df_raw):
    page_header("Kesimpulan Analisis", "Hasil utama PCR dalam satu halaman, beserta unduhan tabel hasil.")
    model, K, cv_table = R["model"], R["K"], R["cv_table"]
    y, y_hat = R["y"], R["y_hat"]

    ringkas = pd.DataFrame({
        "Keterangan": [
            "Jumlah observasi setelah cleaning",
            "Jumlah prediktor awal",
            "Jumlah PC terpilih",
            f"Variansi X kumulatif pada {K} PC (%)",
            "R² in-sample",
            "Adjusted R²",
            "RMSE in-sample",
            "MAE in-sample",
            "RMSE 5-fold CV",
            "MAE 5-fold CV",
            "R² 5-fold CV",
            "p-value uji F in-sample",
        ],
        "Nilai": [
            f"{len(R['df'])}",
            f"{len(XN)}",
            f"{K}",
            f"{R['cumulative'][K - 1]:.2f}",
            f"{model.rsquared:.4f}",
            f"{model.rsquared_adj:.4f}",
            f"{np.sqrt(mean_squared_error(y, y_hat)):.4f}",
            f"{mean_absolute_error(y, y_hat):.4f}",
            f"{cv_table.loc[K, 'CV RMSE']:.4f}",
            f"{cv_table.loc[K, 'CV MAE']:.4f}",
            f"{cv_table.loc[K, 'CV R²']:.4f}",
            f"{model.f_pvalue:.6g}",
        ]})

    a, b = st.columns([1, 1])
    with a:
        st.subheader("Kesimpulan PCR")
        show_df(ringkas, index=False)
        if model.f_pvalue < 0.05:
            st.success("Model regresi pada data fitting signifikan secara simultan pada α = 0,05.")
        else:
            st.warning("Model regresi pada data fitting tidak signifikan secara simultan pada α = 0,05.")
    with b:
        st.subheader("Persamaan model")
        st.code(R["persamaan"], language="text")
        st.subheader("Kesimpulan uji asumsi")
        tbl = R["ringkasan_uji"].copy()
        tbl["Nilai"] = tbl["Nilai"].apply(lambda v: f"{v:.4g}")
        show_df(tbl[["Pengujian", "Nilai", "Interpretasi"]], index=False)

    st.divider()
    st.subheader("Unduh hasil")
    st.download_button(
        "Unduh tabel hasil (Excel)",
        data=build_excel(R),
        file_name="hasil_analisis_pcr.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.caption("Berisi tabel Spearman, eigenvalue, loading, CV, koefisien, inferensi HC3, dan ringkasan uji. "
               "Tidak memuat data pribadi responden.")


# ----------------------------------------------------------------------------
# Navigasi utama
# ----------------------------------------------------------------------------
PAGES = {
    "Beranda": page_beranda,
    "Data": page_data,
    "Korelasi Spearman": page_spearman,
    "Eksplorasi Data": page_eda,
    "Analisis PCA": page_pca,
    "Pemilihan Komponenen": page_pilih_pc,
    "Hasil Regresi PCR": page_model,
    "Uji Asumsi": page_asumsi,
    "Kesimuplan Analisis": page_ringkasan,
}


def main():
    with st.sidebar:
        st.markdown("### KELOMPOK LAB")
        st.caption("Frekuensi memasak sarapan sendiri")
        halaman = st.radio("Menu", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()
        st.markdown("**Sumber data**")
        upload = st.file_uploader("Unggah file Excel (.xlsx)", type=["xlsx"],
                                  help="Kosongkan untuk memakai file bawaan di folder aplikasi.")

    if upload is not None:
        df_raw = read_excel_bytes(upload.getvalue())
        sumber = f"File unggahan: {upload.name}"
    else:
        path = find_default_file()
        if path is None:
            st.title("KELOMPOK LAB")
            st.stop()
        df_raw = read_excel_path(path)
        sumber = f"File bawaan: {os.path.basename(path)}"

    R = run_analysis(df_raw)
    if "error" in R:
        st.title("Data belum dapat dianalisis")
        st.error(R["error"])
        st.stop()

    with st.sidebar:
        st.caption(f"{sumber}  \n{df_raw.shape[0]} baris, {df_raw.shape[1]} kolom")

    PAGES[halaman](R, df_raw)


main()
