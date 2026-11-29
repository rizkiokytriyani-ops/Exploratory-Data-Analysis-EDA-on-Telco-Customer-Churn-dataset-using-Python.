import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Konfigurasi halaman
st.set_page_config(
    page_title="Telco Customer Churn — Interactive EDA",
    page_icon="📊",
    layout="wide"
)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")

# CSS ringan agar tampilan card & interpretasi lebih rapi
st.markdown("""
<style>
    .insight-box {
        background-color: rgba(99, 102, 241, 0.08);
        border-left: 4px solid #6366f1;
        padding: 12px 16px;
        border-radius: 6px;
        margin-top: 8px;
        margin-bottom: 16px;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    df["Churn_flag"] = (df["Churn"] == "Yes").astype(int)
    df["Tenure_Group"] = pd.cut(
        df["tenure"],
        bins=[0, 6, 12, 24, 48, 100],
        labels=["0–6 Bln", "7–12 Bln", "13–24 Bln", "25–48 Bln", "49+ Bln"],
        include_lowest=True
    )
    return df

df = load_data()

# Header utama
st.title("📊 Telco Customer Churn — Exploratory Data Analysis")
st.caption("Dashboard eksplorasi data interaktif beserta interpretasi singkat untuk memahami pola churn pelanggan.")

# Sidebar filter
st.sidebar.header("🎛️ Filter Data")
contract_opts = st.sidebar.multiselect(
    "Jenis Kontrak (Contract)",
    options=df["Contract"].unique(),
    default=df["Contract"].unique()
)
internet_opts = st.sidebar.multiselect(
    "Layanan Internet (InternetService)",
    options=df["InternetService"].unique(),
    default=df["InternetService"].unique()
)
churn_opts = st.sidebar.multiselect(
    "Status Churn",
    options=["Yes", "No"],
    default=["Yes", "No"]
)

filtered_df = df[
    df["Contract"].isin(contract_opts)
    & df["InternetService"].isin(internet_opts)
    & df["Churn"].isin(churn_opts)
].copy()

if filtered_df.empty:
    st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Silakan pilih ulang filter di sidebar.")
    st.stop()

# KPI Cards
churn_rate = filtered_df["Churn_flag"].mean() * 100
avg_tenure = filtered_df["tenure"].mean()
avg_monthly = filtered_df["MonthlyCharges"].mean()
avg_total = filtered_df["TotalCharges"].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Pelanggan", f"{len(filtered_df):,}")
k2.metric("Tingkat Churn", f"{churn_rate:.2f}%")
k3.metric("Rata-rata Tenure", f"{avg_tenure:.1f} bln")
k4.metric("Rata-rata Tagihan / Bln", f"${avg_monthly:.2f}")

st.markdown(
    f"""<div class="insight-box">
    <b>💡 Ringkasan Cepat:</b> Dari <b>{len(filtered_df):,}</b> pelanggan pada filter aktif, tingkat churn tercatat <b>{churn_rate:.2f}%</b> dengan rata-rata lama berlangganan <b>{avg_tenure:.1f} bulan</b> dan tagihan bulanan rata-rata <b>${avg_monthly:.2f}</b> (total rata-rata ${avg_total:,.2f}).
    </div>""",
    unsafe_allow_html=True
)

# Tab navigasi agar rapi & tidak menumpuk
tab1, tab2, tab3 = st.tabs([
    "📌 Kontrak & Tenure",
    "💳 Biaya & Layanan",
    "📋 Tabel & Ringkasan Angka"
])

with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Rate Berdasarkan Jenis Kontrak")
        c_df = (
            filtered_df.groupby("Contract", observed=False)["Churn_flag"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index(name="Churn Rate (%)")
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = sns.barplot(data=c_df, x="Contract", y="Churn Rate (%)", ax=ax)
        for container in bars.containers:
            bars.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
        ax.set_ylim(0, max(c_df["Churn Rate (%)"].max() * 1.18, 10))
        ax.set_xlabel("Jenis Kontrak")
        ax.set_ylabel("Churn Rate (%)")
        st.pyplot(fig)
        st.markdown(
            """<div class="insight-box">
            <b>Interpretasi:</b> Pelanggan kontrak <i>Month-to-month</i> memiliki tingkat churn paling tinggi dibanding kontrak 1 atau 2 tahun karena tidak ada ikatan jangka panjang sehingga lebih mudah berpindah layanan.
            </div>""",
            unsafe_allow_html=True
        )

    with col2:
        st.subheader("Churn Rate Berdasarkan Kelompok Tenure")
        t_df = (
            filtered_df.groupby("Tenure_Group", observed=False)["Churn_flag"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate (%)")
        )
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
        bars2 = sns.barplot(data=t_df, x="Tenure_Group", y="Churn Rate (%)", ax=ax2)
        for container in bars2.containers:
            bars2.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
        ax2.set_ylim(0, max(t_df["Churn Rate (%)"].max() * 1.18, 10))
        ax2.set_xlabel("Kelompok Masa Berlangganan (Tenure)")
        ax2.set_ylabel("Churn Rate (%)")
        plt.xticks(rotation=15)
        st.pyplot(fig2)
        st.markdown(
            """<div class="insight-box">
            <b>Interpretasi:</b> Risiko churn tertinggi berada pada bulan-bulan awal berlangganan (khususnya 0–6 bulan) dan menurun drastis seiring bertambahnya tenure (pelanggan lama cenderung lebih loyal).
            </div>""",
            unsafe_allow_html=True
        )

with tab2:
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Distribusi Monthly Charges vs Churn")
        fig3, ax3 = plt.subplots(figsize=(6.5, 4.2))
        sns.boxplot(data=filtered_df, x="Churn", y="MonthlyCharges", ax=ax3)
        ax3.set_xlabel("Status Churn")
        ax3.set_ylabel("Monthly Charges ($)")
        st.pyplot(fig3)
        st.markdown(
            """<div class="insight-box">
            <b>Interpretasi:</b> Pelanggan yang melakukan churn umumnya memiliki median tagihan bulanan lebih tinggi dibanding pelanggan yang bertahan, menandakan sensitivitas terhadap biaya bulanan.
            </div>""",
            unsafe_allow_html=True
        )

    with col4:
        st.subheader("Churn Rate Berdasarkan Internet Service")
        i_df = (
            filtered_df.groupby("InternetService", observed=False)["Churn_flag"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index(name="Churn Rate (%)")
        )
        fig4, ax4 = plt.subplots(figsize=(6.5, 4.2))
        bars4 = sns.barplot(data=i_df, x="InternetService", y="Churn Rate (%)", ax=ax4)
        for container in bars4.containers:
            bars4.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
        ax4.set_ylim(0, max(i_df["Churn Rate (%)"].max() * 1.18, 10))
        ax4.set_xlabel("Jenis Layanan Internet")
        ax4.set_ylabel("Churn Rate (%)")
        st.pyplot(fig4)
        st.markdown(
            """<div class="insight-box">
            <b>Interpretasi:</b> Perbedaan tingkat churn antar jenis layanan internet menunjukkan adanya segmen layanan (seperti Fiber optic) yang perlu dievaluasi dari sisi harga, kualitas jaringan, atau paket bundling.
            </div>""",
            unsafe_allow_html=True
        )

    # Heatmap tambahan: Contract x PaymentMethod
    st.subheader("Heatmap Churn Rate: Jenis Kontrak vs Metode Pembayaran")
    piv = filtered_df.pivot_table(
        index="Contract",
        columns="PaymentMethod",
        values="Churn_flag",
        aggfunc="mean"
    ) * 100
    fig5, ax5 = plt.subplots(figsize=(10, 4.2))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Churn Rate (%)"}, ax=ax5)
    ax5.set_xlabel("Metode Pembayaran")
    ax5.set_ylabel("Jenis Kontrak")
    plt.xticks(rotation=20, ha="right")
    st.pyplot(fig5)
    st.markdown(
        """<div class="insight-box">
        <b>Interpretasi:</b> Kombinasi kontrak jangka pendek dengan metode pembayaran tertentu memperlihatkan kantong churn paling pekat—bagus dijadikan prioritas program retensi atau promo auto-pay/kontrak tahunan.
        </div>""",
        unsafe_allow_html=True
    )

with tab3:
    st.subheader("Ringkasan Statistik per Jenis Kontrak")
    summary_tbl = (
        filtered_df.groupby("Contract", observed=False)
        .agg(
            Jumlah_Pelanggan=("customerID", "count"),
            Churn_Rate_Persen=("Churn_flag", lambda s: round(s.mean() * 100, 2)),
            Rata2_Tenure_Bln=("tenure", lambda s: round(s.mean(), 1)),
            Rata2_Monthly_Charges=("MonthlyCharges", lambda s: round(s.mean(), 2)),
            Median_Total_Charges=("TotalCharges", lambda s: round(s.median(), 2)),
        )
        .reset_index()
    )
    st.dataframe(summary_tbl, use_container_width=True)

    st.subheader("Cuplikan Data Terfilter")
    st.dataframe(filtered_df.head(25), use_container_width=True)
