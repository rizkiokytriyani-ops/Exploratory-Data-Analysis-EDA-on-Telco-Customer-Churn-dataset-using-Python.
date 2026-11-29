import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Telco Customer Churn EDA — DMV",
    page_icon="📞",
    layout="wide"
)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

st.markdown("""
<style>
    .note-box {
        background-color: rgba(16, 185, 129, 0.08);
        border-left: 4px solid #10b981;
        padding: 12px 16px;
        border-radius: 6px;
        margin-top: 8px;
        margin-bottom: 16px;
        font-size: 0.95rem;
    }
    .warn-box {
        background-color: rgba(245, 158, 11, 0.10);
        border-left: 4px solid #f59e0b;
        padding: 12px 16px;
        border-radius: 6px;
        margin-top: 8px;
        margin-bottom: 16px;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    raw_rows = len(df)
    df["TotalCharges_num"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_tc = int(df["TotalCharges_num"].isna().sum())
    df_clean = df.dropna(subset=["TotalCharges_num"]).copy()
    df_clean["TotalCharges"] = df_clean["TotalCharges_num"]
    df_clean["Churn_flag"] = (df_clean["Churn"] == "Yes").astype(int)
    df_clean["Tenure_Phase"] = pd.cut(
        df_clean["tenure"],
        bins=[0, 6, 12, 24, 48, 100],
        labels=["0–6 Bln (Awal)", "7–12 Bln", "13–24 Bln", "25–48 Bln", "49+ Bln"],
        include_lowest=True
    )
    return df_clean, raw_rows, missing_tc


df, raw_rows, missing_tc = load_and_clean_data()

st.title("📞 Telco Customer Churn — Exploratory Data Analysis")
st.caption("Ringkasan visualisasi dan interpretasi berdasarkan eksplorasi data pelanggan telco.")

# Sidebar filter
st.sidebar.header("🎛️ Filter Eksplorasi")
selected_contracts = st.sidebar.multiselect(
    "Jenis Kontrak (Contract)",
    options=df["Contract"].unique(),
    default=df["Contract"].unique()
)
selected_churn = st.sidebar.multiselect(
    "Status Churn",
    options=["Yes", "No"],
    default=["Yes", "No"]
)

view_df = df[
    df["Contract"].isin(selected_contracts) & df["Churn"].isin(selected_churn)
].copy()

if view_df.empty:
    st.warning("Data kosong untuk kombinasi filter ini. Aktifkan kembali pilihan filter di sidebar.")
    st.stop()

# KPI utama
overall_churn_pct = df["Churn_flag"].mean() * 100
filtered_churn_pct = view_df["Churn_flag"].mean() * 100
early_tenure_churn = df[df["tenure"] <= 6]["Churn_flag"].mean() * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Churn Rate Keseluruhan", f"{overall_churn_pct:.2f}%")
c2.metric("Churn Rate (Filter Aktif)", f"{filtered_churn_pct:.2f}%")
c3.metric("Churn 0–6 Bulan Pertama", f"{early_tenure_churn:.2f}%")
c4.metric("Odds Ratio Month-to-Month", "~10.29x")

st.markdown(
    """<div class="note-box">
    <b>📌 Temuan Utama:</b> Sekitar <b>26,54%</b> pelanggan mengalami churn. Risiko melonjak tajam pada kontrak <i>Month-to-month</i> (<i>odds ratio</i> sekitar <b>10,29</b>), pada <b>6 bulan pertama</b> masa berlangganan, serta pada pelanggan tanpa layanan <b>OnlineSecurity</b> dan <b>TechSupport</b>.
    </div>""",
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs([
    "⏳ Kontrak & Fase Tenure",
    "🛡️ Security, Support, Add-ons & Biaya",
    "🧹 Data Cleaning & Catatan"
])

with tab1:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Churn Rate per Jenis Kontrak")
        contract_summary = (
            view_df.groupby("Contract", observed=False)["Churn_flag"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index(name="Churn (%)")
        )
        fig1, ax1 = plt.subplots(figsize=(6.2, 4))
        b1 = sns.barplot(data=contract_summary, x="Contract", y="Churn (%)", ax=ax1)
        for cont in b1.containers:
            b1.bar_label(cont, fmt="%.1f%%", padding=3, fontsize=9)
        ax1.set_ylim(0, max(contract_summary["Churn (%)"].max() * 1.18, 10))
        ax1.set_xlabel("Contract")
        ax1.set_ylabel("Churn Rate (%)")
        plt.tight_layout()
        st.pyplot(fig1)
        st.markdown(
            """<div class="note-box">
            <b>Interpretasi:</b> Kontrak <i>Month-to-month</i> mencatat proporsi churn tertinggi (<i>odds ratio</i> ~10,29), sedangkan kontrak 1 dan 2 tahun jauh lebih stabil.
            </div>""",
            unsafe_allow_html=True
        )

    with col_b:
        st.subheader("Churn Rate per Fase Tenure (Sorotan 0–6 Bulan)")
        tenure_summary = (
            view_df.groupby("Tenure_Phase", observed=False)["Churn_flag"]
            .mean()
            .mul(100)
            .reset_index(name="Churn (%)")
        )
        fig2, ax2 = plt.subplots(figsize=(6.2, 4))
        b2 = sns.barplot(data=tenure_summary, x="Tenure_Phase", y="Churn (%)", ax=ax2)
        for cont in b2.containers:
            b2.bar_label(cont, fmt="%.1f%%", padding=3, fontsize=9)
        ax2.set_ylim(0, max(tenure_summary["Churn (%)"].max() * 1.18, 10))
        ax2.set_xlabel("Kelompok Tenure")
        ax2.set_ylabel("Churn Rate (%)")
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig2)
        st.markdown(
            """<div class="note-box">
            <b>Interpretasi:</b> Pelanggan pada <b>0–6 bulan pertama</b> paling rentan churn; setelah melewati fase awal dan bertahan lebih lama, tingkat churn cenderung turun.
            </div>""",
            unsafe_allow_html=True
        )

with tab2:
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("Churn Rate Berdasarkan OnlineSecurity")
        sec_df = (
            view_df.groupby("OnlineSecurity", observed=False)["Churn_flag"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index(name="Churn (%)")
        )
        fig3, ax3 = plt.subplots(figsize=(6.2, 4))
        b3 = sns.barplot(data=sec_df, x="OnlineSecurity", y="Churn (%)", ax=ax3)
        for cont in b3.containers:
            b3.bar_label(cont, fmt="%.1f%%", padding=3, fontsize=9)
        ax3.set_ylim(0, max(sec_df["Churn (%)"].max() * 1.18, 10))
        ax3.set_xlabel("OnlineSecurity")
        ax3.set_ylabel("Churn Rate (%)")
        plt.tight_layout()
        st.pyplot(fig3)
        st.markdown(
            """<div class="note-box">
            <b>Interpretasi:</b> Pelanggan tanpa proteksi <i>OnlineSecurity</i> cenderung memiliki churn rate lebih tinggi dibanding pelanggan yang mengaktifkannya.
            </div>""",
            unsafe_allow_html=True
        )

    with col_d:
        st.subheader("Churn Rate Berdasarkan TechSupport")
        sup_df = (
            view_df.groupby("TechSupport", observed=False)["Churn_flag"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
            .reset_index(name="Churn (%)")
        )
        fig4, ax4 = plt.subplots(figsize=(6.2, 4))
        b4 = sns.barplot(data=sup_df, x="TechSupport", y="Churn (%)", ax=ax4)
        for cont in b4.containers:
            b4.bar_label(cont, fmt="%.1f%%", padding=3, fontsize=9)
        ax4.set_ylim(0, max(sup_df["Churn (%)"].max() * 1.18, 10))
        ax4.set_xlabel("TechSupport")
        ax4.set_ylabel("Churn Rate (%)")
        plt.tight_layout()
        st.pyplot(fig4)
        st.markdown(
            """<div class="note-box">
            <b>Interpretasi:</b> Ketiadaan dukungan teknis (<i>TechSupport</i>) berkaitan dengan tingkat churn yang lebih tinggi, sehingga akses bantuan teknis penting untuk retensi.
            </div>""",
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("Churn Rate Berdasarkan Add-ons Layanan")
    addon_records = []
    for col in ADDON_COLS:
        if col in view_df.columns:
            grp = (
                view_df.groupby(col, observed=False)["Churn_flag"]
                .agg(total="count", churn_rate=lambda s: s.mean() * 100)
                .reset_index()
            )
            for _, row in grp.iterrows():
                addon_records.append({
                    "Add-on": col,
                    "Status": str(row[col]),
                    "Jumlah": int(row["total"]),
                    "Churn Rate (%)": round(float(row["churn_rate"]), 2),
                })

    addon_df = pd.DataFrame(addon_records)
    if not addon_df.empty:
        fig_addon, ax_addon = plt.subplots(figsize=(10, 4.4))
        sns.barplot(
            data=addon_df,
            x="Add-on",
            y="Churn Rate (%)",
            hue="Status",
            ax=ax_addon
        )
        for cont in ax_addon.containers:
            ax_addon.bar_label(cont, fmt="%.1f%%", padding=2, fontsize=8)
        ax_addon.set_ylim(0, max(addon_df["Churn Rate (%)"].max() * 1.18, 10))
        ax_addon.set_xlabel("Jenis Add-on")
        ax_addon.set_ylabel("Churn Rate (%)")
        ax_addon.legend(title="Status Add-on", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig_addon)

        st.markdown(
            """<div class="note-box">
            <b>Interpretasi Add-ons:</b> Pelanggan yang memilih <b>No</b> (tidak mengaktifkan add-on proteksi/dukungan seperti <i>OnlineSecurity</i> dan <i>TechSupport</i>) cenderung memiliki tingkat churn lebih tinggi dibanding yang mengaktifkannya, sedangkan kategori <i>No internet service</i> umumnya mencatat churn paling rendah.
            </div>""",
            unsafe_allow_html=True
        )

        with st.expander("Lihat Tabel Angka Churn Rate per Add-on"):
            st.dataframe(addon_df, use_container_width=True)

    st.divider()

    col_e, col_f = st.columns([1.15, 1])

    with col_e:
        st.subheader("Churn Rate vs Jumlah Add-ons Aktif")
        available_addons = [c for c in ADDON_COLS if c in view_df.columns]
        if available_addons:
            addon_calc_df = view_df.copy()
            addon_calc_df["Jumlah_Addons_Aktif"] = (
                addon_calc_df[available_addons]
                .apply(lambda s: (s == "Yes").astype(int))
                .sum(axis=1)
            )

            trend_df = (
                addon_calc_df.groupby("Jumlah_Addons_Aktif", observed=False)["Churn_flag"]
                .agg(jumlah_pelanggan="count", churn_rate=lambda s: s.mean() * 100)
                .reindex(range(0, len(available_addons) + 1))
                .reset_index()
            )
            trend_df["churn_rate"] = trend_df["churn_rate"].fillna(0)

            fig_trend, ax_trend = plt.subplots(figsize=(7.2, 4.5))
            line_color = "#d95f02"
            fill_color = "#f5d7be"

            ax_trend.plot(
                trend_df["Jumlah_Addons_Aktif"],
                trend_df["churn_rate"],
                marker="o",
                markersize=7,
                linewidth=2.5,
                color=line_color
            )
            ax_trend.fill_between(
                trend_df["Jumlah_Addons_Aktif"],
                trend_df["churn_rate"],
                color=fill_color,
                alpha=0.55
            )

            for _, row in trend_df.iterrows():
                x_val = row["Jumlah_Addons_Aktif"]
                y_val = row["churn_rate"]
                ax_trend.text(
                    x_val,
                    y_val + 1.8,
                    f"{y_val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#222222"
                )

            max_y = max(trend_df["churn_rate"].max() * 1.18, 15)
            ax_trend.set_ylim(0, max_y)
            ax_trend.set_xticks(range(0, len(available_addons) + 1))
            ax_trend.set_xlabel("Jumlah Add-ons (0–6)")
            ax_trend.set_ylabel("Churn Rate (%)")
            ax_trend.set_title("Churn Rate vs Jumlah Add-ons Aktif", fontweight="bold", pad=10)
            plt.tight_layout()
            st.pyplot(fig_trend)

            st.markdown(
                """<div class="note-box">
                <b>Interpretasi Jumlah Add-ons Aktif:</b> Churn rate memuncak di <b>45,8%</b> pada pelanggan dengan <b>1 add-on aktif</b>, lalu menurun konsisten hingga <b>5,3%</b> saat jumlah add-on aktif mencapai <b>6</b>. Semakin banyak add-on aktif, semakin kuat keterikatan pelanggan sehingga risiko churn makin kecil (level <b>0</b> berada di <b>21,4%</b>).
                </div>""",
                unsafe_allow_html=True
            )

    with col_f:
        st.subheader("Distribusi MonthlyCharges vs Churn")
        fig5, ax5 = plt.subplots(figsize=(6.2, 4.5))
        sns.boxplot(data=view_df, x="Churn", y="MonthlyCharges", ax=ax5)
        ax5.set_xlabel("Churn")
        ax5.set_ylabel("MonthlyCharges ($)")
        plt.tight_layout()
        st.pyplot(fig5)
        st.markdown(
            """<div class="note-box">
            <b>Interpretasi Biaya Bulanan:</b> Pelanggan yang churn umumnya berada pada rentang tagihan bulanan yang lebih tinggi, terutama bila dipadukan dengan kontrak jangka pendek.
            </div>""",
            unsafe_allow_html=True
        )

with tab3:
    st.subheader("Ringkasan Pembersihan Data & Catatan Teknis")
    st.write(f"- Jumlah baris awal dataset: **{raw_rows:,}**")
    st.write(f"- Nilai kosong / tidak valid pada `TotalCharges` yang dibersihkan: **{missing_tc}** baris")
    st.write(f"- Jumlah baris bersih yang dianalisis: **{len(df):,}**")

    st.markdown(
        """<div class="warn-box">
        <b>Catatan Variabel Kategorik & Numerik:</b> Saat melakukan eksplorasi variabel kategorik secara iteratif, kolom numerik/kontinu seperti <i>tenure</i> dan <i>MonthlyCharges</i> perlu dipisahkan dari daftar variabel kategorik agar visualisasi dan ringkasan frekuensinya tetap tepat.
        </div>""",
        unsafe_allow_html=True
    )

    st.dataframe(view_df.head(20), use_container_width=True)
