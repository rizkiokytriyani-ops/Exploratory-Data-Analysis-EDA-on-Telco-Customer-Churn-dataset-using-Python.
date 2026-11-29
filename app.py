import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Telco Customer Churn - EDA Dashboard",
    page_icon="📞",
    layout="wide"
)

st.title("📞 Telco Customer Churn — Exploratory Data Analysis")
st.write("Dashboard visualisasi hasil eksplorasi data pelanggan telco (DMV).")

@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    return df

df = load_data()

# Ringkasan metrik utama
churn_rate = (df["Churn"] == "Yes").mean() * 100
col1, col2, col3 = st.columns(3)
col1.metric("Total Pelanggan", f"{len(df):,}")
col2.metric("Tingkat Churn", f"{churn_rate:.2f}%")
col3.metric("Rata-rata Tenure", f"{df['tenure'].mean():.1f} bulan")

st.divider()

# Filter interaktif
kontrak_pilihan = st.multiselect(
    "Filter Jenis Kontrak:",
    options=df["Contract"].unique(),
    default=df["Contract"].unique()
)
filtered_df = df[df["Contract"].isin(kontrak_pilihan)]

c1, c2 = st.columns(2)

with c1:
    st.subheader("Tingkat Churn Berdasarkan Jenis Kontrak")
    contract_churn = (
        filtered_df.groupby("Contract")["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="Churn Rate (%)")
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=contract_churn, x="Contract", y="Churn Rate (%)", ax=ax)
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xlabel("Jenis Kontrak")
    plt.xticks(rotation=15)
    st.pyplot(fig)

with c2:
    st.subheader("Distribusi Tenure Berdasarkan Status Churn")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=filtered_df, x="Churn", y="tenure", ax=ax2)
    ax2.set_xlabel("Churn")
    ax2.set_ylabel("Tenure (Bulan)")
    st.pyplot(fig2)

st.subheader("Distribusi Monthly Charges vs Churn")
fig3, ax3 = plt.subplots(figsize=(8, 4))
sns.kdeplot(data=filtered_df, x="MonthlyCharges", hue="Churn", fill=True, ax=ax3)
ax3.set_xlabel("Monthly Charges ($)")
st.pyplot(fig3)
