import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="AgriShield - Government Portal", layout="wide")

# ----------------------------
# GOVERNMENT THEME CSS
# ----------------------------

st.markdown("""
<style>

body {
    background-color: #0A1F44;
}

.main {
    background-color: #0A1F44;
    color: white;
}

h1, h2, h3 {
    color: #FF9933;
}

.stMetric {
    background-color: #138808 !important;
    padding: 15px;
    border-radius: 10px;
}

footer {
    visibility: hidden;
}

.gov-banner {
    background: linear-gradient(to right, #FF9933, white, #138808);
    padding: 15px;
    text-align: center;
    font-weight: bold;
    font-size: 20px;
    color: black;
}

.portal-title {
    text-align: center;
    font-size: 24px;
    color: #FF9933;
    margin-top: 10px;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------
# GOVERNMENT HEADER
# ----------------------------

st.markdown("""
<div class="gov-banner">
🇮🇳 Government of India <br>
Ministry of Agriculture & Farmers Welfare
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="portal-title">🌾 AgriShield – Agriculture Subsidy Fraud Monitoring System</div>', unsafe_allow_html=True)

st.markdown("---")

# ----------------------------
# FILE UPLOAD
# ----------------------------

uploaded_file = st.file_uploader("Upload Agriculture Subsidy Excel File", type=["xlsx"])

if uploaded_file is not None:

    df = pd.read_excel(uploaded_file)

    # ----------------------------
    # SIDEBAR FILTER
    # ----------------------------

    st.sidebar.title("📋 Monitoring Controls")

    district_filter = st.sidebar.selectbox(
        "Select District",
        ["All"] + list(df["District"].unique())
    )

    if district_filter != "All":
        df = df[df["District"] == district_filter]

    # ----------------------------
    # FRAUD DETECTION LOGIC
    # ----------------------------

    df["Duplicate_Aadhaar"] = df.duplicated("Aadhaar_Number", keep=False)
    df["Duplicate_Bank"] = df.duplicated("Bank_Account", keep=False)
    df["High_Subsidy"] = df["Subsidy_Amount"] > 40000

    # ----------------------------
    # FRAUD RISK SCORE
    # ----------------------------

    df["Fraud_Score"] = 0
    df.loc[df["Duplicate_Aadhaar"], "Fraud_Score"] += 40
    df.loc[df["Duplicate_Bank"], "Fraud_Score"] += 30
    df.loc[df["High_Subsidy"], "Fraud_Score"] += 30

    df["Fraud_Category"] = df["Fraud_Score"].apply(
        lambda x: "High Risk" if x >= 60 else
                  "Medium Risk" if x >= 30 else
                  "Low Risk"
    )

    # ----------------------------
    # MACHINE LEARNING MODEL
    # ----------------------------

    features = df[["Land_Area", "Subsidy_Amount"]]

    model = IsolationForest(contamination=0.05, random_state=42)
    df["ML_Anomaly"] = model.fit_predict(features)
    df["ML_Anomaly"] = df["ML_Anomaly"].apply(lambda x: 1 if x == -1 else 0)

    # ----------------------------
    # METRICS
    # ----------------------------

    total_claims = len(df)
    high_risk = df[df["Fraud_Category"] == "High Risk"].shape[0]
    valid_claims = total_claims - high_risk
    trust_score = (valid_claims / total_claims) * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Claims", total_claims)
    col2.metric("High Risk Cases", high_risk)
    col3.metric("Trust Score (%)", round(trust_score, 2))

    # ----------------------------
    # FRAUD DISTRIBUTION CHART
    # ----------------------------

    st.subheader("📊 Fraud Risk Distribution")

    fig1, ax1 = plt.subplots()
    df["Fraud_Category"].value_counts().plot(kind="bar", ax=ax1)
    ax1.set_ylabel("Number of Cases")
    st.pyplot(fig1)

    # ----------------------------
    # DISTRICT ANALYSIS
    # ----------------------------

    st.subheader("📍 District-wise High Risk Cases")

    fig2, ax2 = plt.subplots()
    df[df["Fraud_Category"] == "High Risk"].groupby("District").size().plot(kind="bar", ax=ax2)
    ax2.set_ylabel("High Risk Cases")
    st.pyplot(fig2)

    # ----------------------------
    # SHOW HIGH RISK RECORDS
    # ----------------------------

    st.subheader("🚨 High Risk Beneficiaries")
    st.dataframe(df[df["Fraud_Category"] == "High Risk"])

    # ----------------------------
    # DOWNLOAD BUTTON
    # ----------------------------

    st.download_button(
        label="Download Processed Data",
        data=df.to_csv(index=False),
        file_name="AgriShield_Final_Output.csv",
        mime="text/csv"
    )

else:
    st.info("Please upload an Excel file to begin monitoring.")