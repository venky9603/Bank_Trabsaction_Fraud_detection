import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# ---------------- PDF FUNCTION ----------------
def generate_pdf(total_spend, avg_risk, high_risk_count):
    doc = SimpleDocTemplate("report.pdf")
    styles = getSampleStyleSheet()

    content = []
    content.append(Paragraph("Transaction Risk Report", styles['Title']))
    content.append(Spacer(1, 12))

    content.append(Paragraph(f"Total Spend: ₹{total_spend:.2f}", styles['Normal']))
    content.append(Paragraph(f"Average Risk Score: {avg_risk:.2f}", styles['Normal']))
    content.append(Paragraph(f"High Risk Transactions: {high_risk_count}", styles['Normal']))

    doc.build(content)

# ---------------- LOAD MODEL ----------------
model = joblib.load("anomaly_model.pkl")

# ---------------- UI ----------------
st.title("💳 Transaction Risk & Insight System")

uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # ---------- PREPROCESS ----------
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by=['user_id', 'timestamp'])

    latest_date = df['timestamp'].max()
    three_months_ago = latest_date - pd.DateOffset(months=3)
    df_recent = df[df['timestamp'] >= three_months_ago].copy()

    # ---------- FEATURES ----------
    df_recent['hour'] = df_recent['timestamp'].dt.hour

    df_recent['avg_spend'] = df_recent.groupby('user_id')['amount'].transform('mean')
    df_recent['amount_deviation'] = df_recent['amount'] / df_recent['avg_spend']

    df_recent['tx_per_day'] = df_recent.groupby(
        ['user_id', df_recent['timestamp'].dt.date]
    )['transaction_id'].transform('count')

    df_recent['is_new_merchant'] = ~df_recent.duplicated(subset=['user_id', 'merchant'])
    df_recent['is_new_merchant'] = df_recent['is_new_merchant'].astype(int)

    df_recent['is_night'] = df_recent['hour'].apply(lambda x: 1 if x < 6 or x > 22 else 0)

    # ---------- MODEL ----------
    features = df_recent[['amount', 'amount_deviation', 'tx_per_day',
                          'is_new_merchant', 'is_night']].fillna(0)

    df_recent['anomaly_score'] = model.decision_function(features)

    df_recent['anomaly_score_norm'] = (
        (df_recent['anomaly_score'] - df_recent['anomaly_score'].min()) /
        (df_recent['anomaly_score'].max() - df_recent['anomaly_score'].min())
    )

    df_recent['risk_score'] = (
        0.4 * (1 - df_recent['anomaly_score_norm']) +
        0.3 * df_recent['amount_deviation'] +
        0.2 * df_recent['tx_per_day'] +
        0.1 * df_recent['is_new_merchant']
    )

    df_recent['risk_score'] = df_recent['risk_score'] / df_recent['risk_score'].max()

    # ---------- CATEGORY ----------
    def categorize(merchant):
        merchant = str(merchant).lower()
        if 'swiggy' in merchant or 'zomato' in merchant:
            return 'Food'
        elif 'uber' in merchant or 'ola' in merchant:
            return 'Transport'
        elif 'amazon' in merchant or 'flipkart' in merchant:
            return 'Shopping'
        else:
            return 'Other'

    df_recent['category'] = df_recent['merchant'].apply(categorize)

    # ---------- METRICS ----------
    total_spend = df_recent['amount'].sum()
    avg_risk = df_recent['risk_score'].mean()
    high_risk = df_recent[df_recent['risk_score'] > 0.7]

    st.subheader("📊 Final Report")
    st.write(f"**Total Spend:** ₹{total_spend:.2f}")
    st.write(f"**Average Risk Score:** {avg_risk:.2f}")
    st.write(f"**High Risk Transactions:** {len(high_risk)}")

    # ---------- VISUAL ----------
    st.subheader("📈 Dashboard")

    category_spend = df_recent.groupby('category')['amount'].sum()
    daily_spend = df_recent.groupby(df_recent['timestamp'].dt.date)['amount'].sum()

    fig = plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    category_spend.plot(kind='bar')
    plt.title("Spending by Category")

    plt.subplot(2, 2, 2)
    plt.hist(df_recent['risk_score'], bins=20)
    plt.title("Risk Score Distribution")

    plt.subplot(2, 2, 3)
    daily_spend.plot()
    plt.title("Daily Spending")

    plt.subplot(2, 2, 4)
    plt.scatter(df_recent['amount'], df_recent['risk_score'])
    plt.title("Amount vs Risk")

    plt.tight_layout()
    st.pyplot(fig)

    # ---------- TABLE ----------
    st.subheader("⚠️ High Risk Transactions")
    st.dataframe(high_risk[['transaction_id', 'amount', 'risk_score']])

    # ---------- PDF ----------
    if st.button("📄 Generate PDF Report"):
        generate_pdf(total_spend, avg_risk, len(high_risk))

        with open("report.pdf", "rb") as f:
            st.download_button(
                label="⬇️ Download Report",
                data=f,
                file_name="transaction_report.pdf",
                mime="application/pdf"
            )