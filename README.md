Transaction Risk and Insight System
Overview

Analyzes transaction data to detect unusual spending patterns and generate financial insights based on user behavior.

Features
Risk score for each transaction
Unusual activity detection
Spending categorization
Visual dashboard
PDF report
Workflow
Input CSV → Processing → Risk Scoring → Insights → Visualization
Input

CSV with:

user_id, transaction_id, amount, timestamp, merchant
Output
Total spend and average risk
High-risk transactions
Spending insights
Tech Stack

Python, Pandas, Matplotlib, Scikit-learn, Streamlit

Run
pip install -r requirements.txt
python save.py
streamlit run app.py
