import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

# Load your dataset
df = pd.read_csv("synthetic_bank_transactions.csv")

# Basic preprocessing (minimal for saving model)
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values(by=['user_id', 'timestamp'])

# Simple features (same as app)
df['hour'] = df['timestamp'].dt.hour
df['avg_spend'] = df.groupby('user_id')['amount'].transform('mean')
df['amount_deviation'] = df['amount'] / df['avg_spend']

df['tx_per_day'] = df.groupby(
    ['user_id', df['timestamp'].dt.date]
)['transaction_id'].transform('count')

df['is_new_merchant'] = ~df.duplicated(subset=['user_id', 'merchant'])
df['is_new_merchant'] = df['is_new_merchant'].astype(int)

df['is_night'] = df['hour'].apply(lambda x: 1 if x < 6 or x > 22 else 0)

features = df[['amount', 'amount_deviation', 'tx_per_day',
               'is_new_merchant', 'is_night']].fillna(0)

# Train model
model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
model.fit(features)

# Save model properly
joblib.dump(model, "anomaly_model.pkl")

print("✅ Model saved successfully!")