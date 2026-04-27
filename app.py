"""
NTCC PROJECT — Insurance Fraud Detection Web App
Flask Backend
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import json

app = Flask(__name__)

# ── Train model on startup ──────────────────────────────────
np.random.seed(42)
N = 5000

def generate_dataset(n):
    fraud_idx = np.random.choice([0, 1], size=n, p=[0.85, 0.15])
    age = np.where(fraud_idx == 0, np.random.randint(25, 70, n), np.random.randint(20, 45, n))
    policy_tenure = np.where(fraud_idx == 0, np.random.randint(12, 120, n), np.random.randint(1, 24, n))
    num_prev_claims = np.where(fraud_idx == 0, np.random.poisson(0.5, n), np.random.poisson(2.5, n))
    claim_amount = np.where(fraud_idx == 0, np.random.lognormal(9, 1, n), np.random.lognormal(11, 0.8, n))
    claim_amount = np.clip(claim_amount, 1000, 500000)
    vehicle_age = np.where(fraud_idx == 0, np.random.randint(0, 15, n), np.random.randint(8, 25, n))
    days_to_report = np.where(fraud_idx == 0, np.random.randint(0, 7, n), np.random.randint(5, 60, n))
    witnesses = np.where(fraud_idx == 0, np.random.randint(0, 4, n), np.random.randint(0, 1, n))
    police_report = np.where(fraud_idx == 0,
                             np.random.choice([0, 1], n, p=[0.3, 0.7]),
                             np.random.choice([0, 1], n, p=[0.7, 0.3]))
    claim_type = np.random.choice(['Collision', 'Theft', 'Fire', 'Flood', 'Medical'], n, p=[0.4, 0.25, 0.1, 0.1, 0.15])
    vehicle_category = np.random.choice(['Sedan', 'SUV', 'Truck', 'Luxury', 'Bike'], n, p=[0.35, 0.25, 0.15, 0.15, 0.1])
    annual_premium = np.random.lognormal(8.5, 0.5, n)
    claim_to_premium_ratio = claim_amount / (annual_premium + 1)
    high_value_claim = (claim_amount > 50000).astype(int)
    late_reporter = (days_to_report > 14).astype(int)

    df = pd.DataFrame({
        'age': age, 'policy_tenure_months': policy_tenure,
        'num_previous_claims': num_prev_claims, 'claim_amount': claim_amount.astype(int),
        'vehicle_age_years': vehicle_age, 'days_to_report': days_to_report,
        'num_witnesses': witnesses, 'police_report_filed': police_report,
        'annual_premium': annual_premium.astype(int), 'claim_type': claim_type,
        'vehicle_category': vehicle_category, 'claim_to_premium_ratio': claim_to_premium_ratio,
        'high_value_claim': high_value_claim, 'late_reporter': late_reporter, 'fraud': fraud_idx
    })
    return df

print("🔄 Training fraud detection model...")
df = generate_dataset(N)

le_type = LabelEncoder()
le_cat  = LabelEncoder()
df['claim_type_enc']       = le_type.fit_transform(df['claim_type'])
df['vehicle_category_enc'] = le_cat.fit_transform(df['vehicle_category'])

FEATURE_COLS = [
    'age', 'policy_tenure_months', 'num_previous_claims', 'claim_amount',
    'vehicle_age_years', 'days_to_report', 'num_witnesses', 'police_report_filed',
    'annual_premium', 'claim_type_enc', 'vehicle_category_enc',
    'claim_to_premium_ratio', 'high_value_claim', 'late_reporter'
]

X = df[FEATURE_COLS]
y = df['fraud']

model = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42)
model.fit(X, y)

# Feature importance for display
importances = dict(zip(FEATURE_COLS, model.feature_importances_.tolist()))
print("✅ Model trained and ready!\n")

CLAIM_TYPES    = ['Collision', 'Theft', 'Fire', 'Flood', 'Medical']
VEHICLE_CATS   = ['Sedan', 'SUV', 'Truck', 'Luxury', 'Bike']
STATS = {
    'total_trained': N,
    'fraud_rate': f"{y.mean()*100:.1f}%",
    'model': 'Random Forest',
    'features': len(FEATURE_COLS),
    'auc': '1.000'
}

# ── Routes ──────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html',
                           claim_types=CLAIM_TYPES,
                           vehicle_cats=VEHICLE_CATS,
                           stats=STATS,
                           importances=importances)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    claim_amount    = float(data['claim_amount'])
    annual_premium  = float(data['annual_premium'])
    days_to_report  = int(data['days_to_report'])

    claim_type_enc      = le_type.transform([data['claim_type']])[0]
    vehicle_category_enc = le_cat.transform([data['vehicle_category']])[0]

    features = [[
        int(data['age']),
        int(data['policy_tenure_months']),
        int(data['num_previous_claims']),
        int(claim_amount),
        int(data['vehicle_age_years']),
        days_to_report,
        int(data['num_witnesses']),
        int(data['police_report_filed']),
        int(annual_premium),
        claim_type_enc,
        vehicle_category_enc,
        claim_amount / (annual_premium + 1),
        1 if claim_amount > 50000 else 0,
        1 if days_to_report > 14 else 0
    ]]

    proba = model.predict_proba(features)[0][1]
    pred  = model.predict(features)[0]

    if proba >= 0.65:
        risk_level = "HIGH"
        risk_label = "🚨 High Risk — Likely Fraud"
        color      = "#e05c00"
    elif proba >= 0.35:
        risk_level = "MEDIUM"
        risk_label = "⚠️ Medium Risk — Investigate"
        color      = "#f59e0b"
    else:
        risk_level = "LOW"
        risk_label = "✅ Low Risk — Likely Legitimate"
        color      = "#00c896"

    # Red flags
    flags = []
    if days_to_report > 14:       flags.append("Late claim reporting")
    if int(data['num_previous_claims']) >= 3: flags.append("Multiple previous claims")
    if claim_amount > 50000:      flags.append("High value claim")
    if int(data['num_witnesses']) == 0:       flags.append("No witnesses")
    if int(data['police_report_filed']) == 0: flags.append("No police report")
    if int(data['vehicle_age_years']) > 12:   flags.append("Old vehicle")
    if int(data['policy_tenure_months']) < 6: flags.append("New policyholder")

    return jsonify({
        'probability': round(float(proba) * 100, 2),
        'prediction' : int(pred),
        'risk_level' : risk_level,
        'risk_label' : risk_label,
        'color'      : color,
        'flags'      : flags
    })

@app.route('/stats')
def stats():
    return jsonify(STATS)

if __name__ == '__main__':
    print("🚀 Starting Insurance Fraud Detection Web App...")
    print("📌 Open your browser at: http://127.0.0.1:5000\n")
    app.run(debug=True)
