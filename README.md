# 🛡️ FraudGuard AI — Insurance Fraud Detection Web App
## NTCC Project: Early Detection of Fraudulent Characteristics for the Insurance Sector

---

## 📁 Folder Structure
```
fraud_app/
├── app.py              ← Flask backend + ML model
├── templates/
│   └── index.html      ← Web UI
└── README.md
```

---

## 🚀 How to Run

### Step 1 — Install dependencies (only once)
```bash
pip3 install flask scikit-learn pandas numpy
```

### Step 2 — Run the app
```bash
cd fraud_app
python3 app.py
```

### Step 3 — Open in browser
```
http://127.0.0.1:5000
```

---

## ✨ Features
- 🤖 Random Forest ML model trained on 5,000 synthetic insurance claims
- 📊 Live fraud probability gauge (0–100%)
- 🚨 Automatic red flag detection
- 📈 Feature importance visualization
- ⚡ Instant predictions via REST API

## 🔴 Risk Levels
| Score | Level | Meaning |
|-------|-------|---------|
| 0–35% | ✅ Low | Likely legitimate |
| 35–65% | ⚠️ Medium | Investigate further |
| 65–100% | 🚨 High | Likely fraudulent |
