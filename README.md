# 🛡️ FraudGuard AI — Insurance Fraud Detection Web App
 Early Detection of Fraudulent Characteristics for the Insurance Sector

---

## 📁 Folder Structure
```
fraud_app/
├── app.py              ← Flask backend + ML model
├── templates/
│   └── index.html      ← Web UI
└── README.md

---

## ✨ Features
-  Random Forest ML model trained on 5,000 synthetic insurance claims
-  Live fraud probability gauge (0–100%)
-  Automatic red flag detection
-  Feature importance visualization
-  Instant predictions via REST API

##  Risk Levels
| Score | Level | Meaning |
|-------|-------|---------|
| 0–35% | Low | Likely legitimate |
| 35–65% |  Medium | Investigate further |
| 65–100% | High | Likely fraudulent |
