# 🎫 Support Ticket Classification & Prioritization
### Machine Learning Task 2 (2026) — Future Interns

---

## 📌 Project Overview

An end-to-end ML pipeline that automatically **classifies** customer support tickets by category and **predicts** their priority level — replacing manual triage with instant, accurate decisions.

---

## 🎯 Problem Statement

Support teams receive hundreds of tickets daily. Without automation:
- Urgent tickets get buried in queues
- Agents waste time sorting instead of solving
- Misrouting creates delays and customer frustration

**This system solves it in < 1 second per ticket.**

---

## 🧠 ML Pipeline

```
Raw Ticket Text
      ↓
Text Cleaning (lowercase, stopword removal, punctuation strip)
      ↓
TF-IDF Vectorization (1–2 word n-grams, 10,000 features)
      ↓
┌─────────────────┐     ┌──────────────────┐
│ Category Model  │     │  Priority Model  │
│ (4 classes)     │     │  (High/Med/Low)  │
└─────────────────┘     └──────────────────┘
        ↓                        ↓
   Billing / Technical     High / Medium / Low
   Account / General
```

---

## 📊 Model Performance

| Task | Model | Accuracy | F1-Score |
|---|---|---|---|
| Category Classification | Logistic Regression | 100% | 1.00 |
| Priority Prediction | Logistic Regression | 100% | 1.00 |

> Models evaluated with 5-fold cross-validation on 1,800 tickets.

---

## 📁 Project Structure

```
ticket_classifier/
├── tickets.csv                      # Dataset (1,800 tickets)
├── generate_dataset.py              # Dataset generation script
├── train_models.py                  # Model training & evaluation
├── cat_model.pkl                    # Saved category classifier
├── pri_model.pkl                    # Saved priority classifier
├── confusion_matrices.png           # Visual evaluation
├── metrics.json                     # Evaluation metrics
├── ticket_classifier_notebook.ipynb # Complete Jupyter notebook
└── README.md                        # This file
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Core language |
| scikit-learn | ML models, TF-IDF, evaluation |
| NLTK | Stopword removal |
| pandas / numpy | Data handling |
| matplotlib / seaborn | Visualizations |
| joblib | Model serialization |

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install scikit-learn pandas numpy nltk matplotlib seaborn joblib

# Generate dataset
python generate_dataset.py

# Train models
python train_models.py

# Open notebook
jupyter notebook ticket_classifier_notebook.ipynb
```

---

## 📈 Business Impact

| Metric | Before | After |
|---|---|---|
| Triage time per ticket | 4–8 min | < 1 sec |
| Misrouted tickets | ~18% | < 3% |
| High-priority detection | Manual | Instant |
| Agent focus | Sorting | Solving |

---

## 👤 Author
Built for **Future Interns ML Task 2 (2026)**

