# =============================================================================
#  Support Ticket Classification & Prioritization
#  Machine Learning Task 2 (2026) — Future Interns
#  
#  HOW TO RUN:
#    pip install scikit-learn nltk pandas numpy matplotlib seaborn joblib
#    python ticket_classifier_complete.py
#
#  No external dataset needed — generates everything automatically.
# =============================================================================

import os
import re
import json
import random
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ── Auto-install missing packages ─────────────────────────────────────────────
def install_if_missing(packages):
    import importlib, subprocess, sys
    for pkg, import_name in packages.items():
        try:
            importlib.import_module(import_name)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

install_if_missing({
    "scikit-learn": "sklearn",
    "nltk":         "nltk",
    "pandas":       "pandas",
    "numpy":        "numpy",
    "matplotlib":   "matplotlib",
    "seaborn":      "seaborn",
    "joblib":       "joblib",
})

import nltk
nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)
from nltk.corpus import stopwords

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, accuracy_score,
    confusion_matrix, precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

print("=" * 65)
print("  SUPPORT TICKET CLASSIFIER — ML Task 2 (2026)")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — GENERATE DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/6] Generating dataset...")

TEMPLATES = {
    "Billing": {
        "High": [
            "I was charged twice for my subscription this month and need an immediate refund.",
            "Unauthorized charge of $199 appeared on my account. Please reverse this immediately.",
            "My payment failed but money was deducted from my bank. This is urgent!",
            "Double billing issue — charged $49.99 twice on April 10. Escalate now.",
            "I cancelled my subscription but still got charged. I need this resolved today.",
            "My credit card was billed three times for the same order. Fix this now!",
            "Wrong amount charged — invoice says $19 but you charged $190. Emergency refund needed.",
            "Fraudulent charge on my account. I did not authorise this transaction. Help immediately.",
        ],
        "Medium": [
            "Can you explain the extra $9.99 charge on my last invoice?",
            "I upgraded my plan but the invoice still shows old pricing.",
            "My discount code was not applied to the recent bill.",
            "Request to update billing address on my account.",
            "Need a copy of invoice #4872 for tax purposes.",
            "The invoice PDF is blank when I try to download it.",
            "I was charged for annual plan but I selected monthly. Please correct.",
            "How do I request a pro-rated refund after downgrading my plan?",
        ],
        "Low": [
            "When is my next billing date?",
            "How do I change my payment method to a new card?",
            "Can I get a receipt for my last payment?",
            "What does the platform fee line item mean?",
            "Can I switch from monthly to annual billing?",
            "Is there a way to download all past invoices at once?",
            "Does the Pro plan include VAT in the price shown?",
        ],
    },
    "Technical Issue": {
        "High": [
            "The platform is completely down for our entire team — production is blocked!",
            "Critical bug: all data from the last 48 hours appears to be lost.",
            "Login is broken for all users in our organisation. Total outage.",
            "API returning 500 errors on every single request. Our service is down.",
            "Database sync failed and we are seeing corrupted records. Emergency!",
            "Our integration stopped sending data two hours ago. Revenue pipeline is broken.",
            "All webhooks are failing with timeout errors. This is a production emergency.",
            "The mobile app crashes immediately on launch after the latest update.",
        ],
        "Medium": [
            "The export to CSV feature is not working since yesterday's update.",
            "Dashboard graphs are not loading on Firefox, works fine on Chrome.",
            "Intermittent 404 errors when accessing certain report pages.",
            "Push notifications stopped working on iOS after the app update.",
            "Search results are showing irrelevant items — seems like a bug.",
            "File upload fails for files larger than 10 MB with no error message.",
            "The date filter on the reports page is ignoring the end date.",
            "Two-factor authentication codes are not being accepted even though they are correct.",
        ],
        "Low": [
            "The dark mode toggle does not save my preference between sessions.",
            "Minor typo in the settings page under Notifications.",
            "Tooltip text overlaps the button in the mobile view.",
            "Can you add keyboard shortcut support to the editor?",
            "The loading spinner animation looks choppy on older Android devices.",
            "The sidebar collapses on its own sometimes while I am working.",
            "Copy to clipboard button does not work in Safari.",
        ],
    },
    "Account": {
        "High": [
            "I believe my account has been hacked — seeing unknown logins from foreign IPs.",
            "Someone changed my password and email without my consent. Account compromised!",
            "My account was locked out and I cannot reset the password. Need urgent help.",
            "All my team members lost admin access suddenly. Business is impacted.",
            "Two-factor authentication is not sending OTPs. Completely locked out.",
            "I received a security alert about a login from a country I have never visited.",
            "My entire workspace was deleted. I never requested this. Restore immediately.",
            "Cannot log in after enabling SSO. All users blocked. Critical impact.",
        ],
        "Medium": [
            "Need to transfer my account ownership to another email address.",
            "How do I add a new team member to our workspace?",
            "I accidentally deleted a project. Can it be recovered?",
            "Want to merge two accounts — personal and company — into one.",
            "My profile picture is not updating after uploading a new one.",
            "How do I change the primary email address on my account?",
            "I need to remove a former employee from our workspace.",
            "How do I set custom roles and permissions for different team members?",
        ],
        "Low": [
            "How do I update my display name on the platform?",
            "I want to change the notification preferences for my account.",
            "How do I enable or disable two-factor authentication?",
            "Is there a way to download all my account data?",
            "How do I set a custom timezone for my dashboard?",
            "Can I change the language of the platform interface?",
            "How do I link my Google account for single sign-on?",
        ],
    },
    "General Query": {
        "High": [
            "We need SLA documentation immediately for a compliance audit due tomorrow.",
            "Client requires our data processing agreement signed urgently — where do I get it?",
            "Regulator is asking about our data storage location. Need official response now.",
            "Legal team needs your ISO 27001 certificate before end of business today.",
        ],
        "Medium": [
            "What integrations are supported with Slack and Microsoft Teams?",
            "Does the platform comply with GDPR and HIPAA regulations?",
            "Can you provide documentation on your API rate limits?",
            "What is your uptime SLA and how do you handle incidents?",
            "Is there a sandbox or test environment available for developers?",
            "How does your data backup and disaster recovery process work?",
            "Does your platform support single sign-on with Okta or Azure AD?",
            "What programming languages does your SDK officially support?",
        ],
        "Low": [
            "Do you offer a free trial for the enterprise plan?",
            "What are the differences between the Pro and Business plans?",
            "Is there a mobile app available for Android?",
            "How long is data retained after account deletion?",
            "Do you have a public API documentation page?",
            "Where can I find video tutorials for new users?",
            "Is there a community forum or Slack group for users?",
            "Do you offer student or non-profit discounts?",
            "What payment methods do you accept?",
            "Is your platform available in languages other than English?",
        ],
    },
}

PRIORITY_WEIGHTS = {"High": 0.25, "Medium": 0.45, "Low": 0.30}

def make_ticket():
    category = random.choice(list(TEMPLATES.keys()))
    priority = random.choices(
        list(PRIORITY_WEIGHTS.keys()),
        weights=list(PRIORITY_WEIGHTS.values())
    )[0]
    text = random.choice(TEMPLATES[category][priority])
    return {"text": text, "category": category, "priority": priority}

records = [make_ticket() for _ in range(2000)]
df = pd.DataFrame(records)
df.to_csv("tickets.csv", index=False)

print(f"   Dataset: {len(df)} tickets saved to tickets.csv")
print(f"   Categories: {dict(df['category'].value_counts())}")
print(f"   Priorities: {dict(df['priority'].value_counts())}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/6] Preprocessing text...")

STOP_WORDS = set(stopwords.words("english"))

def clean_text(text):
    """
    Cleans a support ticket string:
      1. Lowercase everything
      2. Remove punctuation and digits
      3. Tokenise by whitespace
      4. Remove stopwords and very short tokens
    Returns a single cleaned string.
    """
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(clean_text)

print("   Sample before: ", df["text"].iloc[0])
print("   Sample after : ", df["clean_text"].iloc[0])

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — FEATURE EXTRACTION (TF-IDF)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/6] Extracting TF-IDF features...")

tfidf_demo = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
demo_matrix = tfidf_demo.fit_transform(df["clean_text"])
print(f"   TF-IDF matrix shape: {demo_matrix.shape}")
print(f"   Each ticket → {demo_matrix.shape[1]} numerical features")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/6] Splitting data (80% train / 20% test)...")

X      = df["clean_text"]
y_cat  = df["category"]
y_pri  = df["priority"]

X_train, X_test, yc_train, yc_test, yp_train, yp_test = train_test_split(
    X, y_cat, y_pri,
    test_size=0.2,
    random_state=42,
    stratify=y_cat,
)
print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — TRAIN & EVALUATE MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/6] Training and evaluating models...")

def build_pipeline(clf):
    """TF-IDF vectoriser + classifier bundled as a single sklearn Pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True,
        )),
        ("clf", clf),
    ])

MODEL_CONFIGS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Naive Bayes":         MultinomialNB(alpha=0.3),
}

def train_and_evaluate(X_tr, y_tr, X_te, y_te, X_full, y_full, task_name):
    """Train all three models, print comparison table, return best pipeline."""
    print(f"\n  ── {task_name} ──")
    header = f"  {'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'CV-Acc':>8}"
    print(header)
    print("  " + "-" * 60)

    results = {}
    for name, clf in MODEL_CONFIGS.items():
        pipe = build_pipeline(clf)
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)

        acc             = accuracy_score(y_te, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(y_te, preds, average="weighted")
        cv_acc          = cross_val_score(pipe, X_full, y_full, cv=5, scoring="accuracy").mean()

        results[name] = {
            "acc": acc, "prec": prec, "rec": rec, "f1": f1,
            "cv": cv_acc, "pipe": pipe,
        }
        marker = " ★" if name == "Logistic Regression" else "  "
        print(f"  {name:<22}{marker} {acc:>6.4f} {prec:>7.4f} {rec:>7.4f} {f1:>7.4f} {cv_acc:>8.4f}")

    best_name = max(results, key=lambda k: results[k]["f1"])
    best_pipe = results[best_name]["pipe"]
    print(f"\n  Best model: {best_name}")
    print("\n  Classification Report:")
    report = classification_report(y_te, best_pipe.predict(X_te))
    for line in report.splitlines():
        print("  " + line)

    return best_name, best_pipe, results

best_cat_name, best_cat_pipe, cat_results = train_and_evaluate(
    X_train, yc_train, X_test, yc_test, X, y_cat, "CATEGORY CLASSIFICATION"
)
best_pri_name, best_pri_pipe, pri_results = train_and_evaluate(
    X_train, yp_train, X_test, yp_test, X, y_pri, "PRIORITY PREDICTION"
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — VISUALISATIONS & SAVE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/6] Generating visualisations and saving artefacts...")

# ── Confusion matrices ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0f1117")

PLOT_PAIRS = [
    (best_cat_pipe, yc_test, "Category Classification"),
    (best_pri_pipe, yp_test, "Priority Prediction"),
]
for ax, (pipe, y_true, title) in zip(axes, PLOT_PAIRS):
    preds  = pipe.predict(X_test)
    labels = sorted(y_true.unique())
    cm     = confusion_matrix(y_true, preds, labels=labels)
    sns.heatmap(
        cm, annot=True, fmt="d", ax=ax,
        xticklabels=labels, yticklabels=labels,
        cmap="YlOrRd", linewidths=0.5, linecolor="#1a1d2e",
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_title(title, color="white", fontsize=13, pad=10)
    ax.set_xlabel("Predicted", color="#aaa")
    ax.set_ylabel("Actual",    color="#aaa")
    ax.tick_params(colors="white")

plt.suptitle("Confusion Matrices", color="white", fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close()
print("   Saved: confusion_matrices.png")

# ── Category distribution bar chart ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.patch.set_facecolor("#0f1117")

cat_counts = df["category"].value_counts()
pri_counts = df["priority"].value_counts().reindex(["High", "Medium", "Low"])

CAT_COLORS = ["#7c6af7", "#4fc3a1", "#f5a623", "#f06060"]
PRI_COLORS = {"High": "#f06060", "Medium": "#f5a623", "Low": "#4fc3a1"}

axes[0].bar(cat_counts.index, cat_counts.values, color=CAT_COLORS, edgecolor="none")
axes[0].set_title("Tickets by Category", color="white", fontsize=12)
axes[0].set_facecolor("#13162a")
axes[0].tick_params(colors="white")
axes[0].spines[:].set_visible(False)
axes[0].yaxis.label.set_color("white")
for spine in axes[0].spines.values():
    spine.set_edgecolor("#333")

axes[1].bar(
    pri_counts.index, pri_counts.values,
    color=[PRI_COLORS[p] for p in pri_counts.index],
    edgecolor="none",
)
axes[1].set_title("Tickets by Priority", color="white", fontsize=12)
axes[1].set_facecolor("#13162a")
axes[1].tick_params(colors="white")
axes[1].spines[:].set_visible(False)

fig.patch.set_facecolor("#0f1117")
plt.tight_layout()
plt.savefig("distribution_charts.png", dpi=150, bbox_inches="tight", facecolor="#0f1117")
plt.close()
print("   Saved: distribution_charts.png")

# ── Save trained models ──────────────────────────────────────────────────────
joblib.dump(best_cat_pipe, "category_model.pkl")
joblib.dump(best_pri_pipe, "priority_model.pkl")
print("   Saved: category_model.pkl")
print("   Saved: priority_model.pkl")

# ── Save metrics JSON ────────────────────────────────────────────────────────
metrics = {
    "category_model": best_cat_name,
    "priority_model":  best_pri_name,
    "category_results": {
        name: {k: round(v, 4) for k, v in vals.items() if k != "pipe"}
        for name, vals in cat_results.items()
    },
    "priority_results": {
        name: {k: round(v, 4) for k, v in vals.items() if k != "pipe"}
        for name, vals in pri_results.items()
    },
}
with open("metrics.json", "w") as fp:
    json.dump(metrics, fp, indent=2)
print("   Saved: metrics.json")

# ─────────────────────────────────────────────────────────────────────────────
# LIVE PREDICTION DEMO
# ─────────────────────────────────────────────────────────────────────────────
def classify_ticket(text: str) -> dict:
    """
    Classify a single support ticket.

    Parameters
    ----------
    text : str  — raw ticket text

    Returns
    -------
    dict with keys: category, priority, category_confidence, priority_confidence
    """
    cleaned   = clean_text(text)
    category  = best_cat_pipe.predict([cleaned])[0]
    priority  = best_pri_pipe.predict([cleaned])[0]
    cat_conf  = round(max(best_cat_pipe.predict_proba([cleaned])[0]) * 100, 1)
    pri_conf  = round(max(best_pri_pipe.predict_proba([cleaned])[0]) * 100, 1)
    return {
        "category":             category,
        "priority":             priority,
        "category_confidence":  cat_conf,
        "priority_confidence":  pri_conf,
    }

DEMO_TICKETS = [
    "My account was hacked and someone changed all my settings. Please help urgently!",
    "Can you explain what the platform fee on my invoice means?",
    "The CSV export button is not working since the last update.",
    "Do you offer a free trial for the enterprise plan?",
    "Entire production system is down — our pipeline is completely blocked!",
    "I want to update my notification email address.",
    "We need your ISO 27001 certificate for an audit due today.",
    "The dashboard graph loads on Chrome but not on Firefox.",
]

print("\n" + "=" * 65)
print("  LIVE PREDICTION DEMO")
print("=" * 65)
for ticket in DEMO_TICKETS:
    result = classify_ticket(ticket)
    print(f"\n  Ticket  : {ticket[:72]}")
    print(f"  Category: {result['category']} ({result['category_confidence']}% confidence)")
    print(f"  Priority: {result['priority']} ({result['priority_confidence']}% confidence)")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  SUMMARY")
print("=" * 65)
cat_acc = round(cat_results[best_cat_name]["acc"] * 100, 2)
pri_acc = round(pri_results[best_pri_name]["acc"] * 100, 2)
cat_f1  = round(cat_results[best_cat_name]["f1"]  * 100, 2)
pri_f1  = round(pri_results[best_pri_name]["f1"]  * 100, 2)

print(f"  Category model  : {best_cat_name}")
print(f"    Accuracy = {cat_acc}%  |  F1 = {cat_f1}%")
print(f"  Priority model  : {best_pri_name}")
print(f"    Accuracy = {pri_acc}%  |  F1 = {pri_f1}%")
print(f"\n  Output files:")
for fname in ["tickets.csv", "category_model.pkl", "priority_model.pkl",
              "confusion_matrices.png", "distribution_charts.png", "metrics.json"]:
    exists = "✓" if os.path.exists(fname) else "✗"
    print(f"    {exists} {fname}")
print()
print("  To use the saved model in your own code:")
print("    import joblib")
print("    cat_model = joblib.load('category_model.pkl')")
print("    pri_model = joblib.load('priority_model.pkl')")
print("    category  = cat_model.predict(['my billing issue text'])[0]")
print("    priority  = pri_model.predict(['my billing issue text'])[0]")
print("\n" + "=" * 65)
print("  Done! All files saved in the current directory.")
print("=" * 65)
