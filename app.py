import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

st.set_page_config(
    page_title="Model Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Evaluation Dashboard")
st.write("Comparing machine learning models using real-world breast cancer data.")

# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = (data.target == 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Load trained models
logistic_model = joblib.load("logistic_model.pkl")
random_forest = joblib.load("random_forest.pkl")

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": random_forest
}

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Total Samples", len(X))
col2.metric("Features", X.shape[1])
col3.metric("Malignant Cases", int(y.sum()))

st.write("Class Distribution")
st.write(pd.Series(y).value_counts().rename({
    0: "Benign",
    1: "Malignant"
}))

# Evaluate models
results = []
predictions = {}
probabilities = {}

for name, model in models.items():
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    predictions[name] = pred
    probabilities[name] = prob

    results.append({
        "Model": name,
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1 Score": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob)
    })

results_df = pd.DataFrame(results)

st.subheader("Model Performance Comparison")
st.dataframe(results_df.round(3), use_container_width=True)

# Metric chart
st.subheader("Metrics Comparison")
st.bar_chart(results_df.set_index("Model"))

# Confusion matrices
st.subheader("Confusion Matrix Heatmaps")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, name in zip(axes, models.keys()):
    cm = confusion_matrix(y_test, predictions[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

st.pyplot(fig)
plt.close(fig)

# ROC curves
st.subheader("ROC Curve Comparison")

fig, ax = plt.subplots(figsize=(8, 5))

for name in models:
    fpr, tpr, _ = roc_curve(y_test, probabilities[name])
    auc_score = roc_auc_score(y_test, probabilities[name])
    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})")

ax.plot([0, 1], [0, 1], "--", label="Random Guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves")
ax.legend()
ax.grid()

st.pyplot(fig)
plt.close(fig)

# Model selection
best_model = results_df.loc[
    results_df["F1 Score"].idxmax(), "Model"
]

st.subheader("Model Analysis")
st.write(f"**Preferred model based on F1 Score:** {best_model}")

st.write("""
- Precision measures the correctness of positive predictions.
- Recall measures how many actual malignant cases are detected.
- F1 Score balances precision and recall.
- ROC-AUC measures the model's ability to distinguish between classes.

For cancer detection, recall is particularly important because
missing a malignant case can have serious consequences.

This dashboard is an educational demonstration, not a clinical diagnostic tool.
""")
