import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import shap
import joblib
import os

# ── 1. Load dataset ──────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv("diabetes_binary_5050split_health_indicators_BRFSS2015.csv")

X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]

feature_names = X.columns.tolist()
print(f"Dataset loaded: {df.shape[0]} rows, {len(feature_names)} features")

# ── 2. Scale to [-1, 1] as in paper ──────────────────────────
scaler = MinMaxScaler(feature_range=(-1, 1))
X_scaled = scaler.fit_transform(X)

# ── 3. Train/test split 80/20 ─────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}\n")

# ── 4. Define models ──────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "SVM":                 SVC(probability=True, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

# ── 5. Train, evaluate, save ──────────────────────────────────
os.makedirs("ml_models", exist_ok=True)

print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}")
print("-" * 75)

trained_models = {}

for name, model in models.items():
    print(f"Training {name}...", end=" ", flush=True)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)

    print(f"\r{name:<25} {acc:>10.3f} {prec:>10.3f} {rec:>10.3f} {f1:>10.3f} {auc:>10.3f}")

    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"ml_models/{safe_name}.pkl")
    trained_models[safe_name] = model

# ── 6. Save scaler + feature names ───────────────────────────
joblib.dump(scaler, "ml_models/scaler.pkl")
joblib.dump(feature_names, "ml_models/feature_names.pkl")
print("\n✅ All models and scaler saved!")

# ── 7. SHAP Explainers ────────────────────────────────────────
print("\nGenerating SHAP explainers...")
print("(SVM and KNN will take 5-10 mins, please wait)\n")

# Background sample for KernelExplainer
background = shap.sample(X_train, 200)

# Tree-based — fast
for name in ["random_forest", "gradient_boosting", "decision_tree"]:
    model = trained_models[name]
    explainer = shap.TreeExplainer(model)
    joblib.dump(explainer, f"ml_models/shap_{name}.pkl")
    print(f"  ✓ SHAP saved: {name}")

# Linear — fast
explainer = shap.LinearExplainer(
    trained_models["logistic_regression"], background
)
joblib.dump(explainer, f"ml_models/shap_logistic_regression.pkl")
print(f"  ✓ SHAP saved: logistic_regression")

# Kernel — slow (SVM, KNN)
for name in ["svm", "knn"]:
    model = trained_models[name]
    explainer = shap.KernelExplainer(model.predict_proba, background)
    joblib.dump(explainer, f"ml_models/shap_{name}.pkl")
    print(f"  ✓ SHAP saved: {name}")

print("\n✅ All SHAP explainers saved!")
print("\n📁 Files in ml_models/:")
for f in sorted(os.listdir("ml_models")):
    size = os.path.getsize(f"ml_models/{f}") / (1024*1024)
    print(f"   {f:<45} {size:.1f} MB")


