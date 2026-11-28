# Run this quick fix script
import joblib
from sklearn.ensemble import RandomForestClassifier
import shap, os

scaler = joblib.load("ml_models/scaler.pkl")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv("diabetes_binary_5050split_health_indicators_BRFSS2015.csv")
X = df.drop("Diabetes_binary", axis=1)
y = df["Diabetes_binary"]
X_scaled = scaler.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Retrain with 20 trees instead of 100
rf = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
joblib.dump(rf, "ml_models/random_forest.pkl", compress=3)

# Retrain SHAP explainer
explainer = shap.TreeExplainer(rf)
joblib.dump(explainer, "ml_models/shap_random_forest.pkl", compress=3)

print("Done! New sizes:")
for f in ["random_forest.pkl", "shap_random_forest.pkl"]:
    size = os.path.getsize(f"ml_models/{f}") / (1024*1024)
    print(f"  {f}: {size:.1f} MB")