import joblib
import numpy as np
import json
import shap
import pandas as pd
from pathlib import Path

# ── Load all models once at startup ──────────────────────────
ML_DIR = Path(__file__).resolve().parent.parent / 'ml_models'

MODELS = {
    'logistic_regression': joblib.load(ML_DIR / 'logistic_regression.pkl'),
    'decision_tree':       joblib.load(ML_DIR / 'decision_tree.pkl'),
    'random_forest':       joblib.load(ML_DIR / 'random_forest.pkl'),
    'svm':                 joblib.load(ML_DIR / 'svm.pkl'),
    'knn':                 joblib.load(ML_DIR / 'knn.pkl'),
    'gradient_boosting':   joblib.load(ML_DIR / 'gradient_boosting.pkl'),
}

EXPLAINERS = {
    'logistic_regression': joblib.load(ML_DIR / 'shap_logistic_regression.pkl'),
    'decision_tree':       joblib.load(ML_DIR / 'shap_decision_tree.pkl'),
    'random_forest':       joblib.load(ML_DIR / 'shap_random_forest.pkl'),
    'svm':                 joblib.load(ML_DIR / 'shap_svm.pkl'),
    'knn':                 joblib.load(ML_DIR / 'shap_knn.pkl'),
    'gradient_boosting':   joblib.load(ML_DIR / 'shap_gradient_boosting.pkl'),
}

SCALER        = joblib.load(ML_DIR / 'scaler.pkl')
FEATURE_NAMES = joblib.load(ML_DIR / 'feature_names.pkl')

MODEL_DISPLAY_NAMES = {
    'logistic_regression': 'Logistic Regression',
    'decision_tree':       'Decision Tree',
    'random_forest':       'Random Forest',
    'svm':                 'Support Vector Machine',
    'knn':                 'K-Nearest Neighbors',
    'gradient_boosting':   'Gradient Boosting',
}

MODEL_ACCURACIES = {
    'logistic_regression': 74.8,
    'decision_tree':       64.9,
    'random_forest':       73.6,
    'svm':                 74.6,
    'knn':                 70.3,
    'gradient_boosting':   75.4,
}

# ── Feature metadata for UI ───────────────────────────────────
FEATURE_META = {
    'HighBP':               {'label': 'High Blood Pressure',      'type': 'binary'},
    'HighChol':             {'label': 'High Cholesterol',          'type': 'binary'},
    'CholCheck':            {'label': 'Cholesterol Check (5yr)',   'type': 'binary'},
    'BMI':                  {'label': 'Body Mass Index',           'type': 'continuous', 'min': 12,  'max': 98},
    'Smoker':               {'label': 'Smoker',                    'type': 'binary'},
    'Stroke':               {'label': 'History of Stroke',         'type': 'binary'},
    'HeartDiseaseorAttack': {'label': 'Heart Disease / Attack',    'type': 'binary'},
    'PhysActivity':         {'label': 'Physical Activity',         'type': 'binary'},
    'Fruits':               {'label': 'Fruits Daily',              'type': 'binary'},
    'Veggies':              {'label': 'Vegetables Daily',          'type': 'binary'},
    'HvyAlcoholConsump':    {'label': 'Heavy Alcohol Consumption', 'type': 'binary'},
    'AnyHealthcare':        {'label': 'Has Healthcare Coverage',   'type': 'binary'},
    'NoDocbcCost':          {'label': 'Avoided Doctor (Cost)',     'type': 'binary'},
    'GenHlth':              {'label': 'General Health (1-5)',      'type': 'continuous', 'min': 1,   'max': 5},
    'MentHlth':             {'label': 'Poor Mental Health Days',   'type': 'continuous', 'min': 0,   'max': 30},
    'PhysHlth':             {'label': 'Poor Physical Health Days', 'type': 'continuous', 'min': 0,   'max': 30},
    'DiffWalk':             {'label': 'Difficulty Walking',        'type': 'binary'},
    'Sex':                  {'label': 'Sex',                       'type': 'binary'},
    'Age':                  {'label': 'Age Category (1-13)',       'type': 'continuous', 'min': 1,   'max': 13},
    'Education':            {'label': 'Education Level (1-6)',     'type': 'continuous', 'min': 1,   'max': 6},
    'Income':               {'label': 'Income Level (1-8)',        'type': 'continuous', 'min': 1,   'max': 8},
}

# ── Risk category ─────────────────────────────────────────────
def get_risk_category(score):
    if score < 0.35:
        return 'Low'
    elif score < 0.65:
        return 'Medium'
    else:
        return 'High'

# ── Personalized advice ───────────────────────────────────────
def generate_advice(shap_dict, feature_values):
    advice = []
    sorted_features = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)

    for feature, shap_val in sorted_features[:5]:
        if shap_val > 0.02:
            if feature == 'BMI':
                bmi = feature_values.get('BMI', 25)
                advice.append(f"Your BMI of {bmi} is increasing your risk. "
                               f"Reducing it by even 5 points can significantly lower your diabetes risk.")
            elif feature == 'HighBP':
                advice.append("High blood pressure is a major risk factor. "
                               "Regular monitoring and a low-sodium diet can help manage it.")
            elif feature == 'HighChol':
                advice.append("High cholesterol is elevating your risk. "
                               "Consider reducing saturated fats and increasing fiber intake.")
            elif feature == 'GenHlth':
                advice.append("Your general health perception is affecting your risk score. "
                               "Regular checkups and lifestyle improvements can help.")
            elif feature == 'Age':
                advice.append("Age is a non-modifiable risk factor. "
                               "Focus on controllable factors like diet, exercise, and regular screening.")
            elif feature == 'PhysActivity':
                advice.append("Low physical activity is increasing your risk. "
                               "Even 30 minutes of walking daily can significantly reduce diabetes risk.")
            elif feature == 'Smoker':
                advice.append("Smoking increases insulin resistance. "
                               "Quitting smoking can meaningfully reduce your diabetes risk.")
            elif feature == 'HvyAlcoholConsump':
                advice.append("Heavy alcohol consumption affects blood sugar levels. "
                               "Moderating intake is recommended.")

    if not advice:
        advice.append("Your current health indicators show a low risk profile. "
                      "Maintain a healthy diet, regular exercise, and annual checkups.")
    return advice

# ── Extract SHAP array correctly from any shape ───────────────
def extract_shap_array(shap_vals, n_features):
    """Handles all shapes SHAP can return and extracts feature importances for class 1."""
    if isinstance(shap_vals, list):
        arr = np.array(shap_vals[1])
    else:
        arr = np.array(shap_vals)

    if arr.ndim == 3:
        # (1, n_features, 2) → sample 0, class 1
        arr = arr[0, :, 1]
    elif arr.ndim == 2 and arr.shape[0] == 1:
        # (1, n_features) → sample 0
        arr = arr[0, :]
    elif arr.ndim == 2 and arr.shape[1] == 2:
        # (n_features, 2) → class 1
        arr = arr[:, 1]
    else:
        arr = arr.flatten()

    return arr[:n_features]

# ── Main prediction function ──────────────────────────────────
def predict(feature_values: dict, model_name: str) -> dict:
    raw    = pd.DataFrame([feature_values], columns=FEATURE_NAMES)
    scaled = SCALER.transform(raw)

    model    = MODELS[model_name]
    pred     = int(model.predict(scaled)[0])
    prob     = float(model.predict_proba(scaled)[0][1])
    risk_cat = get_risk_category(prob)

    # ── SHAP / perturbation ───────────────────────────────────
    if model_name in ['svm', 'knn']:
        baseline = prob
        feature_midpoints = {
            'HighBP': 0.5, 'HighChol': 0.5, 'CholCheck': 0.5,
            'BMI': 28.0,   'Smoker': 0.5,   'Stroke': 0.0,
            'HeartDiseaseorAttack': 0.0, 'PhysActivity': 0.5,
            'Fruits': 0.5, 'Veggies': 0.5,  'HvyAlcoholConsump': 0.0,
            'AnyHealthcare': 0.5, 'NoDocbcCost': 0.5,
            'GenHlth': 3.0, 'MentHlth': 5.0, 'PhysHlth': 5.0,
            'DiffWalk': 0.5, 'Sex': 0.5, 'Age': 7.0,
            'Education': 4.0, 'Income': 4.0,
        }
        shap_dict = {}
        for fname in FEATURE_NAMES:
            modified   = feature_values.copy()
            modified[fname] = feature_midpoints.get(fname, 0.5)
            mod_scaled = SCALER.transform(pd.DataFrame([modified], columns=FEATURE_NAMES))
            perturbed  = float(model.predict_proba(mod_scaled)[0][1])
            shap_dict[fname] = round(baseline - perturbed, 6)
    else:
        explainer  = EXPLAINERS[model_name]
        shap_vals  = explainer.shap_values(scaled)
        shap_array = extract_shap_array(shap_vals, len(FEATURE_NAMES))
        shap_dict  = {FEATURE_NAMES[i]: float(shap_array[i]) for i in range(len(FEATURE_NAMES))}

    sorted_shap = dict(sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True))
    advice      = generate_advice(shap_dict, feature_values)

    return {
        'prediction':     pred,
        'risk_score':     round(prob, 4),
        'risk_percent':   round(prob * 100, 1),
        'risk_category':  risk_cat,
        'shap_values':    sorted_shap,
        'shap_json':      json.dumps(sorted_shap),
        'advice':         advice,
        'model_name':     model_name,
        'model_display':  MODEL_DISPLAY_NAMES[model_name],
        'model_accuracy': MODEL_ACCURACIES[model_name],
    }

# ── What-If analysis ──────────────────────────────────────────
def whatif_analysis(feature_values: dict, model_name: str, vary_feature: str, steps: int = 20) -> dict:
    meta   = FEATURE_META[vary_feature]
    values = [0, 1] if meta['type'] == 'binary' else np.linspace(meta['min'], meta['max'], steps).tolist()
    results = []

    for val in values:
        modified = feature_values.copy()
        modified[vary_feature] = val
        raw    = pd.DataFrame([modified], columns=FEATURE_NAMES)
        scaled = SCALER.transform(raw)
        prob   = float(MODELS[model_name].predict_proba(scaled)[0][1])
        results.append({'x': round(val, 2), 'y': round(prob * 100, 1)})

    return {
        'feature': vary_feature,
        'label':   FEATURE_META[vary_feature]['label'],
        'results': results,
        'type':    meta['type'],
    }

# ── All models comparison ─────────────────────────────────────
def compare_all_models(feature_values: dict) -> list:
    raw    = pd.DataFrame([feature_values], columns=FEATURE_NAMES)
    scaled = SCALER.transform(raw)
    results = []

    for model_name, model in MODELS.items():
        prob     = float(model.predict_proba(scaled)[0][1])
        pred     = int(model.predict(scaled)[0])
        risk_cat = get_risk_category(prob)
        results.append({
            'model':         model_name,
            'display_name':  MODEL_DISPLAY_NAMES[model_name],
            'risk_score':    round(prob, 4),
            'risk_percent':  round(prob * 100, 1),
            'risk_category': risk_cat,
            'prediction':    pred,
            'accuracy':      MODEL_ACCURACIES[model_name],
        })

    return sorted(results, key=lambda x: x['risk_score'], reverse=True)