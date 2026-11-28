# DiabetesIQ — Machine Learning-Based Diabetes Prediction

DiabetesIQ is a Django web application that uses machine learning to classify diabetes-related survey responses. A user enters 21 health and lifestyle indicators, such as BMI, high blood pressure, physical activity, and age group. The application displays the model’s prediction and uses SHAP to explain which inputs influenced the result.

[Open the DiabetesIQ live demo](https://diabeteiq.onrender.com/)

## System Architecture

User → Django web form → 21 health indicators → Data scaling → Trained ML model → Prediction → SHAP explanation → Result page

## Project Files

| File or folder | Purpose |
|---|---|
| `manage.py` | Runs Django commands and starts the local web server. |
| `core/` | Contains project settings and main URL routes. |
| `accounts/` | Handles user registration and login. |
| `predictor/` | Handles patient records, prediction requests, and results. |
| `predictor/ml_engine.py` | Loads the trained models, scaler, feature names, and SHAP explainers. |
| `ml_models/` | Stores the saved models and preprocessing files. |
| `templates/` | Contains the HTML pages for the dashboard, forms, and results. |
| `train_models.py` | Trains and evaluates six classifiers and saves their files. |
| `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` | Contains the survey data used for training and testing. |
| `requirements.txt` | Lists the Python packages required to run the application. |
| `build.sh` and `Procfile` | Define the build steps and web server command for deployment. |

## Technologies Used

- Python and Django for the web application
- scikit-learn for preprocessing, training, and prediction
- pandas and NumPy for handling data
- SHAP for explaining individual predictions
- Joblib for saving and loading trained models
- SQLite for local user and prediction records
- HTML templates for the user interface

## Dataset

The project uses the balanced **BRFSS 2015 Diabetes Health Indicators** dataset. It contains **70,692 survey records**, **21 input features**, and one target column named `Diabetes_binary`.

| Example input | Meaning |
|---|---|
| `BMI` | Body mass index |
| `HighBP` | Whether the respondent reported high blood pressure |
| `HighChol` | Whether the respondent reported high cholesterol |
| `PhysActivity` | Whether the respondent reported physical activity |
| `GenHlth` | Self-reported general health on a scale of 1 to 5 |
| `Age` | Age group encoded from 1 to 13 |

## Machine Learning Models

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. K-Nearest Neighbors (KNN)
6. Gradient Boosting

The training script scales the inputs to the range `[-1, 1]` and uses an 80/20 training and testing split. It reports accuracy, precision, recall, F1 score, and ROC AUC for each model.

## Prediction Process

1. The user signs in and enters the health indicators in the prediction form.
2. The application arranges the inputs in the same order used during training.
3. The saved scaler transforms the inputs to the range used by the model.
4. The selected model returns a predicted class and a score for class 1.
5. The application uses the score to display a Low, Medium, or High category.
6. SHAP shows which inputs pushed that individual prediction higher or lower.

For example, two records can receive the same predicted class while different inputs have the strongest influence on each result.

## Main Features

- User registration and login
- Individual predictions through a web form
- Batch prediction through file upload
- Comparison of predictions across multiple models
- Patient records and prediction history
- SHAP explanations for individual results

## Run Locally on Windows

Open PowerShell in the project folder containing `manage.py`. Use Python 3.11.

### 1. Create a virtual environment

    py -3.11 -m venv venv

### 2. Install the required packages

    .\venv\Scripts\python.exe -m pip install -r requirements.txt

### 3. Configure Django for local development

    $env:SECRET_KEY = (.\venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(50))")
    $env:DEBUG = "True"

### 4. Create the database tables

    .\venv\Scripts\python.exe manage.py migrate

### 5. Start the application

    .\venv\Scripts\python.exe manage.py runserver

Open **http://127.0.0.1:8000/** in a browser. Register a demo account, enter sample values, and submit a prediction. The application loads the trained files from `ml_models/` at startup.

## Important Notes

- Keep the trained models, scaler, feature names, and SHAP files together in `ml_models/`.
- Use fictional patient details when demonstrating the application.
- The dataset has a balanced class distribution. The displayed score describes the model’s output on this type of data. It should not be interpreted as a person’s clinical probability of diabetes.
- This project is intended for machine learning education and demonstration.

## Project Objective

The goal is to demonstrate the complete path from survey data to an explainable prediction. A user can enter one sample, compare how different classifiers respond, and inspect which health indicators influenced the result.
