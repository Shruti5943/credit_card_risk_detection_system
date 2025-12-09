# fraud_detection.py - FINAL COMPLETE SCRIPT for Demo App

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings 

warnings.filterwarnings("ignore")
pd.set_option('display.max_columns', None)

# --- 1. Load Data ---
FILE_NAME = "creditcard.csv" 

try:
    data = pd.read_csv(FILE_NAME, encoding='latin-1')
    print(f"✅ Data loaded successfully from {FILE_NAME}.")
except FileNotFoundError:
    print(f"FATAL ERROR: '{FILE_NAME}' not found.")
    print("Please ensure the data file is in the same directory.")
    exit()
except pd.errors.EmptyDataError:
    print(f"FATAL ERROR: '{FILE_NAME}' is empty or invalid. Please check the file content.")
    exit()


# --- 2. Identify and Prepare Features ---

TARGET_COLUMN = 'Class' # Based on your original dataset, 'Class' is the target.

if TARGET_COLUMN not in data.columns:
    print(f"FATAL ERROR: Target column '{TARGET_COLUMN}' not found.")
    exit()

print(f"✅ Target column identified as: {TARGET_COLUMN}")
y = data[TARGET_COLUMN]

# 🛑 CRITICAL FIX: Select ONLY 'Time' and 'Amount' for the model
X = data[['Time', 'Amount']]
FEATURES_TO_SCALE = ['Time', 'Amount']

# Isolate the features that need scaling
features_for_scaler = X[FEATURES_TO_SCALE]
scaler = StandardScaler()

# Fit and transform the features TOGETHER
X[FEATURES_TO_SCALE] = scaler.fit_transform(features_for_scaler)
print("✅ Time and Amount features scaled successfully.")


# --- 3. Splitting Data ---
if len(y.unique()) < 2:
    print("FATAL ERROR: Target column has less than two unique values (not suitable for classification).")
    exit()
    
# Split the 2-feature dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# --- 4. Model Training ---

# Model is now trained on only 2 features: Time and Amount
model = LogisticRegression(solver='liblinear', random_state=42)
model.fit(X_train, y_train)
print("✅ Logistic Regression Model trained successfully on only TIME and AMOUNT.")


# --- 5. Save Model and Scaler ---

joblib.dump(model, 'fraud_model.pkl')
print("\n✅ Trained model saved as 'fraud_model.pkl'")
joblib.dump(scaler, 'scaler.pkl')
print("✅ StandardScaler saved as 'scaler.pkl'")

# --- 6. Rerun Flask App ---
print("\n🔥 Ready to run the web application! 🔥")
print("Now run 'python app.py' in your terminal.")