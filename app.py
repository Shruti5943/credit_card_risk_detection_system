# app.py - FINAL CORRECTED CODE

from flask import Flask, render_template, request
import joblib
import numpy as np
import traceback 

# Initialize the Flask App
app = Flask(__name__)

# ==========================================================
# 🛑 CRITICAL SECTION: Model and Scaler Loading
# ==========================================================
try:
    model = joblib.load('fraud_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("✅ Model and Scaler loaded successfully!")
except Exception as e:
    print(f"FATAL ERROR loading model/scaler. Did you run fraud_detection.py? Error: {e}")
    exit()


# --- Web Routes ---

@app.route('/')
def home():
    """Renders the main input form page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST']) 
def predict():
    """Handles form submission, processes data, and returns prediction."""
    try:
        data = request.form.to_dict()
        time_val = float(data.get('Time', 0)) 
        amount_val = float(data.get('Amount', 0))

        # --- Data Preprocessing ---
        
        # Step 1: Prepare the raw features for scaling (Time and Amount)
        raw_time_amount_array = np.array([[time_val, amount_val]])
        
        # Scale the Time and Amount columns
        scaled_time_amount = scaler.transform(raw_time_amount_array)[0]
        
        # 🛑 CRITICAL FIX: Assemble the FINAL 2-feature array for the model
        # The model now expects ONLY [Time_scaled, Amount_scaled]
        prediction_input = np.array([
            scaled_time_amount[0],          # Scaled Time
            scaled_time_amount[1]           # Scaled Amount
        ]).reshape(1, -1) 
        
        # --- Prediction ---
        prediction = model.predict(prediction_input)
        prediction_proba = model.predict_proba(prediction_input)[0]
        output = int(prediction[0])
        
        if output == 1:
            result_text = f"FRAUDULENT TRANSACTION (Confidence: {prediction_proba[1]*100:.2f}%)"
            result_color = "text-danger"
        else:
            result_text = f"Legitimate Transaction (Confidence: {prediction_proba[0]*100:.2f}%)"
            result_color = "text-success"

    except Exception as e:
        print("\n--- INTERNAL SERVER TRACEBACK ---")
        traceback.print_exc()
        print("---------------------------------")
        result_text = "An Internal Error Occurred: Please check server logs."
        result_color = "text-warning"
        
    return render_template('index.html', prediction_text=result_text, color=result_color)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0')