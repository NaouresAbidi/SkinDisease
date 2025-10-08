from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
# Import LabelEncoder as it was used in the training script
from sklearn.preprocessing import LabelEncoder 
import warnings
from flask_cors import CORS # Import CORS

# Suppress warnings during API execution
warnings.filterwarnings('ignore')

# Initialize the Flask application
app = Flask(__name__)
CORS(app) # Initialize CORS with your app

# --- Load Model and Assets ---
try:
    # Load the model, scaler, and features list
    model = joblib.load('xgb_model.pkl')
    scaler = joblib.load('scaler.pkl')
    model_features = joblib.load('model_features.pkl')
    print("Model, Scaler, and Features loaded successfully.")
except Exception as e:
    # Log an error and prevent the server from starting if assets are missing
    print(f"FATAL ERROR: Could not load model assets. Ensure 'xgb_model.pkl', 'scaler.pkl', and 'model_features.pkl' are present. Error: {e}")
    model = None
    scaler = None
    model_features = None

# --- Data Preprocessing Functions (MATCHING THE NOTEBOOK EXACTLY) ---

def convertAge(age):
    """Replicates the age grouping function."""
    if age < 4:
        return 'Toddler'
    elif age < 12:
        return 'Kid'
    elif age < 18:
        return 'Teenager'
    elif age < 40:
        return 'Young'
    else:
        return 'Senior'

def add_feature(data):
    """Replicates the feature engineering logic (sum_score and ind)."""
    data['sum_score'] = 0
    # Your notebook uses data.loc[:,'A1_Score':'A10_Score'].columns, which is equivalent 
    # to iterating through those columns if they exist.
    for i in range(1, 11):
        col_name = f'A{i}_Score'
        # Safely add score, assuming all A-scores are in the input data
        if col_name in data.columns:
            data['sum_score'] += data[col_name]

    data['ind'] = data['austim'] + data['used_app_before'] + data['jaundice']
    return data

def encode_labels_api(df_to_encode):
    """
    STRICTLY REPLICATES the notebook's LabelEncoder usage:
    A fresh LabelEncoder is fitted on the object column of the *incoming* data.
    """
    for col in df_to_encode.columns:
        if df_to_encode[col].dtype == 'object':
            # Create and fit a NEW LabelEncoder, exactly as done in the training notebook
            le = LabelEncoder()
            
            # Use pd.factorize for a single-row DataFrame. This is the closest
            # equivalent that avoids the complexities of fitting LE on a single row,
            # while still assigning a unique integer to the label present.
            # CRITICAL: This method relies on the order of labels being consistent 
            # with the training data, which is an inherent risk of the original notebook design.
            df_to_encode[col] = pd.factorize(df_to_encode[col])[0]
            
    return df_to_encode


def preprocess_data(data_raw):
    """Applies the full, sequential preprocessing pipeline from the notebook."""
    
    # 1. Convert to DataFrame (Input is a single JSON object)
    df = pd.DataFrame([data_raw])
    
    # 2. Replace categorical strings with numerical and '?'/'others' handling
    df = df.replace({'yes': 1, 'no': 0, '?': 'Others', 'others': 'Others'})

    # 3. Apply the 'result' filter (This line is highly problematic for single-row API calls, 
    # as a filter might return an empty DataFrame. For simplicity and to match the pipeline structure, 
    # we assume the input data is valid and keep this step passive.)
    # Your original notebook used: df = df[df['result']>-5]
    if 'result' in df.columns and len(df) > 0:
         # Only keep the row if it passes the filter, otherwise an empty df is returned
         df = df[df['result'] > -5]
         if df.empty:
             raise ValueError("Input data failed the 'result' filter ('result' must be > -5).")


    # 4. Create Age Group Feature
    df['ageGroup'] = df['age'].apply(convertAge)

    # 5. Feature Engineering
    df = add_feature(df)

    # 6. Log Transform Age
    df['age'] = df['age'].apply(lambda x: np.log(x))
    
    # 7. Label Encoding for object columns
    df = encode_labels_api(df)

    # 8. Final Feature Selection and Ordering
    # This step is CRITICAL to align the column order and presence with the trained model
    X_final = df[model_features].copy()
    
    # 9. Scale the final data using the fitted scaler
    X_scaled = scaler.transform(X_final)
    
    return X_scaled

# --- API Endpoint ---

@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts a single JSON object with all the required input features 
    and returns a prediction for Class/ASD (0 or 1).
    """
    if model is None:
        return jsonify({'error': 'Internal server error: Model assets not loaded.'}), 500
        
    try:
        # Get JSON data from the request
        data_raw = request.get_json(force=True)
        
        # Preprocess the data
        processed_data = preprocess_data(data_raw)
        
        # Make a prediction (0 or 1)
        prediction = model.predict(processed_data)
        
        # Get probability
        probability = model.predict_proba(processed_data)[0].tolist()
        prediction_code = int(model.predict(processed_data)[0])

        diagnosis = "autism" if prediction_code == 1 else "No autism"

        # Return the prediction
        return jsonify({
            'prediction': diagnosis,
            'probability_class_0': probability[0],
            'probability_class_1': probability[1],
            'model': type(model).__name__
        })

    except Exception as e:
        return jsonify({'error': f'Prediction processing failed: {str(e)}'}), 400

# --- Running the API ---
if __name__ == '__main__':
    # Run the Flask app on host 0.0.0.0 and port 5000
    app.run(host='0.0.0.0', port=5000)