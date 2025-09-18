import pickle
from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)



# * Load the pickel files 
# Model
with open("./regression_model/model (1).pkl", "rb") as f:
    model = pickle.load(f)
# Ordinal Encoder
with open("./regression_model/ordinal_encoder.pkl", "rb") as f:
    ordinal = pickle.load(f)
# Scaler Encoder
with open("./regression_model/scaler_encoder.pkl", "rb") as f:
    scaler = pickle.load(f)

# predict function 
def predict_one(sample_row):
    """
    Make a prediction for a single row from the dataset.
    sample_row: pandas DataFrame row (from df.sample() or X_test.sample())
    """
    # If input is a DataFrame (from sample()), convert to Series
    if isinstance(sample_row, pd.DataFrame):
        sample_row = sample_row.iloc[0]

    # Extract features
    role = sample_row["role"]
    years_experience = float(sample_row["years_experience"])
    degree = sample_row["degree"]
    company_size = sample_row["company_size"]
    location = sample_row["location"]
    level = sample_row["level"]

    # Scale numerical feature
    years_exp_scaled = scaler.transform([[years_experience]])[0][0]  # ✅ force scalar

    # Encode categorical features
    categorical_encoded = ordinal.transform(
        [[role, degree, company_size, location, level]]
    )[0]

    # Combine features into a 1D array
    features = np.concatenate([categorical_encoded, [years_exp_scaled]])

    # Predict
    prediction = model.predict([features])

    return prediction[0]

@app.route('/')
def home():
    return "ML API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        data = {
            "role": [data["role"]],
            "years_experience": [float(data["years_experience"])],
            "degree": [data["degree"]],
            "company_size": [data["company_size"]],
            "location": [data["location"]],
            "level": [data["level"]],
            # "salary_mad": [14331.0]
        }

        df_test = pd.DataFrame(data)
        predict_one(df_test)


        return jsonify({"predicted_salary": float(predict_one(df_test))})
    
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)



        # #* Demo Get JSON data
        # data = request.get_json()
        # years_exp = data['years_experience']

        # # Convert to 2D array
        # X_new = np.array([[years_exp]])

        # # Scale
        # X_scaled = scaler.transform(X_new)

        # # Predict
        # prediction = model.predict(X_scaled)