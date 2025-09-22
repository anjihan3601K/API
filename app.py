from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load the trained Random Forest model
model = joblib.load("random_forest_model.joblib")

# (Optional) If you saved the scaler, uncomment below
# scaler = joblib.load("scaler.joblib")

# Mapping disaster type codes -> names (edit based on your dataset’s actual mapping)
DISASTER_TYPE_MAP = {
    1: "Earthquake",
    2: "Flood",
    3: "Cyclone",
    4: "Drought",
    5: "Tsunami",
    6: "Landslide",
    7: "Volcano",
    8: "Wildfire",
    9: "Storm",
    10: "Other"
    # Add more if needed
}

@app.route("/")
def home():
    return "🌍 Disaster Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data
        data = request.get_json(force=True)

        # Expecting features in order: [Year, Dis Mag Scale, Dis Mag Value, Country, Longitude, Latitude]
        features = np.array(data["features"]).reshape(1, -1)

        # If using scaler
        # features = scaler.transform(features)

        # Model prediction
        prediction = model.predict(features)[0]

        # Convert code -> readable disaster type
        disaster_name = DISASTER_TYPE_MAP.get(int(prediction), f"Type {prediction}")

        return jsonify({
            "prediction_code": int(prediction),
            "prediction_label": disaster_name
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    # Use Render's port if available, else default to 5000
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
