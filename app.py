from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import joblib
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)
# Allow cross-origin requests (useful for browser testing and external clients)
CORS(app)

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

@app.route("/predict", methods=["GET", "POST"])
def predict():
    try:
        # Support JSON body: {"features": [...]}, or form field 'features' (comma-separated),
        # or individual fields feature0, feature1, ...
        data = None
        try:
            data = request.get_json(silent=True)
        except Exception:
            data = None

        if data and isinstance(data, dict) and "features" in data:
            features_arr = data["features"]
        elif "features" in request.form:
            features_arr = [float(x.strip()) for x in request.form["features"].split(",") if x.strip() != ""]
        else:
            # try query params or form fields feature0, feature1, ...
            features_arr = []
            i = 0
            while True:
                key = f"feature{i}"
                if key in request.values:
                    features_arr.append(float(request.values.get(key)))
                    i += 1
                else:
                    break

        if len(features_arr) == 0:
            # If GET, render a simple HTML form to allow browser input
            if request.method == "GET":
                form_html = """
                <html>
                <head><title>Disaster Prediction</title></head>
                <body>
                  <h2>Disaster Prediction</h2>
                  <form method="post" action="/predict">
                    <label>Features (comma-separated):</label><br/>
                    <input name="features" style="width:400px" placeholder="2023,7,6.5,1,75.85,18.52" /><br/><br/>
                    <button type="submit">Predict</button>
                  </form>
                </body>
                </html>
                """
                return render_template_string(form_html)

            return jsonify({"error": "No features provided. Send JSON {'features':[...]} or form field 'features'."}), 400

        features = np.array(features_arr).reshape(1, -1)

        # If using scaler
        # features = scaler.transform(features)

        # Model prediction
        prediction = model.predict(features)[0]

        # Convert code -> readable disaster type
        disaster_name = DISASTER_TYPE_MAP.get(int(prediction), f"Type {prediction}")

        result = {"prediction_code": int(prediction), "prediction_label": disaster_name}

        # If the client prefers HTML, render a small result page (useful when testing in browser)
        accept = request.headers.get("Accept", "")
        if "text/html" in accept or request.form:
            html = """
            <html>
            <head><title>Prediction Result</title></head>
            <body>
              <h2>Prediction</h2>
              <p><strong>Code:</strong> {{ code }}</p>
              <p><strong>Label:</strong> {{ label }}</p>
              <p><a href="/predict">Make another prediction</a></p>
            </body>
            </html>
            """
            return render_template_string(html, code=result["prediction_code"], label=result["prediction_label"])

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    # Use Render's port if available, else default to 5000
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)

    #app.run(debug=True, host="0.0.0.0", port=5000)
