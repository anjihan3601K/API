# ML Model Documentation — Natural-Prediction/ML-Model

## 1. Purpose
- This repository holds a trained Random Forest classification model (scikit-learn) for predicting a "Disaster Type" code from a small set of features about an event. The API serves predictions for single examples via a Flask app.

## 2. What’s included
- `random_forest_model.joblib` — trained scikit-learn RandomForest model (artifact used by the API).
- `preprocessed_data.csv` — preprocessed dataset used for training and inspection (16k+ rows).
- `app.py` — small Flask application exposing `/predict` and a root health endpoint.
- `requirements.txt` — pinned Python dependencies used by the project.

## 3. Model family and artifacts
- Model type: scikit-learn RandomForestClassifier (loaded with `joblib`).
- Artifact: `random_forest_model.joblib` (loaded in `app.py`).
- Optionally a scaler can be used (commented in `app.py`); if present it would be loaded from `scaler.joblib`.

## 4. Input schema (feature order)
The Flask API expects a JSON body with a single key `features` whose value is a list of numeric values in the exact order used at training.

- Expected order (as documented in `app.py`):
  1. Year (e.g., 2023)
  2. Dis Mag Scale (numeric code)
  3. Dis Mag Value (magnitude/measurement)
  4. Country (numeric code)
  5. Longitude (projected/x value used in preprocessed CSV)
  6. Latitude (projected/y value used in preprocessed CSV)

Example payload (PowerShell / Invoke-RestMethod / curl):

PowerShell:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" \
  -Method Post \
  -ContentType "application/json" \
  -Body '{"features": [2023, 7, 6.5, 1, 75.85, 18.52]}'
```

curl:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [2023, 7, 6.5, 1, 75.85, 18.52]}'
```

Example successful response:

```json
{
  "prediction_code": 2,
  "prediction_label": "Flood"
}
```

Note: The `DISASTER_TYPE_MAP` in `app.py` converts numeric codes to human names. Update that mapping if your training labels differ.

## 5. How inference works (implementation notes)
- `app.py` loads `random_forest_model.joblib` at import time using `joblib.load`.
- The `/predict` endpoint extracts `features` from the JSON body, reshapes to 2D array, (optionally scales), then calls `model.predict`.
- The returned numeric label is mapped to a string using `DISASTER_TYPE_MAP` and returned as JSON.

## 6. Running the API locally (Windows)

1. Activate the virtual environment in this repository:

```powershell
.# Using the provided venv in `venv2` (PowerShell)
& .\venv2\Scripts\Activate.ps1
```

2. Install dependencies (if not already installed):

```powershell
python -m pip install -r requirements.txt
```

3. Start the Flask app (development mode):

```powershell
python app.py
```

4. Test the `/predict` endpoint using the example above.

If you receive a connection error ("Unable to connect to the remote server") it usually means the server is not running or listening on the expected port. See troubleshooting below.

## 7. Troubleshooting common issues

- "Unable to connect to the remote server" when calling `http://127.0.0.1:5000/predict`:
  - Confirm `app.py` is running. In the same terminal where you started the server you should see Flask logs similar to "Running on http://0.0.0.0:5000/".
  - Make sure you started the app inside the virtual environment that has the needed packages.
  - Check firewall rules on Windows if the process is running but not reachable.
  - Verify no other process is using port 5000. To check on Windows PowerShell:

```powershell
Get-NetTCPConnection -LocalPort 5000 -ErrorAction SilentlyContinue
```

- If the model file is missing or corrupted, Flask will fail at import time with a joblib error. Ensure `random_forest_model.joblib` is present in the repository root.
- If your features are scaled at training time, uncomment and load the scaler in `app.py` and apply it before prediction.

## 8. Reproducing training / understanding data
- The `preprocessed_data.csv` includes columns:
  `Year,Dis Mag Scale,Dis Mag Value,Country,Longitude,Latitude,Disaster Type`
- The target column is `Disaster Type` (numeric codes). The dataset contains ~16k rows.

## 9. Limitations and next steps
- The current API uses Flask dev server — for production use replace with a WSGI server like Gunicorn (add `gunicorn` to `requirements.txt`) or containerize the app.
- Consider adding input validation to `/predict` to return 4xx errors for malformed requests.
- Add unit tests for the preprocessing logic and an integration test for `/predict`.

## 10. Contact / Ownership
- Repository owner: anjihan3601K
- File last inspected: `app.py`, `preprocessed_data.csv`, `requirements.txt`

---

If you want I can also:
- Add a small FastAPI replacement with typed input model and automatic docs (OpenAPI). This improves validation and observability.
- Add a Dockerfile and a small GitHub Actions workflow to build and push an image.

If you'd like me to proceed with any of those, tell me which one and I'll add it.
