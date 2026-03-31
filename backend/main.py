from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os
import pandas as pd
import numpy as np
import shap

app = FastAPI(title="Sleep Disorder Prediction API")

# Allow requests from the Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Models
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
try:
    xgb_clf = joblib.load(os.path.join(MODEL_DIR, 'xgb_model.joblib'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
    encoders = joblib.load(os.path.join(MODEL_DIR, 'encoders.joblib'))
    
    import json
    with open(os.path.join(MODEL_DIR, 'features.json'), 'r') as f:
        features = json.load(f)
        
    print("Models loaded successfully.")
    
    # Initialize SHAP explainer
    explainer = shap.TreeExplainer(xgb_clf)
except Exception as e:
    print(f"Error loading models: {e}. Ensure you have run export_model.py first.")
    xgb_clf, scaler, encoders, features, explainer = None, None, None, [], None

class PredictionRequest(BaseModel):
    age: int
    gender: str
    occupation: str
    bmi: float
    country: str
    sleep_duration_hrs: float
    sleep_quality_score: float
    rem_percentage: float
    deep_sleep_percentage: float
    sleep_latency_mins: int
    wake_episodes_per_night: int
    caffeine_mg_before_bed: int
    alcohol_units_before_bed: float
    screen_time_before_bed_mins: int
    exercise_day: int
    steps_that_day: int
    nap_duration_mins: int
    stress_score: float
    work_hours_that_day: float
    chronotype: str
    mental_health_condition: str
    heart_rate_resting_bpm: int
    sleep_aid_used: int
    shift_work: int
    room_temperature_celsius: float
    weekend_sleep_diff_hrs: float
    season: str
    day_type: str

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Sleep Disorder Inference API"}

@app.post("/predict")
def predict(data: PredictionRequest):
    if xgb_clf is None:
        raise HTTPException(status_code=500, detail="Models not loaded")

    # Convert request to dictionary
    input_data = data.model_dump()
    
    # Create DataFrame
    df = pd.DataFrame([input_data])
    
    # Check features matching
    if list(df.columns) != features:
        df = df[features]  # reorder to match training features

    # Apply Encoders for categorical
    for col, le in encoders.items():
        if col == "target_sleep_disorder_risk":
            continue
        # Handling unseen labels gracefully:
        # If a label is not in classes_, we could either throw an error or default to something
        if df[col][0] not in le.classes_:
            # fallback to first class or handle appropriately
            df[col] = le.classes_[0] 
        df[col] = le.transform(df[col])
        
    # Scale numerical
    X_scaled = scaler.transform(df)
    
    # Predict
    pred_idx = xgb_clf.predict(X_scaled)[0]
    probabilities = xgb_clf.predict_proba(X_scaled)[0]
    
    target_le = encoders.get("target_sleep_disorder_risk")
    pred_class = target_le.inverse_transform([pred_idx])[0] if target_le else str(pred_idx)
    
    # SHAP Explanations
    # Calculate SHAP values for the specific predicted class (for multiclass)
    shap_values = explainer.shap_values(X_scaled)
    
    # SHAP values output for XGBoost multiclass can be a 3D array: (n_samples, n_features, n_classes)
    if isinstance(shap_values, list):
        class_shap = shap_values[pred_idx][0]
    elif len(shap_values.shape) == 3:
        class_shap = shap_values[0, :, pred_idx]
    else:
        # For binary or some setups
        class_shap = shap_values[0]

    # Map SHAP values to features
    feature_impacts = []
    for i, feature_name in enumerate(features):
        feature_impacts.append({
            "feature": feature_name,
            "impact": float(class_shap[i]),
            "value": input_data[feature_name]
        })
    
    # Sort by absolute impact to find top reasons
    feature_impacts.sort(key=lambda x: abs(x["impact"]), reverse=True)
    
    top_reasons = []
    # Identify top 3 features pulling the prediction towards this class (positive impact)
    positive_impacts = [f for f in feature_impacts if f["impact"] > 0]
    
    for f in positive_impacts[:3]:
        # Formulate human readable reason
        val = f['value']
        feat = f['feature'].replace('_', ' ').capitalize()
        # Custom logic for "Why" text based on feature
        reason = f"{feat} ({val})"
        top_reasons.append({
            "feature": feat,
            "value": val,
            "impact_score": f["impact"]
        })

    return {
        "prediction": pred_class,
        "probability": float(probabilities[pred_idx]),
        "all_probabilities": {str(target_le.classes_[i]): float(p) for i, p in enumerate(probabilities)},
        "top_reasons": top_reasons
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
