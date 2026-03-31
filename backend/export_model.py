import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os
import json

def train_and_export():
    print("Loading dataset...")
    # Go up one directory to access 'Data'
    dataset_path = os.path.join(os.path.dirname(__file__), '..', 'Data', 'sleep_health_dataset.csv')
    df = pd.read_csv(dataset_path)

    print("Preprocessing data...")
    categorical_cols = ['gender', 'occupation', 'country', 'chronotype', 'mental_health_condition', 'season', 'day_type']
    encoders = {}
    df_encoded = df.copy()

    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoders[col] = le
    
    # Also encode the target to ensure continuous labels
    target_le = LabelEncoder()
    df_encoded['sleep_disorder_risk'] = target_le.fit_transform(df_encoded['sleep_disorder_risk'])
    encoders['target_sleep_disorder_risk'] = target_le

    # Identify features
    features = [c for c in df.columns if c not in ['person_id', 'felt_rested', 'sleep_disorder_risk', 'cognitive_performance_score']]
    
    X = df_encoded[features]
    y = df_encoded['sleep_disorder_risk']

    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Training XGBoost Classifier...")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=5, 
        learning_rate=0.1, 
        random_state=42, 
        eval_metric='mlogloss', 
        n_jobs=-1
    )
    xgb_clf.fit(X_scaled, y)

    # Make sure output directory exists
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)

    print("Exporting artifacts...")
    joblib.dump(xgb_clf, os.path.join(model_dir, 'xgb_model.joblib'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.joblib'))
    joblib.dump(encoders, os.path.join(model_dir, 'encoders.joblib'))
    
    # Save the feature list
    with open(os.path.join(model_dir, 'features.json'), 'w') as f:
        json.dump(features, f)

    feature_dtypes = {c: str(df[c].dtype) for c in features}
    with open(os.path.join(model_dir, 'feature_dtypes.json'), 'w') as f:
        json.dump(feature_dtypes, f)

    print(f"Export complete. Saved to {model_dir}")
    print(f"Number of features: {len(features)}")
    print("Classes mapped as:")
    for idx, cls in enumerate(target_le.classes_):
        print(f"  {idx} -> {cls}")

if __name__ == '__main__':
    train_and_export()
