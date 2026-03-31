import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, roc_auc_score, f1_score, mean_squared_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Set aesthetic styling for charts
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


# Load dataset
df = pd.read_csv('Data/sleep_health_dataset.csv')
print(f"Dataset shape: {df.shape}")
df.head()


# EDA: Occupation Sleep Gap
plt.figure(figsize=(14, 8))
sns.boxplot(data=df, x='sleep_duration_hrs', y='occupation', order=df.groupby('occupation')['sleep_duration_hrs'].mean().sort_values().index)
plt.title('Average Sleep Duration by Occupation', fontsize=16)
plt.xlabel('Sleep Duration (Hours)', fontsize=12)
plt.ylabel('Occupation', fontsize=12)
plt.show()


# EDA: Caffeine vs Sleep Latency
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df.sample(5000), x='caffeine_mg_before_bed', y='sleep_latency_mins', alpha=0.3, color='orange')
plt.title('Effect of Caffeine Before Bed on Sleep Latency', fontsize=16)
plt.xlabel('Caffeine (mg)', fontsize=12)
plt.ylabel('Sleep Latency (mins)', fontsize=12)
plt.show()


# EDA: Age vs Deep Sleep
plt.figure(figsize=(10, 6))
sns.lineplot(data=df, x='age', y='deep_sleep_percentage', errorbar=None, color='indigo')
plt.title('Decline in Deep Sleep with Age', fontsize=16)
plt.xlabel('Age', fontsize=12)
plt.ylabel('Deep Sleep Percentage (%)', fontsize=12)
plt.show()


# Data Preprocessing
categorical_cols = ['gender', 'occupation', 'country', 'chronotype', 'mental_health_condition', 'season', 'day_type', 'sleep_disorder_risk']
encoders = {}
df_encoded = df.copy()

for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    encoders[col] = le

# Identify features and targets
features = [c for c in df_encoded.columns if c not in ['person_id', 'felt_rested', 'sleep_disorder_risk', 'cognitive_performance_score']]

X = df_encoded[features]
y_felt_rested = df_encoded['felt_rested']
y_sleep_disorder = df_encoded['sleep_disorder_risk']
y_cognitive = df_encoded['cognitive_performance_score']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Task 1: Binary Classification - Predicting 'felt_rested'
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_felt_rested, test_size=0.2, random_state=42)

rf_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_clf.fit(X_train, y_train)

y_pred = rf_clf.predict(X_test)
y_pred_proba = rf_clf.predict_proba(X_test)[:, 1]

print("Task 1 Results: 'felt_rested'\n")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Task 2: Multiclass Classification - Predicting 'sleep_disorder_risk'
X_train2, X_test2, y_train2, y_test2 = train_test_split(X_scaled, y_sleep_disorder, test_size=0.2, random_state=42)

xgb_clf = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, eval_metric='mlogloss', n_jobs=-1)
xgb_clf.fit(X_train2, y_train2)

y_pred2 = xgb_clf.predict(X_test2)
f1_mac = f1_score(y_test2, y_pred2, average='macro')

print("Task 2 Results: 'sleep_disorder_risk'\n")
print(f"F1-Macro: {f1_mac:.4f}")
print("\nClassification Report:")
print(classification_report(y_test2, y_pred2, target_names=encoders['sleep_disorder_risk'].classes_))


# Task 3: Regression - Predicting 'cognitive_performance_score'
X_train3, X_test3, y_train3, y_test3 = train_test_split(X_scaled, y_cognitive, test_size=0.2, random_state=42)

xgb_reg = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1)
xgb_reg.fit(X_train3, y_train3)

y_pred3 = xgb_reg.predict(X_test3)

rmse = np.sqrt(mean_squared_error(y_test3, y_pred3))
r2 = r2_score(y_test3, y_pred3)

print("Task 3 Results: 'cognitive_performance_score'\n")
print(f"RMSE: {rmse:.4f}")
print(f"R-squared: {r2:.4f}")


# Feature Importance for Cognitive Performance Model
importances = xgb_reg.feature_importances_
indices = np.argsort(importances)[-10:] # Top 10

plt.figure(figsize=(10, 6))
plt.title('Top 10 Feature Importances for Cognitive Performance Score', fontsize=16)
plt.barh(range(len(indices)), importances[indices], color='teal', align='center')
plt.yticks(range(len(indices)), [features[i] for i in indices])
plt.xlabel('Relative Importance')
plt.show()
