"""
🚀 FAST TRAINING - Complete in 5-10 minutes!
No complicated models, just what works best!
"""

import pandas as pd
import numpy as np
import os
import joblib
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

print("="*60)
print("🚀 FAST RAINFALL PREDICTION TRAINING")
print("="*60)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================
print("\n📂 Loading data...")
df = pd.read_csv('data/weatherAUS.csv')
print(f"   ✅ Loaded {len(df):,} records")

# ============================================================
# STEP 2: CLEAN DATA
# ============================================================
print("\n🧹 Cleaning data...")

# Keep only rows with RainTomorrow
df = df.dropna(subset=['RainTomorrow'])
df['RainTomorrow'] = df['RainTomorrow'].map({'Yes': 1, 'No': 0})
df['RainToday'] = df['RainToday'].map({'Yes': 1, 'No': 0})

print(f"   ✅ Cleaned: {len(df):,} records")

# ============================================================
# STEP 3: SELECT IMPORTANT FEATURES (ONLY 10!)
# ============================================================
print("\n📊 Using 10 most important features...")

features = [
    'Humidity9am',      # Morning humidity
    'Humidity3pm',      # Afternoon humidity
    'Pressure9am',      # Morning pressure
    'Pressure3pm',      # Afternoon pressure
    'Temp9am',          # Morning temperature
    'Temp3pm',          # Afternoon temperature
    'WindSpeed9am',     # Morning wind
    'WindSpeed3pm',     # Afternoon wind
    'RainToday',        # Did it rain today?
    'Cloud9am'          # Morning cloud cover
]

# Fill missing values with median
for col in features:
    df[col] = df[col].fillna(df[col].median())

X = df[features]
y = df['RainTomorrow']

print(f"   ✅ Features: {len(features)} columns")
print(f"   ✅ Samples: {len(X):,}")

# ============================================================
# STEP 4: SPLIT DATA
# ============================================================
print("\n📊 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   ✅ Training: {len(X_train):,} samples")
print(f"   ✅ Testing: {len(X_test):,} samples")

# ============================================================
# STEP 5: SCALE DATA (IMPORTANT!)
# ============================================================
print("\n⚙️ Scaling data...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# STEP 6: TRAIN MODELS (ONLY 3 FAST ONES!)
# ============================================================
print("\n🚀 Training models (this will take 2-5 minutes)...")
print("="*50)

results = []

# Model 1: Random Forest (Best balance of speed & accuracy)
print("\n🌲 Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=50,      # Only 50 trees (not 200!)
    max_depth=10,          # Limited depth
    min_samples_split=5,
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train_scaled, y_train)
rf_pred = rf.predict(X_test_scaled)
rf_proba = rf.predict_proba(X_test_scaled)[:, 1]

results.append({
    'Model': 'Random Forest',
    'Accuracy': accuracy_score(y_test, rf_pred),
    'F1 Score': f1_score(y_test, rf_pred),
    'ROC AUC': roc_auc_score(y_test, rf_proba)
})
print(f"   ✅ Accuracy: {results[-1]['Accuracy']*100:.1f}%")
print(f"   ✅ F1 Score: {results[-1]['F1 Score']:.3f}")

# Model 2: Logistic Regression (Very Fast!)
print("\n📈 Training Logistic Regression...")
lr = LogisticRegression(
    max_iter=500,
    random_state=42,
    n_jobs=-1
)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_proba = lr.predict_proba(X_test_scaled)[:, 1]

results.append({
    'Model': 'Logistic Regression',
    'Accuracy': accuracy_score(y_test, lr_pred),
    'F1 Score': f1_score(y_test, lr_pred),
    'ROC AUC': roc_auc_score(y_test, lr_proba)
})
print(f"   ✅ Accuracy: {results[-1]['Accuracy']*100:.1f}%")
print(f"   ✅ F1 Score: {results[-1]['F1 Score']:.3f}")

# Model 3: Decision Tree (Simple & Fast!)
print("\n🌳 Training Decision Tree...")
dt = DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=5,
    random_state=42
)
dt.fit(X_train_scaled, y_train)
dt_pred = dt.predict(X_test_scaled)
dt_proba = dt.predict_proba(X_test_scaled)[:, 1]

results.append({
    'Model': 'Decision Tree',
    'Accuracy': accuracy_score(y_test, dt_pred),
    'F1 Score': f1_score(y_test, dt_pred),
    'ROC AUC': roc_auc_score(y_test, dt_proba)
})
print(f"   ✅ Accuracy: {results[-1]['Accuracy']*100:.1f}%")
print(f"   ✅ F1 Score: {results[-1]['F1 Score']:.3f}")

# ============================================================
# STEP 7: PICK THE BEST MODEL
# ============================================================
print("\n" + "="*50)
print("🏆 Choosing Best Model...")

results_df = pd.DataFrame(results)
best_idx = results_df['F1 Score'].idxmax()
best_model_name = results_df.loc[best_idx, 'Model']

# Save the best model
print(f"\n🏆 Best Model: {best_model_name}")

# Create model directory
os.makedirs('data/models', exist_ok=True)

# Save best model based on which one performed best
if best_model_name == 'Random Forest':
    best_model = rf
elif best_model_name == 'Logistic Regression':
    best_model = lr
else:
    best_model = dt

# Save model
joblib.dump(best_model, 'data/models/best_model.pkl')

# Save preprocessor (scaler)
with open('data/models/preprocessor.pkl', 'wb') as f:
    pickle.dump({
        'scaler': scaler,
        'features': features
    }, f)

print(f"   ✅ Model saved to: data/models/best_model.pkl")
print(f"   ✅ Preprocessor saved to: data/models/preprocessor.pkl")

# ============================================================
# STEP 8: RESULTS SUMMARY
# ============================================================
print("\n" + "="*60)
print("📊 TRAINING RESULTS")
print("="*60)
print(results_df.to_string(index=False))

print("\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)
print(f"🏆 Best Model: {best_model_name}")
print(f"📈 Accuracy: {results_df.loc[best_idx, 'Accuracy']*100:.1f}%")
print(f"📈 F1 Score: {results_df.loc[best_idx, 'F1 Score']:.3f}")
print("\n🚀 RUN THE APP NOW:")
print("   python run_app.py")
print("   OR")
print("   streamlit run app/main.py")
print("="*60)