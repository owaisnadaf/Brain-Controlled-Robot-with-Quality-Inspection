# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
import pickle
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*60)
print("  🧠 TRAINING MODEL WITH BALANCED DATA")
print("="*60)

# Load data
print("\n📂 Loading training_data_ready.csv...")
df = pd.read_csv('training_data_ready.csv')
print(f"   Shape: {df.shape}")
print(f"   Class 0: {(df['label']==0).sum()} samples")
print(f"   Class 1: {(df['label']==1).sum()} samples")

# Prepare features
feature_cols = [c for c in df.columns if c != 'label']
X = df[feature_cols].values
y = df['label'].values

# Handle any inf/nan
X = np.nan_to_num(X, nan=1e-10, posinf=1e-10, neginf=1e-10)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
print("\n⚖️ Scaling features...")
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
print("\n🌲 Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# Evaluate
train_acc = model.score(X_train_scaled, y_train)
test_acc = model.score(X_test_scaled, y_test)
print(f"\n📊 Accuracy:")
print(f"   Training: {train_acc:.3f}")
print(f"   Test: {test_acc:.3f}")

# Save
print("\n💾 Saving model and scaler...")
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print(f"\n✅ Model saved to model.pkl")
print(f"✅ Scaler saved to scaler.pkl")

print("\n" + "="*60)
print("  🎉 READY FOR PREDICTIONS!")
print("="*60)
print("\nRun: python prediction.py")