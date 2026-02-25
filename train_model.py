# train_model.py - Fixed version

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Load the training data
print("Loading training data...")
df = pd.read_csv('training_data_ready.csv')

# Print basic stats
print(f"\n📊 Dataset shape: {df.shape}")
print(f"Class 0 (Approve/Relaxed): {(df['label']==0).sum()} samples")
print(f"Class 1 (Reject/Focused): {(df['label']==1).sum()} samples")

# Show alpha/beta ratio statistics per class
print("\n📈 Alpha/Beta Ratio Statistics:")
print("Class 0 (Approve/Relaxed):")
print(f"  Mean: {df[df['label']==0]['alpha_beta_ratio'].mean():.3f}")
print(f"  Std:  {df[df['label']==0]['alpha_beta_ratio'].std():.3f}")
print(f"  Min:  {df[df['label']==0]['alpha_beta_ratio'].min():.3f}")
print(f"  Max:  {df[df['label']==0]['alpha_beta_ratio'].max():.3f}")

print("\nClass 1 (Reject/Focused):")
print(f"  Mean: {df[df['label']==1]['alpha_beta_ratio'].mean():.3f}")
print(f"  Std:  {df[df['label']==1]['alpha_beta_ratio'].std():.3f}")
print(f"  Min:  {df[df['label']==1]['alpha_beta_ratio'].min():.3f}")
print(f"  Max:  {df[df['label']==1]['alpha_beta_ratio'].max():.3f}")

# Feature columns (excluding label)
feature_cols = [col for col in df.columns if col != 'label']
X = df[feature_cols]
y = df['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model with balanced class weights
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight='balanced',  # Handle imbalanced data
    n_jobs=-1
)

print("\n🔄 Training model...")
model.fit(X_train_scaled, y_train)

# Evaluate
train_score = model.score(X_train_scaled, y_train)
test_score = model.score(X_test_scaled, y_test)

print(f"\n✅ Training accuracy: {train_score:.3f}")
print(f"✅ Test accuracy: {test_score:.3f}")

# Feature importance
importances = model.feature_importances_
print("\n📊 Feature Importances:")
for name, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True):
    print(f"  {name}: {imp:.3f}")

# Save model and scaler
print("\n💾 Saving model and scaler...")
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✅ Done! Files saved: model.pkl, scaler.pkl")

# Optional: Show prediction thresholds
print("\n🎯 Confidence thresholds analysis:")
probs = model.predict_proba(X_test_scaled)
print(f"  Mean confidence when correct: {np.max(probs[y_test==0], axis=1).mean():.3f}")
print(f"  Mean confidence when wrong: {np.max(probs[y_test!=0], axis=1).mean():.3f}")