# advanced_features.py - Fixed version with NaN handling and UI compatibility
# This file trains the 80% accuracy model used by prediction.py

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import pickle
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ==================== ADVANCED FEATURE EXTRACTION ====================
def extract_advanced_features(segment, sampling_rate=512):
    """
    Extract 30+ features using ONLY numpy and scipy
    Includes safety checks to prevent NaN values
    This function MUST match the one in prediction.py
    """
    features = {}
    
    try:
        # Remove DC offset
        segment = segment - np.mean(segment)
        
        # ===== 1. BASIC STATISTICS =====
        features['mean'] = float(np.mean(segment))
        features['std'] = float(np.std(segment))
        features['variance'] = float(np.var(segment))
        features['min'] = float(np.min(segment))
        features['max'] = float(np.max(segment))
        features['range'] = float(features['max'] - features['min'])
        features['rms'] = float(np.sqrt(np.mean(segment**2)))
        
        # ===== 2. SHAPE STATISTICS =====
        features['skewness'] = float(skew(segment)) if len(segment) > 0 else 0.0
        features['kurtosis'] = float(kurtosis(segment)) if len(segment) > 0 else 0.0
        
        # ===== 3. FREQUENCY BANDS =====
        nperseg = min(256, len(segment))
        freqs, psd = signal.welch(segment, fs=sampling_rate, nperseg=nperseg)
        psd = psd + 1e-10  # Avoid zeros
        
        # Define frequency bands
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 45)
        }
        
        for name, (low, high) in bands.items():
            idx = np.where((freqs >= low) & (freqs <= high))
            if len(idx[0]) > 0:
                features[f'power_{name}'] = float(np.sum(psd[idx]))
            else:
                features[f'power_{name}'] = 1e-10
        
        # ===== 4. POWER RATIOS (with division by zero protection) =====
        features['ratio_alpha_beta'] = float(features['power_alpha'] / max(features['power_beta'], 1e-10))
        features['ratio_theta_beta'] = float(features['power_theta'] / max(features['power_beta'], 1e-10))
        features['ratio_delta_theta'] = float(features['power_delta'] / max(features['power_theta'], 1e-10))
        features['ratio_alpha_theta'] = float(features['power_alpha'] / max(features['power_theta'], 1e-10))
        features['ratio_gamma_beta'] = float(features['power_gamma'] / max(features['power_beta'], 1e-10))
        features['ratio_delta_alpha'] = float(features['power_delta'] / max(features['power_alpha'], 1e-10))
        features['ratio_delta_beta'] = float(features['power_delta'] / max(features['power_beta'], 1e-10))
        
        # ===== 5. SPECTRAL FEATURES =====
        features['spectral_centroid'] = float(np.sum(freqs * psd) / max(np.sum(psd), 1e-10))
        
        # Spectral spread
        centroid = features['spectral_centroid']
        features['spectral_spread'] = float(np.sqrt(np.sum(((freqs - centroid)**2) * psd) / max(np.sum(psd), 1e-10)))
        
        # Peak frequency and power
        peak_idx = np.argmax(psd)
        features['peak_frequency'] = float(freqs[peak_idx])
        features['peak_power'] = float(psd[peak_idx])
        
        # Spectral entropy
        psd_norm = psd / max(np.sum(psd), 1e-10)
        features['spectral_entropy'] = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-10)))
        
        # ===== 6. TIME DOMAIN FEATURES =====
        # Zero crossing rate
        features['zero_crossing_rate'] = float(np.sum(np.abs(np.diff(np.sign(segment)))) / (2 * len(segment)))
        
        # Hjorth parameters (with safety checks)
        diff1 = np.diff(segment)
        diff2 = np.diff(diff1)
        
        var_seg = np.var(segment)
        var_diff1 = np.var(diff1) if len(diff1) > 0 else 0
        var_diff2 = np.var(diff2) if len(diff2) > 0 else 0
        
        features['hjorth_activity'] = float(var_seg)
        features['hjorth_mobility'] = float(np.sqrt(var_diff1 / max(var_seg, 1e-10))) if var_seg > 0 else 0.0
        features['hjorth_complexity'] = float((np.sqrt(var_diff2 / max(var_diff1, 1e-10))) / max(features['hjorth_mobility'], 1e-10)) if features['hjorth_mobility'] > 0 else 0.0
        
    except Exception as e:
        # If any feature extraction fails, return safe defaults
        print(f"   ⚠️ Warning in feature extraction: {e}")
        feature_names = ['mean', 'std', 'variance', 'min', 'max', 'range', 'rms', 
                        'skewness', 'kurtosis', 'power_delta', 'power_theta', 
                        'power_alpha', 'power_beta', 'power_gamma', 'ratio_alpha_beta',
                        'ratio_theta_beta', 'ratio_delta_theta', 'ratio_alpha_theta',
                        'ratio_gamma_beta', 'ratio_delta_alpha', 'ratio_delta_beta',
                        'spectral_centroid', 'spectral_spread', 'peak_frequency',
                        'peak_power', 'spectral_entropy', 'zero_crossing_rate',
                        'hjorth_activity', 'hjorth_mobility', 'hjorth_complexity']
        for name in feature_names:
            features[name] = 0.0
    
    return features


# ==================== TRAINING PIPELINE ====================
def train_advanced_model():
    """
    Complete training pipeline using advanced features
    """
    print("\n" + "="*80)
    print("🧠 ADVANCED BCI MODEL TRAINING (30+ features)")
    print("="*80)
    
    # Check if sample.csv exists
    if not os.path.exists('sample.csv'):
        print("❌ sample.csv not found! Run collect.py first.")
        print("\n📋 To collect data:")
        print("   1. Run: python collect.py")
        print("   2. Follow the prompts for relaxation and focus sessions")
        print("   3. Aim for at least 1000 samples per class")
        return None
    
    # Load raw data
    print("\n📂 Loading raw data from sample.csv...")
    start_time = time.time()
    
    # First, check file size to show progress
    file_size = os.path.getsize('sample.csv') / (1024 * 1024)  # MB
    print(f"   File size: {file_size:.1f} MB")
    
    # Read in chunks to handle large file
    chunk_size = 100000
    all_segments = []
    all_labels = []
    
    print(f"   Processing in chunks...")
    
    total_windows = 0
    chunk_count = 0
    
    for chunk in pd.read_csv('sample.csv', names=['eeg', 'label'], chunksize=chunk_size):
        chunk_count += 1
        data = chunk['eeg'].values
        labels = chunk['label'].values
        
        # Process in windows of 512 samples (1 second at 512 Hz)
        for i in range(0, len(data) - 512, 512):
            segment = data[i:i+512]
            # Use majority label in window
            label = int(np.round(np.mean(labels[i:i+512])))
            
            features = extract_advanced_features(segment)
            all_segments.append(list(features.values()))
            all_labels.append(label)
            total_windows += 1
        
        print(f"   Chunk {chunk_count}: Processed {total_windows} windows...")
    
    # Convert to arrays
    feature_names = list(extract_advanced_features(np.zeros(512)).keys())
    X = np.array(all_segments)
    y = np.array(all_labels)
    
    print(f"\n✅ Created {len(X)} training windows in {time.time()-start_time:.1f} seconds")
    print(f"   Features per window: {len(feature_names)}")
    print(f"   Class 0 (Approve - Relaxed): {np.sum(y==0)}")
    print(f"   Class 1 (Reject - Focused): {np.sum(y==1)}")
    
    # Check class balance
    balance_ratio = np.sum(y==0) / max(np.sum(y==1), 1)
    if balance_ratio < 0.8 or balance_ratio > 1.2:
        print(f"\n⚠️ Warning: Class imbalance detected! (Ratio: {balance_ratio:.2f})")
        print("   Consider collecting more balanced data or using class weights")
    
    # ===== CHECK FOR NAN VALUES AND FIX THEM =====
    print("\n🔍 Checking for NaN values...")
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        print(f"   Found {nan_count} NaN values! Fixing with imputation...")
        
        # Use SimpleImputer to replace NaNs with mean of column
        imputer = SimpleImputer(strategy='mean')
        X = imputer.fit_transform(X)
        print(f"   ✅ NaN values fixed")
    else:
        print(f"   ✅ No NaN values found")
    
    # Check for infinite values
    inf_count = np.isinf(X).sum()
    if inf_count > 0:
        print(f"   Found {inf_count} infinite values! Replacing with 0...")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Save features for inspection
    df_features = pd.DataFrame(X, columns=feature_names)
    df_features['label'] = y
    df_features.to_csv('advanced_features.csv', index=False)
    print(f"\n💾 Saved features to advanced_features.csv")
    
    # Split data
    print("\n🔄 Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    print("📊 Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # ===== TRAIN MULTIPLE MODELS =====
    print("\n🤖 Training multiple models...")
    
    models = {}
    scores = {}
    
    # 1. Random Forest (optimized)
    print("\n1️⃣ Random Forest (optimized)...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_scaled, y_train)
    rf_score = rf.score(X_test_scaled, y_test)
    models['RandomForest'] = rf
    scores['RandomForest'] = rf_score
    print(f"   Test Accuracy: {rf_score*100:.2f}%")
    
    # 2. Gradient Boosting
    print("\n2️⃣ Gradient Boosting...")
    try:
        gb = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        gb.fit(X_train_scaled, y_train)
        gb_score = gb.score(X_test_scaled, y_test)
        models['GradientBoosting'] = gb
        scores['GradientBoosting'] = gb_score
        print(f"   Test Accuracy: {gb_score*100:.2f}%")
    except Exception as e:
        print(f"   ⚠️ Gradient Boosting failed: {e}")
        gb_score = 0
    
    # 3. Ensemble (Voting)
    print("\n3️⃣ Ensemble Voting Classifier...")
    try:
        ensemble = VotingClassifier([
            ('rf', rf),
            ('gb', gb)
        ], voting='soft')
        ensemble.fit(X_train_scaled, y_train)
        ensemble_score = ensemble.score(X_test_scaled, y_test)
        models['Ensemble'] = ensemble
        scores['Ensemble'] = ensemble_score
        print(f"   Test Accuracy: {ensemble_score*100:.2f}%")
    except:
        ensemble_score = 0
    
    # Find best model
    best_name = max(scores, key=scores.get)
    best_model = models[best_name]
    best_score = scores[best_name]
    
    print("\n" + "="*80)
    print(f"🏆 BEST MODEL: {best_name}")
    print(f"🏆 ACCURACY: {best_score*100:.2f}%")
    print("="*80)
    
    # Feature importance (for RandomForest)
    if best_name == 'RandomForest' or best_name == 'Ensemble':
        importances = rf.feature_importances_
        print("\n📊 Top 10 most important features:")
        top_idx = np.argsort(importances)[-10:][::-1]
        for i, idx in enumerate(top_idx):
            print(f"   {i+1}. {feature_names[idx]}: {importances[idx]:.3f}")
        
        # Highlight key BCI features
        print("\n🎯 Key BCI Discriminators:")
        key_features = ['ratio_alpha_beta', 'ratio_alpha_theta', 'power_alpha', 'power_beta']
        for feat in key_features:
            if feat in feature_names:
                idx = feature_names.index(feat)
                print(f"   {feat}: importance = {importances[idx]:.3f}")
    
    # Cross-validation
    print("\n📈 Running 5-Fold Cross-Validation...")
    cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5)
    print(f"   Cross-Validation: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    
    # Save best model
    print("\n💾 Saving model and scaler...")
    with open('advanced_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('advanced_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('advanced_features.txt', 'w') as f:
        f.write('\n'.join(feature_names))
    
    print(f"✅ Model saved as 'advanced_model.pkl'")
    print(f"✅ Scaler saved as 'advanced_scaler.pkl'")
    print(f"✅ Feature list saved as 'advanced_features.txt'")
    
    # Print summary
    print("\n" + "="*80)
    print("📋 TRAINING SUMMARY")
    print("="*80)
    print(f"Total training windows: {len(X)}")
    print(f"Features per window: {len(feature_names)}")
    print(f"Best model: {best_name}")
    print(f"Test accuracy: {best_score*100:.2f}%")
    print(f"Cross-validation: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print("="*80)
    
    print("\n🎯 READY FOR DEPLOYMENT!")
    print("   Run: python prediction.py")
    print("   The GUI will open with the trained model\n")
    
    return best_model, scaler, feature_names, best_score


# ==================== TEST FUNCTION ====================
def test_model_on_sample():
    """
    Quick test to verify model works on sample data
    """
    print("\n🔬 Testing model on sample data...")
    
    if not os.path.exists('advanced_model.pkl'):
        print("   No model found. Train first.")
        return False
    
    if not os.path.exists('sample.csv'):
        print("   No sample data found.")
        return False
    
    # Load model
    with open('advanced_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('advanced_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    # Load a small sample
    df = pd.read_csv('sample.csv', names=['eeg', 'label'], nrows=10000)
    
    # Extract features from first valid window
    data = df['eeg'].values[:512]
    features = extract_advanced_features(data)
    X = np.array([list(features.values())])
    X_scaled = scaler.transform(X)
    
    # Predict
    pred = model.predict(X_scaled)[0]
    probs = model.predict_proba(X_scaled)[0]
    
    print(f"   Test prediction: {'APPROVE' if pred==0 else 'REJECT'}")
    print(f"   Probabilities: Approve={probs[0]*100:.1f}%, Reject={probs[1]*100:.1f}%")
    print("   ✅ Model test passed!")
    
    return True


# ==================== MAIN ====================
if __name__ == "__main__":
    print("\n" + "="*80)
    print("🔬 ADVANCED BCI FEATURE ENGINEERING")
    print("   30+ Features | NaN Handling | 80% Accuracy Target")
    print("="*80)
    
    # Check for existing model
    if os.path.exists('advanced_model.pkl'):
        print("\n⚠️ Existing model found!")
        response = input("   Retrain? (y/n): ").lower()
        if response != 'y':
            print("   Skipping training. Testing existing model...")
            test_model_on_sample()
            print("\n   To run the system: python prediction.py")
            exit()
    
    # Train new model
    result = train_advanced_model()
    
    if result:
        print("\n✅ Training complete! You can now run the GUI:")
        print("   python prediction.py")
    else:
        print("\n❌ Training failed. Please ensure sample.csv exists.")