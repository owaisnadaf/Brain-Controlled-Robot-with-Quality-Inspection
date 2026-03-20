# advanced_features.py - Fixed version with NaN handling

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer  # ADD THIS!
import pickle
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ==================== ADVANCED FEATURE EXTRACTION ====================
def extract_advanced_features(segment, sampling_rate=512):
    """
    Extract 20+ features using ONLY numpy and scipy
    Includes safety checks to prevent NaN values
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
        for key in ['mean', 'std', 'variance', 'min', 'max', 'range', 'rms', 
                   'skewness', 'kurtosis', 'power_delta', 'power_theta', 
                   'power_alpha', 'power_beta', 'power_gamma', 'ratio_alpha_beta',
                   'ratio_theta_beta', 'ratio_delta_theta', 'ratio_alpha_theta',
                   'ratio_gamma_beta', 'ratio_delta_alpha', 'ratio_delta_beta',
                   'spectral_centroid', 'spectral_spread', 'peak_frequency',
                   'peak_power', 'spectral_entropy', 'zero_crossing_rate',
                   'hjorth_activity', 'hjorth_mobility', 'hjorth_complexity']:
            features[key] = 0.0
    
    return features


# ==================== TRAINING PIPELINE ====================
def train_advanced_model():
    """
    Complete training pipeline using advanced features
    """
    print("\n" + "="*80)
    print("🧠 ADVANCED BCI MODEL TRAINING (20+ features)")
    print("="*80)
    
    # Check if sample.csv exists
    if not os.path.exists('sample.csv'):
        print("❌ sample.csv not found! Run collect.py first.")
        return None
    
    # Load raw data
    print("\n📂 Loading raw data from sample.csv...")
    start_time = time.time()
    
    # Read in chunks to handle large file
    chunk_size = 100000
    all_segments = []
    all_labels = []
    
    print(f"   Processing 3.5M samples in chunks...")
    
    total_windows = 0
    for chunk in pd.read_csv('sample.csv', names=['eeg', 'label'], chunksize=chunk_size):
        data = chunk['eeg'].values
        labels = chunk['label'].values
        
        # Process in windows
        for i in range(0, len(data) - 512, 512):
            segment = data[i:i+512]
            # Use majority label in window
            label = int(np.round(np.mean(labels[i:i+512])))
            
            features = extract_advanced_features(segment)
            all_segments.append(list(features.values()))
            all_labels.append(label)
            total_windows += 1
        
        print(f"   Processed {total_windows} windows so far...")
    
    # Convert to arrays
    feature_names = list(extract_advanced_features(np.zeros(512)).keys())
    X = np.array(all_segments)
    y = np.array(all_labels)
    
    print(f"\n✅ Created {len(X)} training windows in {time.time()-start_time:.1f} seconds")
    print(f"   Features per window: {len(feature_names)}")
    print(f"   Class 0 (Approve): {np.sum(y==0)}")
    print(f"   Class 1 (Reject): {np.sum(y==1)}")
    
    # ===== CHECK FOR NAN VALUES AND FIX THEM =====
    print("\n🔍 Checking for NaN values...")
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        print(f"   Found {nan_count} NaN values! Fixing with imputation...")
        
        # Use SimpleImputer to replace NaNs with mean of column
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='mean')
        X = imputer.fit_transform(X)
        print(f"   ✅ NaN values fixed")
    else:
        print(f"   ✅ No NaN values found")
    
    # Save features for inspection
    df_features = pd.DataFrame(X, columns=feature_names)
    df_features['label'] = y
    df_features.to_csv('advanced_features.csv', index=False)
    print(f"\n💾 Saved features to advanced_features.csv")
    
    # Split data
    print("\n🔄 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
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
    print(f"   Accuracy: {rf_score*100:.2f}%")
    
    # 2. Gradient Boosting (with extra NaN protection)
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
        print(f"   Accuracy: {gb_score*100:.2f}%")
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
        print(f"   Accuracy: {ensemble_score*100:.2f}%")
    except:
        ensemble_score = 0
    
    # Find best model
    best_name = max(scores, key=scores.get)
    best_model = models[best_name]
    best_score = scores[best_name]
    
    print("\n" + "="*80)
    print(f"🏆 BEST MODEL: {best_name} with {best_score*100:.2f}% accuracy")
    print("="*80)
    
    # Feature importance (for RandomForest)
    if best_name == 'RandomForest' or best_name == 'Ensemble':
        importances = rf.feature_importances_
        print("\n📊 Top 10 most important features:")
        top_idx = np.argsort(importances)[-10:][::-1]
        for i, idx in enumerate(top_idx):
            print(f"   {i+1}. {feature_names[idx]}: {importances[idx]:.3f}")
    
    # Cross-validation
    cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5)
    print(f"\n📈 5-Fold Cross-Validation: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    
    # Save best model
    print("\n💾 Saving best model...")
    with open('advanced_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('advanced_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('advanced_features.txt', 'w') as f:
        f.write('\n'.join(feature_names))
    
    print(f"✅ Model saved as 'advanced_model.pkl'")
    print(f"✅ Scaler saved as 'advanced_scaler.pkl'")
    print(f"✅ Feature list saved as 'advanced_features.txt'")
    
    return best_model, scaler, feature_names, best_score


# ==================== MAIN ====================
if __name__ == "__main__":
    print("\n🔬 ADVANCED BCI FEATURE ENGINEERING")
    print("   With NaN handling and error protection\n")
    
    train_advanced_model()