# test_analyze.py
# Comprehensive testing and analysis tool for BCI Quality Inspection System

import pandas as pd
import numpy as np
import pickle
import os
import datetime
from scipy import signal
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
MODEL_FILE = 'model.pkl'
SCALER_FILE = 'scaler.pkl'
TRAINING_FILE = 'training_data_ready.csv'
LOG_FILE = 'test_results.log'

# ==================== LOGGING ====================
def log(msg, print_msg=True):
    """Log message to file and optionally print"""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_msg = f"[{timestamp}] {msg}"
    
    # Remove any emoji or special characters for file writing
    safe_msg = log_msg.encode('ascii', 'ignore').decode('ascii')
    
    with open(LOG_FILE, 'a', encoding='ascii', errors='ignore') as f:
        f.write(safe_msg + '\n')
    
    if print_msg:
        print(log_msg)

def log_section(title):
    """Log a section header"""
    separator = "=" * 70
    log(separator)
    log(f"  {title}")
    log(separator)

# ==================== DATA ANALYSIS ====================
def analyze_training_data():
    """Deep analysis of training data"""
    log_section("TRAINING DATA ANALYSIS")
    
    if not os.path.exists(TRAINING_FILE):
        log(f"ERROR: {TRAINING_FILE} not found!")
        return None
    
    df = pd.read_csv(TRAINING_FILE)
    
    log(f"File: {TRAINING_FILE}")
    log(f"Total samples: {len(df)}")
    log(f"Features: {len(df.columns) - 1}")
    
    # Class distribution
    class_counts = df['label'].value_counts().sort_index()
    log(f"\nClass Distribution:")
    log(f"   Class 0 (Relaxed/APPROVE): {class_counts.get(0, 0)} samples")
    log(f"   Class 1 (Focused/REJECT): {class_counts.get(1, 0)} samples")
    
    if len(class_counts) == 2:
        ratio = class_counts[0] / class_counts[1] if class_counts[1] > 0 else 0
        log(f"   Balance ratio (0/1): {ratio:.3f}")
        if 0.8 < ratio < 1.2:
            log(f"   STATUS: Dataset is well balanced")
        else:
            log(f"   WARNING: Dataset is imbalanced")
    
    # Feature statistics
    feature_cols = [c for c in df.columns if c != 'label']
    log(f"\nFeature Statistics:")
    log(f"   {'Feature':<20} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
    log(f"   {'-'*70}")
    
    for col in feature_cols:
        mean = df[col].mean()
        std = df[col].std()
        min_val = df[col].min()
        max_val = df[col].max()
        log(f"   {col:<20} {mean:>12.2f} {std:>12.2f} {min_val:>12.2f} {max_val:>12.2f}")
    
    # Check for outliers
    log(f"\nOutlier Detection (values > 3 std from mean):")
    outlier_count = 0
    for col in feature_cols:
        mean = df[col].mean()
        std = df[col].std()
        outliers = df[(df[col] > mean + 3*std) | (df[col] < mean - 3*std)]
        if len(outliers) > 0:
            log(f"   {col}: {len(outliers)} outliers ({len(outliers)/len(df)*100:.1f}%)")
            outlier_count += len(outliers)
    
    # Correlation with label
    log(f"\nFeature Correlation with Label:")
    correlations = {}
    for col in feature_cols:
        corr = df[col].corr(df['label'])
        correlations[col] = corr
        strength = "strong" if abs(corr) > 0.3 else "moderate" if abs(corr) > 0.1 else "weak"
        log(f"   {col}: {corr:+.3f} ({strength})")
    
    # Most important features
    top_features = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
    log(f"\nTop 3 Most Important Features:")
    for feat, corr in top_features:
        log(f"   {feat}: {corr:+.3f}")
    
    return df

# ==================== MODEL ANALYSIS ====================
def analyze_model():
    """Deep analysis of trained model"""
    log_section("MODEL ANALYSIS")
    
    if not os.path.exists(MODEL_FILE):
        log(f"ERROR: {MODEL_FILE} not found!")
        return None, None
    
    if not os.path.exists(SCALER_FILE):
        log(f"ERROR: {SCALER_FILE} not found!")
        return None, None
    
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    
    log(f"Model type: {type(model).__name__}")
    
    # Model parameters
    if hasattr(model, 'n_estimators'):
        log(f"Random Forest parameters:")
        log(f"   Trees: {model.n_estimators}")
        log(f"   Max depth: {model.max_depth}")
        log(f"   Features: {model.n_features_in_}")
    
    elif hasattr(model, 'kernel'):
        log(f"SVM parameters:")
        log(f"   Kernel: {model.kernel}")
        log(f"   C: {model.C}")
        log(f"   Gamma: {model.gamma}")
    
    # Feature importance (for Random Forest)
    if hasattr(model, 'feature_importances_'):
        log(f"\nFeature Importances:")
        feature_cols = ['E_alpha', 'E_beta', 'E_theta', 'E_delta', 
                       'alpha_beta_ratio', 'peak_frequency', 
                       'spectral_centroid', 'spectral_slope']
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        for i, idx in enumerate(indices):
            log(f"   {i+1}. {feature_cols[idx]}: {importances[idx]:.3f}")
    
    # Class weights
    if hasattr(model, 'class_weight'):
        log(f"\nClass weights: {model.class_weight}")
    
    return model, scaler

# ==================== TEST PREDICTIONS ====================
def test_predictions(model, scaler, df):
    """Test model on training data and analyze predictions"""
    log_section("TEST PREDICTIONS ON TRAINING DATA")
    
    feature_cols = [c for c in df.columns if c != 'label']
    X = df[feature_cols].values
    y_true = df['label'].values
    
    # Handle any inf/nan
    X = np.nan_to_num(X, nan=1e-10, posinf=1e-10, neginf=1e-10)
    
    # Scale
    X_scaled = scaler.transform(X)
    
    # Predict
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_scaled)
        y_pred = np.argmax(y_proba, axis=1)
        confidence = np.max(y_proba, axis=1)
    else:
        y_pred = model.predict(X_scaled)
        confidence = np.ones_like(y_pred) * 0.7
    
    # Overall accuracy
    accuracy = np.mean(y_pred == y_true)
    log(f"Overall Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    # Per-class accuracy
    for class_label in [0, 1]:
        mask = y_true == class_label
        if np.sum(mask) > 0:
            class_acc = np.mean(y_pred[mask] == class_label)
            class_name = "Relaxed/APPROVE" if class_label == 0 else "Focused/REJECT"
            log(f"   {class_name}: {class_acc:.3f} ({class_acc*100:.1f}%)")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    log(f"\nConfusion Matrix:")
    log(f"               Predicted")
    log(f"              Approve  Reject")
    log(f"Actual Approve  {cm[0,0]:6d}  {cm[0,1]:6d}")
    log(f"       Reject   {cm[1,0]:6d}  {cm[1,1]:6d}")
    
    # Calculate metrics
    if cm.shape == (2,2):
        tn, fp, fn, tp = cm.ravel()
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        log(f"\nPerformance Metrics:")
        log(f"   Sensitivity (True Positive Rate): {sensitivity:.3f}")
        log(f"   Specificity (True Negative Rate): {specificity:.3f}")
        log(f"   Precision: {precision:.3f}")
        log(f"   F1 Score: {f1:.3f}")
    
    # Confidence analysis
    log(f"\nConfidence Analysis:")
    log(f"   Average confidence: {np.mean(confidence):.3f}")
    log(f"   Min confidence: {np.min(confidence):.3f}")
    log(f"   Max confidence: {np.max(confidence):.3f}")
    
    # Samples with low confidence
    low_conf_mask = confidence < 0.6
    if np.sum(low_conf_mask) > 0:
        log(f"\nLow confidence predictions (<60%): {np.sum(low_conf_mask)} samples")
        
        # Show examples
        low_conf_indices = np.where(low_conf_mask)[0][:5]  # First 5
        log(f"\n   Example low-confidence predictions:")
        for idx in low_conf_indices:
            log(f"   Sample {idx}: True={y_true[idx]}, Pred={y_pred[idx]}, Conf={confidence[idx]:.3f}")
    
    return y_pred, confidence

# ==================== FEATURE VISUALIZATION ====================
def plot_feature_distributions(df):
    """Create visualization plots"""
    try:
        log_section("GENERATING PLOTS")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        feature_cols = [c for c in df.columns if c != 'label']
        
        # Plot 1: Alpha/Beta Ratio distribution
        ax = axes[0, 0]
        for label in [0, 1]:
            data = df[df['label'] == label]['alpha_beta_ratio']
            ax.hist(data, bins=50, alpha=0.5, label=f'Class {label}', density=True)
        ax.set_xlabel('Alpha/Beta Ratio')
        ax.set_ylabel('Density')
        ax.set_title('Alpha/Beta Ratio Distribution by Class')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: E_alpha distribution
        ax = axes[0, 1]
        for label in [0, 1]:
            data = df[df['label'] == label]['E_alpha']
            ax.hist(data, bins=50, alpha=0.5, label=f'Class {label}', density=True)
        ax.set_xlabel('E_alpha')
        ax.set_ylabel('Density')
        ax.set_title('Alpha Power Distribution by Class')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: E_beta distribution
        ax = axes[1, 0]
        for label in [0, 1]:
            data = df[df['label'] == label]['E_beta']
            ax.hist(data, bins=50, alpha=0.5, label=f'Class {label}', density=True)
        ax.set_xlabel('E_beta')
        ax.set_ylabel('Density')
        ax.set_title('Beta Power Distribution by Class')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Correlation heatmap
        ax = axes[1, 1]
        corr_matrix = df[feature_cols + ['label']].corr()
        im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_matrix.columns)))
        ax.set_yticks(range(len(corr_matrix.columns)))
        ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
        ax.set_yticklabels(corr_matrix.columns)
        ax.set_title('Feature Correlations')
        plt.colorbar(im, ax=ax)
        
        plt.tight_layout()
        plt.savefig('feature_analysis.png', dpi=150)
        log(f"Plot saved to 'feature_analysis.png'")
        
    except Exception as e:
        log(f"Could not create plots: {e}")

# ==================== MAIN ====================
def main():
    """Main analysis function"""
    log_section("BCI SYSTEM COMPREHENSIVE TEST & ANALYSIS")
    log(f"Started at: {datetime.datetime.now()}")
    log(f"Working directory: {os.getcwd()}")
    
    # Clear previous log
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    
    # Step 1: Analyze training data
    df = analyze_training_data()
    
    # Step 2: Analyze model
    model, scaler = analyze_model()
    
    # Step 3: Test predictions
    if df is not None and model is not None and scaler is not None:
        y_pred, confidence = test_predictions(model, scaler, df)
        
        # Step 4: Create visualizations
        plot_feature_distributions(df)
        
        # Step 5: Recommendations
        log_section("RECOMMENDATIONS")
        
        # Check class balance
        class_counts = df['label'].value_counts()
        if len(class_counts) == 2:
            if abs(class_counts[0] - class_counts[1]) > 500:
                log("WARNING: Dataset is imbalanced. Consider collecting more data for the minority class.")
        
        # Check model accuracy
        y_true = df['label'].values
        feature_cols = [c for c in df.columns if c != 'label']
        X = df[feature_cols].values
        X = np.nan_to_num(X, nan=1e-10, posinf=1e-10, neginf=1e-10)
        X_scaled = scaler.transform(X)
        
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_scaled)
            y_pred = np.argmax(y_proba, axis=1)
        else:
            y_pred = model.predict(X_scaled)
        
        accuracy = np.mean(y_pred == y_true)
        
        if accuracy < 0.7:
            log("WARNING: Model accuracy is low (<70%). Consider:")
            log("   - Collecting more training data")
            log("   - Adjusting model parameters")
            log("   - Trying different features")
        elif accuracy > 0.9:
            log("STATUS: Model accuracy is excellent!")
        else:
            log("STATUS: Model accuracy is good.")
        
        # Check if model is biased
        pred_class0 = np.sum(y_pred == 0)
        pred_class1 = np.sum(y_pred == 1)
        log(f"\nPrediction Distribution on Training Data:")
        log(f"   Predicted Class 0: {pred_class0} ({pred_class0/len(y_pred)*100:.1f}%)")
        log(f"   Predicted Class 1: {pred_class1} ({pred_class1/len(y_pred)*100:.1f}%)")
        
        if abs(pred_class0 - pred_class1) > len(y_pred) * 0.3:
            log("WARNING: Model shows prediction bias!")
        
        # Alpha/Beta ratio insight
        ratio_class0 = df[df['label']==0]['alpha_beta_ratio'].mean()
        ratio_class1 = df[df['label']==1]['alpha_beta_ratio'].mean()
        log(f"\nAlpha/Beta Ratio Insight:")
        log(f"   Average for Relaxed: {ratio_class0:.3f}")
        log(f"   Average for Focused: {ratio_class1:.3f}")
        log(f"   Difference: {abs(ratio_class0 - ratio_class1):.3f}")
        
        if ratio_class0 > ratio_class1:
            log(f"   STATUS: Relaxed state has HIGHER alpha/beta ratio (expected)")
        else:
            log(f"   WARNING: Unexpected pattern: Relaxed state has LOWER alpha/beta ratio")
    
    log_section("ANALYSIS COMPLETE")
    log(f"Full log saved to: {LOG_FILE}")
    log(f"Run 'type {LOG_FILE}' to view full results")

if __name__ == "__main__":
    main()