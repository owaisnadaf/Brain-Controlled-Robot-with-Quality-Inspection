# advanced_bci_test.py
# Advanced BCI Testing Suite with Multiple Modes and Analysis Features

import serial
import numpy as np
from scipy import signal
import pandas as pd
import time
import pickle
import re
import datetime
import os
import random
from collections import deque
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

# ==================== CONFIGURATION ====================
COM_PORT = 'COM3'
BAUD_RATE = 115200
SAMPLING_RATE = 512
BUFFER_SIZE = 512  # 1 second of data
PREDICTION_COOLDOWN = 2.0
CONFIDENCE_THRESHOLD = 0.60
EPSILON = 1e-10

# Files
MODEL_FILE = 'model.pkl'
SCALER_FILE = 'scaler.pkl'
RESULTS_DIR = 'test_results'

# Create results directory if it doesn't exist
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# ==================== TEST CONFIGURATION ====================
TEST_MODES = {
    '1': {'name': 'RELAXED ONLY', 'desc': 'Test only relaxed state (should get APPROVE)'},
    '2': {'name': 'FOCUSED ONLY', 'desc': 'Test only focused state (should get REJECT)'},
    '3': {'name': 'ALTERNATING', 'desc': 'Alternate between relaxed and focused'},
    '4': {'name': 'RANDOMIZED', 'desc': 'Random sequence of states'},
    '5': {'name': 'STRESS TEST', 'desc': 'Long duration test with mixed states'},
    '6': {'name': 'REAL-TIME MONITOR', 'desc': 'Continuous monitoring with live feedback'}
}

# ==================== LOGGING ====================
def log(msg):
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] {msg}")

def log_section(title):
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")

# ==================== SIGNAL PROCESSING ====================
def setup_filters(sampling_rate):
    try:
        b_notch, a_notch = signal.iirnotch(50.0, 30.0, sampling_rate)
        nyquist = sampling_rate / 2
        b_bandpass, a_bandpass = signal.butter(4, [0.5/nyquist, 40/nyquist], btype='band')
        return b_notch, a_notch, b_bandpass, a_bandpass
    except:
        return [1.0], [1.0], [1.0], [1.0]

def process_eeg_data(data, b_notch, a_notch, b_bandpass, a_bandpass):
    try:
        data = signal.filtfilt(b_notch, a_notch, data)
        data = signal.filtfilt(b_bandpass, a_bandpass, data)
        return data
    except:
        return data

def extract_features(segment, sampling_rate):
    try:
        segment = segment - np.mean(segment)
        nperseg = min(256, len(segment))
        f, psd = signal.welch(segment, fs=sampling_rate, nperseg=nperseg)
        psd = psd + EPSILON
        
        bands = {
            'alpha': (8, 13),
            'beta': (13, 30),
            'theta': (4, 8),
            'delta': (0.5, 4)
        }
        
        features = {}
        for band_name, (low, high) in bands.items():
            idx = np.where((f >= low) & (f <= high))
            features[f'E_{band_name}'] = np.sum(psd[idx]) if len(idx[0]) > 0 else EPSILON
        
        features['alpha_beta_ratio'] = features['E_alpha'] / max(features['E_beta'], EPSILON)
        features['peak_frequency'] = f[np.argmax(psd)]
        features['spectral_centroid'] = np.sum(f * psd) / np.sum(psd)
        
        try:
            valid_idx = (f >= 4) & (f <= 30) & (psd > EPSILON)
            if np.sum(valid_idx) > 2:
                log_f = np.log(f[valid_idx])
                log_psd = np.log(psd[valid_idx])
                features['spectral_slope'] = np.polyfit(log_f, log_psd, 1)[0]
            else:
                features['spectral_slope'] = -10.0
        except:
            features['spectral_slope'] = -10.0
        
        return features
    except Exception as e:
        log(f"Feature extraction error: {e}")
        return None

# ==================== SERIAL COMMUNICATION ====================
def clean_serial_data(raw_data):
    if not raw_data:
        return None
    skip_tags = ['RACK:', 'READY', 'ARDUINO', 'MODE:', 'STATUS', 'APPROVED', 
                 'REJECTED', 'MOTOR', 'BUSY', 'EMERGENCY', 'COUNT', '===', 
                 'STOPPED', 'RACK_STATE', 'BOOT', 'CMD']
    if any(tag in raw_data for tag in skip_tags):
        return None
    cleaned = re.sub(r'[^\d\.\-]', '', raw_data)
    if cleaned and cleaned.replace('.', '').replace('-', '').isdigit():
        try:
            val = float(cleaned)
            if 0 <= val <= 1023:
                return cleaned
        except:
            pass
    return None

def initialize_serial(com_port, baud_rate):
    log(f"Connecting to Arduino on {com_port}...")
    try:
        ser = serial.Serial(com_port, baud_rate, timeout=1)
        log(f"  ✅ Connected")
        ser.setDTR(False)
        time.sleep(1)
        ser.flushInput()
        ser.setDTR(True)
        time.sleep(2)
        return ser
    except Exception as e:
        log(f"  ❌ Failed: {e}")
        return None

def send_command(ser, command):
    log(f"📤 Sending: {command}")
    ser.write(f"{command}\n".encode())
    ser.flush()

# ==================== BASELINE COLLECTION ====================
def collect_baseline(ser, b_notch, a_notch, b_bandpass, a_bandpass, duration=5):
    """Collect baseline relaxed data"""
    log_section("📊 COLLECTING BASELINE (Relaxed State)")
    print("\n🧘 Relax completely for the next few seconds...")
    print("   • Close your eyes")
    print("   • Breathe slowly")
    print("   • Clear your mind")
    
    buffer = deque(maxlen=BUFFER_SIZE)
    baseline_features = []
    
    for i in range(duration, 0, -1):
        print(f"   ⏳ Starting in {i}...")
        time.sleep(1)
    
    log("▶ Recording baseline NOW!")
    start_time = time.time()
    
    while time.time() - start_time < duration:
        try:
            raw_bytes = ser.readline()
            if raw_bytes:
                raw_data = raw_bytes.decode('latin-1').strip()
                cleaned = clean_serial_data(raw_data)
                if cleaned:
                    buffer.append(float(cleaned))
                    
                    if len(buffer) == BUFFER_SIZE:
                        buffer_array = np.array(buffer)
                        processed = process_eeg_data(buffer_array, b_notch, a_notch, 
                                                    b_bandpass, a_bandpass)
                        features = extract_features(processed, SAMPLING_RATE)
                        if features:
                            baseline_features.append(features)
                        buffer.clear()
        except:
            pass
    
    if baseline_features:
        baseline = {
            'E_alpha': np.mean([f['E_alpha'] for f in baseline_features]),
            'E_beta': np.mean([f['E_beta'] for f in baseline_features]),
            'alpha_beta_ratio': np.mean([f['alpha_beta_ratio'] for f in baseline_features]),
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        log(f"\n✅ Baseline collected:")
        log(f"   Alpha/Beta Ratio: {baseline['alpha_beta_ratio']:.3f}")
        log(f"   E_alpha: {baseline['E_alpha']:.1f}")
        log(f"   E_beta: {baseline['E_beta']:.1f}")
        
        # Save baseline
        baseline_df = pd.DataFrame([baseline])
        baseline_df.to_csv(f"{RESULTS_DIR}/baseline.csv", index=False)
        
        return baseline
    else:
        log("❌ Baseline collection failed")
        return None

# ==================== SINGLE TEST ====================
def run_single_test(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass, 
                   expected_state, test_num, test_mode, duration=3):
    """Run a single test and return results"""
    
    buffer = deque(maxlen=BUFFER_SIZE)
    
    # Visual indicator
    if expected_state == 'RELAXED':
        print(f"\n   🧘 Test {test_num}: RELAX (should get APPROVE)")
    else:
        print(f"\n   🔥 Test {test_num}: FOCUS (should get REJECT)")
    
    # Countdown
    for i in range(3, 0, -1):
        print(f"      ⏳ {i}...")
        time.sleep(1)
    
    log(f"   ▶ Recording NOW!")
    start_time = time.time()
    
    while time.time() - start_time < duration:
        try:
            raw_bytes = ser.readline()
            if raw_bytes:
                raw_data = raw_bytes.decode('latin-1').strip()
                cleaned = clean_serial_data(raw_data)
                if cleaned:
                    buffer.append(float(cleaned))
        except:
            pass
    
    # Process the collected buffer
    if len(buffer) == BUFFER_SIZE:
        buffer_array = np.array(buffer)
        processed = process_eeg_data(buffer_array, b_notch, a_notch, b_bandpass, a_bandpass)
        features = extract_features(processed, SAMPLING_RATE)
        
        if features:
            # Prepare features for prediction
            feature_order = ['E_alpha', 'E_beta', 'E_theta', 'E_delta',
                           'alpha_beta_ratio', 'peak_frequency',
                           'spectral_centroid', 'spectral_slope']
            X = np.array([[features[f] for f in feature_order]])
            X_scaled = scaler.transform(X)
            
            # Get prediction
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(X_scaled)[0]
                pred = np.argmax(probs)
                confidence = max(probs)
            else:
                pred = model.predict(X_scaled)[0]
                confidence = 0.7
            
            result = {
                'test_num': test_num,
                'test_mode': test_mode,
                'expected': expected_state,
                'expected_label': 0 if expected_state == 'RELAXED' else 1,
                'predicted': 'RELAXED' if pred == 0 else 'FOCUSED',
                'predicted_label': pred,
                'confidence': confidence,
                'correct': (expected_state == 'RELAXED' and pred == 0) or 
                          (expected_state == 'FOCUSED' and pred == 1),
                'alpha_beta_ratio': features['alpha_beta_ratio'],
                'E_alpha': features['E_alpha'],
                'E_beta': features['E_beta'],
                'E_theta': features['E_theta'],
                'E_delta': features['E_delta'],
                'peak_frequency': features['peak_frequency'],
                'spectral_centroid': features['spectral_centroid'],
                'spectral_slope': features['spectral_slope'],
                'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            # Display result
            status = "✅ CORRECT" if result['correct'] else "❌ INCORRECT"
            color = '\033[92m' if result['correct'] else '\033[91m'
            reset = '\033[0m'
            print(f"      {color}{status}{reset}")
            print(f"      Predicted: {result['predicted']} (confidence: {result['confidence']:.1%})")
            print(f"      Alpha/Beta Ratio: {result['alpha_beta_ratio']:.3f}")
            
            return result, features
    
    return None, None

# ==================== TEST MODES ====================
def test_mode_relaxed_only(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass, cycles=10):
    """Test only relaxed state"""
    log_section("🧘 TEST MODE: RELAXED ONLY")
    print("\n📋 You will ONLY be tested on RELAXED state")
    print("   • Each test: 3 seconds")
    print(f"   • Total tests: {cycles}")
    
    results = []
    for i in range(cycles):
        result, _ = run_single_test(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass,
                                   'RELAXED', i+1, 'RELAXED_ONLY')
        if result:
            results.append(result)
        
        if i < cycles - 1:
            print(f"\n   ⏳ Cooldown: ", end="")
            for j in range(int(PREDICTION_COOLDOWN), 0, -1):
                print(f"{j} ", end="", flush=True)
                time.sleep(1)
            print(" Ready!")
    
    return results

def test_mode_focused_only(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass, cycles=10):
    """Test only focused state"""
    log_section("🔥 TEST MODE: FOCUSED ONLY")
    print("\n📋 You will ONLY be tested on FOCUSED state")
    print("   • Each test: 3 seconds")
    print(f"   • Total tests: {cycles}")
    
    results = []
    for i in range(cycles):
        result, _ = run_single_test(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass,
                                   'FOCUSED', i+1, 'FOCUSED_ONLY')
        if result:
            results.append(result)
        
        if i < cycles - 1:
            print(f"\n   ⏳ Cooldown: ", end="")
            for j in range(int(PREDICTION_COOLDOWN), 0, -1):
                print(f"{j} ", end="", flush=True)
                time.sleep(1)
            print(" Ready!")
    
    return results

def test_mode_alternating(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass, cycles=10):
    """Alternate between relaxed and focused"""
    log_section("🔄 TEST MODE: ALTERNATING")
    print("\n📋 You will alternate between RELAXED and FOCUSED")
    print("   • Pattern: Relaxed → Focused → Relaxed → Focused...")
    print(f"   • Total tests: {cycles*2}")
    
    results = []
    test_num = 1
    
    for i in range(cycles):
        # Relaxed test
        result_r, _ = run_single_test(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass,
                                     'RELAXED', test_num, 'ALTERNATING')
        if result_r:
            results.append(result_r)
            test_num += 1
        
        print(f"\n   ⏳ Switch to FOCUSED in: ", end="")
        for j in range(3, 0, -1):
            print(f"{j} ", end="", flush=True)
            time.sleep(1)
        print(" NOW!")
        
        # Focused test
        result_f, _ = run_single_test(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass,
                                     'FOCUSED', test_num, 'ALTERNATING')
        if result_f:
            results.append(result_f)
            test_num += 1
        
        if i < cycles - 1:
            print(f"\n   ⏳ Next cycle in: ", end="")
            for j in range(PREDICTION_COOLDOWN, 0, -1):
                print(f"{j} ", end="", flush=True)
                time.sleep(1)
            print(" Ready!")
    
    return results

def test_mode_randomized(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass, total_tests=20):
    """Random sequence of states"""
    log_section("🎲 TEST MODE: RANDOMIZED")
    print("\n📋 You will be tested on RANDOM states")
    print("   • Follow the instructions for each test")
    print(f"   • Total tests: {total_tests}")
    
    # Generate random sequence
    sequence = []
    for _ in range(total_tests):
        sequence.append(random.choice(['RELAXED', 'FOCUSED']))
    
    results = []
    for i, state in enumerate(sequence):
        result, _ = run_single_test(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass,
                                   state, i+1, 'RANDOMIZED')
        if result:
            results.append(result)
        
        if i < total_tests - 1:
            print(f"\n   ⏳ Next test in: ", end="")
            for j in range(int(PREDICTION_COOLDOWN), 0, -1):
                print(f"{j} ", end="", flush=True)
                time.sleep(1)
            print(" Ready!")
    
    return results

def test_mode_stress(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass, duration=60):
    """Long duration stress test"""
    log_section("💪 TEST MODE: STRESS TEST")
    print(f"\n📋 Continuous testing for {duration} seconds")
    print("   • Try to maintain consistent states")
    print("   • Results will be recorded every 3 seconds")
    
    results = []
    start_time = time.time()
    test_num = 1
    
    print("\n📋 Follow these instructions:")
    print("   0-15s: RELAX")
    print("   15-30s: FOCUS")
    print("   30-45s: RELAX")
    print("   45-60s: FOCUS")
    
    while time.time() - start_time < duration:
        elapsed = time.time() - start_time
        
        # Determine expected state based on time
        if elapsed < 15:
            expected = 'RELAXED'
        elif elapsed < 30:
            expected = 'FOCUSED'
        elif elapsed < 45:
            expected = 'RELAXED'
        else:
            expected = 'FOCUSED'
        
        result, _ = run_single_test(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass,
                                   expected, test_num, 'STRESS_TEST', duration=3)
        if result:
            results.append(result)
            test_num += 1
        
        # Check if we're done
        if time.time() - start_time >= duration:
            break
        
        # Small cooldown between tests
        time.sleep(1)
    
    return results

def test_mode_realtime_monitor(ser, model, scaler, b_notch, a_notch, b_bandpass, a_bandpass, duration=30):
    """Real-time continuous monitoring"""
    log_section("📈 TEST MODE: REAL-TIME MONITOR")
    print(f"\n📋 Continuous monitoring for {duration} seconds")
    print("   • Watch your state change in real-time")
    print("   • Try switching between relaxed and focused")
    
    buffer = deque(maxlen=BUFFER_SIZE)
    results = []
    predictions = []
    timestamps = []
    
    print("\n📊 Live Monitoring (press Ctrl+C to stop early):")
    print("   " + "-" * 50)
    
    start_time = time.time()
    last_prediction_time = 0
    
    try:
        while time.time() - start_time < duration:
            raw_bytes = ser.readline()
            if raw_bytes:
                raw_data = raw_bytes.decode('latin-1').strip()
                cleaned = clean_serial_data(raw_data)
                if cleaned:
                    buffer.append(float(cleaned))
                    
                    # Predict every 3 seconds
                    current_time = time.time()
                    if len(buffer) == BUFFER_SIZE and current_time - last_prediction_time >= 3:
                        buffer_array = np.array(buffer)
                        processed = process_eeg_data(buffer_array, b_notch, a_notch, 
                                                    b_bandpass, a_bandpass)
                        features = extract_features(processed, SAMPLING_RATE)
                        
                        if features:
                            feature_order = ['E_alpha', 'E_beta', 'E_theta', 'E_delta',
                                           'alpha_beta_ratio', 'peak_frequency',
                                           'spectral_centroid', 'spectral_slope']
                            X = np.array([[features[f] for f in feature_order]])
                            X_scaled = scaler.transform(X)
                            
                            if hasattr(model, 'predict_proba'):
                                probs = model.predict_proba(X_scaled)[0]
                                pred = np.argmax(probs)
                                confidence = max(probs)
                            else:
                                pred = model.predict(X_scaled)[0]
                                confidence = 0.7
                            
                            state = 'RELAXED' if pred == 0 else 'FOCUSED'
                            emoji = '🧘' if pred == 0 else '🔥'
                            
                            # Store result
                            predictions.append({
                                'timestamp': time.time() - start_time,
                                'state': state,
                                'confidence': confidence,
                                'alpha_beta_ratio': features['alpha_beta_ratio']
                            })
                            
                            # Display
                            bar_length = int(confidence * 30)
                            bar = '█' * bar_length + '░' * (30 - bar_length)
                            print(f"   {emoji} {state:<8} [{bar}] {confidence:.1%}  "
                                  f"Ratio: {features['alpha_beta_ratio']:.2f}")
                            
                            last_prediction_time = current_time
                        
                        buffer.clear()
        
    except KeyboardInterrupt:
        print("\n   Monitoring stopped by user")
    
    # Save monitoring results
    if predictions:
        df = pd.DataFrame(predictions)
        df.to_csv(f"{RESULTS_DIR}/realtime_monitor.csv", index=False)
    
    return predictions

# ==================== ADVANCED ANALYSIS ====================
def advanced_analysis(results, baseline):
    """Perform advanced analysis on test results"""
    
    log_section("📊 ADVANCED ANALYSIS")
    
    if not results:
        log("No results to analyze")
        return
    
    df = pd.DataFrame(results)
    
    # Save raw results
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    df.to_csv(f"{RESULTS_DIR}/test_results_{timestamp}.csv", index=False)
    
    # Overall statistics
    total_tests = len(df)
    correct = df['correct'].sum()
    accuracy = correct / total_tests * 100
    
    print(f"\n{'='*80}")
    print(f"  TEST SUMMARY")
    print(f"{'='*80}")
    print(f"\nTotal Tests: {total_tests}")
    print(f"Correct Predictions: {correct}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    
    # Per-mode statistics
    if 'test_mode' in df.columns:
        print(f"\n{'─'*80}")
        print(f"PER-MODE PERFORMANCE:")
        print(f"{'─'*80}")
        
        for mode in df['test_mode'].unique():
            mode_df = df[df['test_mode'] == mode]
            mode_correct = mode_df['correct'].sum()
            mode_acc = mode_correct / len(mode_df) * 100
            print(f"\n{mode}:")
            print(f"   Tests: {len(mode_df)}")
            print(f"   Accuracy: {mode_acc:.1f}%")
            print(f"   Avg Confidence: {mode_df['confidence'].mean():.1%}")
    
    # Per-state statistics
    print(f"\n{'─'*80}")
    print(f"PER-STATE PERFORMANCE:")
    print(f"{'─'*80}")
    
    for state in ['RELAXED', 'FOCUSED']:
        state_df = df[df['expected'] == state]
        if len(state_df) > 0:
            state_correct = state_df['correct'].sum()
            state_acc = state_correct / len(state_df) * 100
            print(f"\n{state}:")
            print(f"   Tests: {len(state_df)}")
            print(f"   Correct: {state_correct}")
            print(f"   Accuracy: {state_acc:.1f}%")
            print(f"   Avg Confidence: {state_df['confidence'].mean():.1%}")
            print(f"   Avg Alpha/Beta Ratio: {state_df['alpha_beta_ratio'].mean():.3f}")
    
    # Confusion Matrix
    print(f"\n{'─'*80}")
    print(f"CONFUSION MATRIX:")
    print(f"{'─'*80}")
    
    # Create confusion matrix
    relaxed_correct = len(df[(df['expected'] == 'RELAXED') & (df['predicted'] == 'RELAXED')])
    relaxed_as_focused = len(df[(df['expected'] == 'RELAXED') & (df['predicted'] == 'FOCUSED')])
    focused_correct = len(df[(df['expected'] == 'FOCUSED') & (df['predicted'] == 'FOCUSED')])
    focused_as_relaxed = len(df[(df['expected'] == 'FOCUSED') & (df['predicted'] == 'RELAXED')])
    
    print(f"\n{'':25} Predicted")
    print(f"{'':25} RELAXED     FOCUSED")
    print(f"{'─'*55}")
    print(f"{'Actual RELAXED':25} {relaxed_correct:6d}      {relaxed_as_focused:6d}")
    print(f"{'Actual FOCUSED':25} {focused_as_relaxed:6d}      {focused_correct:6d}")
    
    # Calculate metrics
    sensitivity = focused_correct / (focused_correct + focused_as_relaxed) if (focused_correct + focused_as_relaxed) > 0 else 0
    specificity = relaxed_correct / (relaxed_correct + relaxed_as_focused) if (relaxed_correct + relaxed_as_focused) > 0 else 0
    precision = focused_correct / (focused_correct + relaxed_as_focused) if (focused_correct + relaxed_as_focused) > 0 else 0
    
    print(f"\n{'─'*80}")
    print(f"PERFORMANCE METRICS:")
    print(f"{'─'*80}")
    print(f"\nSensitivity (True Positive Rate): {sensitivity:.3f}")
    print(f"Specificity (True Negative Rate): {specificity:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"F1 Score: {2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0:.3f}")
    
    # Comparison with baseline
    print(f"\n{'─'*80}")
    print(f"BASELINE COMPARISON:")
    print(f"{'─'*80}")
    print(f"\nBaseline Alpha/Beta Ratio: {baseline['alpha_beta_ratio']:.3f}")
    
    relaxed_avg = df[df['expected'] == 'RELAXED']['alpha_beta_ratio'].mean()
    focused_avg = df[df['expected'] == 'FOCUSED']['alpha_beta_ratio'].mean()
    
    print(f"Relaxed Avg Ratio: {relaxed_avg:.3f} " + 
          f"({'⬆️ HIGHER' if relaxed_avg > baseline['alpha_beta_ratio'] else '⬇️ LOWER'})")
    print(f"Focused Avg Ratio: {focused_avg:.3f} " +
          f"({'⬆️ HIGHER' if focused_avg > baseline['alpha_beta_ratio'] else '⬇️ LOWER'})")
    print(f"Separation: {abs(relaxed_avg - focused_avg):.3f}")
    
    return df

# ==================== ADVANCED PLOTTING ====================
def advanced_plotting(df, baseline):
    """Create advanced visualization of results"""
    try:
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 3, figure=fig)
        
        # Plot 1: Alpha/Beta Ratio Distribution
        ax1 = fig.add_subplot(gs[0, 0])
        for state, color in zip(['RELAXED', 'FOCUSED'], ['green', 'red']):
            data = df[df['expected'] == state]['alpha_beta_ratio']
            ax1.hist(data, bins=20, alpha=0.6, label=state, color=color, density=True)
        ax1.axvline(baseline['alpha_beta_ratio'], color='blue', linestyle='--', 
                   label=f'Baseline: {baseline["alpha_beta_ratio"]:.2f}', linewidth=2)
        ax1.set_xlabel('Alpha/Beta Ratio')
        ax1.set_ylabel('Density')
        ax1.set_title('Alpha/Beta Ratio Distribution by State')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Confidence Distribution
        ax2 = fig.add_subplot(gs[0, 1])
        for state, color in zip(['RELAXED', 'FOCUSED'], ['green', 'red']):
            data = df[df['expected'] == state]['confidence']
            ax2.hist(data, bins=20, alpha=0.6, label=state, color=color, density=True)
        ax2.axvline(x=0.6, color='orange', linestyle='--', label='Threshold (60%)')
        ax2.set_xlabel('Confidence')
        ax2.set_ylabel('Density')
        ax2.set_title('Confidence Distribution by State')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Test Timeline
        ax3 = fig.add_subplot(gs[0, 2])
        df_sorted = df.sort_values('test_num')
        colors = ['green' if c else 'red' for c in df_sorted['correct']]
        ax3.scatter(df_sorted['test_num'], df_sorted['confidence'], 
                   c=colors, alpha=0.7, s=100)
        ax3.axhline(y=0.6, color='orange', linestyle='--', label='Threshold')
        ax3.set_xlabel('Test Number')
        ax3.set_ylabel('Confidence')
        ax3.set_title('Test Performance Timeline')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Feature Correlation Heatmap
        ax4 = fig.add_subplot(gs[1, :2])
        feature_cols = ['E_alpha', 'E_beta', 'E_theta', 'E_delta', 
                       'alpha_beta_ratio', 'peak_frequency', 
                       'spectral_centroid', 'spectral_slope', 'predicted_label']
        corr_matrix = df[feature_cols].corr()
        im = ax4.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
        ax4.set_xticks(range(len(corr_matrix.columns)))
        ax4.set_yticks(range(len(corr_matrix.columns)))
        ax4.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
        ax4.set_yticklabels(corr_matrix.columns)
        ax4.set_title('Feature Correlation Matrix')
        plt.colorbar(im, ax=ax4)
        
        # Plot 5: Confusion Matrix Heatmap
        ax5 = fig.add_subplot(gs[1, 2])
        cm = np.array([[len(df[(df['expected']=='RELAXED') & (df['predicted']=='RELAXED')]),
                        len(df[(df['expected']=='RELAXED') & (df['predicted']=='FOCUSED')])],
                       [len(df[(df['expected']=='FOCUSED') & (df['predicted']=='RELAXED')]),
                        len(df[(df['expected']=='FOCUSED') & (df['predicted']=='FOCUSED')])]])
        
        im2 = ax5.imshow(cm, cmap='YlOrRd', aspect='auto')
        ax5.set_xticks([0, 1])
        ax5.set_yticks([0, 1])
        ax5.set_xticklabels(['RELAXED', 'FOCUSED'])
        ax5.set_yticklabels(['RELAXED', 'FOCUSED'])
        ax5.set_xlabel('Predicted')
        ax5.set_ylabel('Actual')
        ax5.set_title('Confusion Matrix')
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax5.text(j, i, cm[i, j],
                              ha="center", va="center", color="black", fontweight='bold')
        plt.colorbar(im2, ax=ax5)
        
        # Plot 6: Performance Metrics Bar Chart
        ax6 = fig.add_subplot(gs[2, :])
        
        # Calculate metrics
        relaxed_acc = df[df['expected'] == 'RELAXED']['correct'].mean() * 100
        focused_acc = df[df['expected'] == 'FOCUSED']['correct'].mean() * 100
        overall_acc = df['correct'].mean() * 100
        
        metrics = ['Relaxed Accuracy', 'Focused Accuracy', 'Overall Accuracy']
        values = [relaxed_acc, focused_acc, overall_acc]
        colors_metrics = ['green', 'red', 'blue']
        
        bars = ax6.bar(metrics, values, color=colors_metrics, alpha=0.7)
        ax6.set_ylabel('Accuracy (%)')
        ax6.set_title('Performance Metrics')
        ax6.set_ylim([0, 100])
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        ax6.axhline(y=80, color='green', linestyle='--', alpha=0.5, label='Excellent (80%)')
        ax6.axhline(y=60, color='orange', linestyle='--', alpha=0.5, label='Good (60%)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(f"{RESULTS_DIR}/advanced_analysis_{timestamp}.png", dpi=150, bbox_inches='tight')
        log(f"✅ Advanced analysis plot saved")
        
    except Exception as e:
        log(f"Could not create plots: {e}")

# ==================== MENU SYSTEM ====================
def show_menu():
    """Display test mode menu"""
    print("\n" + "="*80)
    print("  🧠 BCI TESTING SUITE - MAIN MENU")
    print("="*80)
    print("\nAvailable Test Modes:")
    print("-" * 40)
    
    for key, mode in TEST_MODES.items():
        print(f"  {key}. {mode['name']:<20} - {mode['desc']}")
    
    print("-" * 40)
    print("  0. Exit")
    print("-" * 40)

def get_test_config():
    """Get test configuration from user"""
    print("\n📋 Test Configuration:")
    print("-" * 40)
    
    cycles = input("Number of test cycles (default 5): ").strip()
    cycles = int(cycles) if cycles else 5
    
    duration = input("Test duration per state in seconds (default 3): ").strip()
    duration = int(duration) if duration else 3
    
    cooldown = input("Cooldown between tests in seconds (default 2): ").strip()
    cooldown = float(cooldown) if cooldown else 2.0
    
    return cycles, duration, cooldown

# ==================== MAIN ====================
def main():
    log_section("🧠 ADVANCED BCI TESTING SUITE")
    print("\nThis advanced testing suite offers multiple test modes:")
    print("   • Systematic testing with different protocols")
    print("   • Real-time monitoring")
    print("   • Advanced analytics and visualization")
    print("   • Comprehensive result logging")
    
    # Load model and scaler
    if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
        log("❌ Model files not found! Run train_model.py first.")
        return
    
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    
    log(f"✅ Model loaded: {type(model).__name__}")
    
    # Initialize serial
    ser = initialize_serial(COM_PORT, BAUD_RATE)
    if not ser:
        return
    
    # Setup filters
    b_notch, a_notch, b_bandpass, a_bandpass = setup_filters(SAMPLING_RATE)
    
    try:
        # Collect baseline first
        baseline = collect_baseline(ser, b_notch, a_notch, b_bandpass, a_bandpass)
        if not baseline:
            log("❌ Cannot proceed without baseline")
            return
        
        all_results = []
        
        while True:
            show_menu()
            choice = input("\n👉 Select test mode (0-6): ").strip()
            
            if choice == '0':
                break
            
            # Get test configuration
            cycles, duration, cooldown = get_test_config()
            
            # Update global cooldown
            global PREDICTION_COOLDOWN
            PREDICTION_COOLDOWN = cooldown
            
            results = []
            
            if choice == '1':
                results = test_mode_relaxed_only(ser, model, scaler, b_notch, a_notch, 
                                                b_bandpass, a_bandpass, cycles)
            elif choice == '2':
                results = test_mode_focused_only(ser, model, scaler, b_notch, a_notch, 
                                                b_bandpass, a_bandpass, cycles)
            elif choice == '3':
                results = test_mode_alternating(ser, model, scaler, b_notch, a_notch, 
                                               b_bandpass, a_bandpass, cycles)
            elif choice == '4':
                results = test_mode_randomized(ser, model, scaler, b_notch, a_notch, 
                                              b_bandpass, a_bandpass, cycles * 2)
            elif choice == '5':
                results = test_mode_stress(ser, model, scaler, b_notch, a_notch, 
                                          b_bandpass, a_bandpass, cycles * 6)
            elif choice == '6':
                results = test_mode_realtime_monitor(ser, model, scaler, b_notch, a_notch, 
                                                    b_bandpass, a_bandpass, cycles * 6)
            else:
                print("❌ Invalid choice!")
                continue
            
            if results:
                all_results.extend(results)
                
                # Analyze current test
                df_current = advanced_analysis(results, baseline)
                advanced_plotting(df_current, baseline)
                
                # Ask to continue
                again = input("\n👉 Run another test mode? (y/n): ").strip().lower()
                if again != 'y':
                    break
        
        # Final comprehensive analysis
        if all_results:
            log_section("📊 FINAL COMPREHENSIVE ANALYSIS")
            df_all = advanced_analysis(all_results, baseline)
            advanced_plotting(df_all, baseline)
            
            print(f"\n{'='*80}")
            print(f"  ✅ TESTING COMPLETE")
            print(f"{'='*80}")
            print(f"\n📁 All results saved in: {RESULTS_DIR}/")
            print(f"   • Test results CSV files")
            print(f"   • Analysis plots")
            print(f"   • Baseline data")
        
    except KeyboardInterrupt:
        log("\n⛔ Testing interrupted")
    finally:
        if ser and ser.is_open:
            send_command(ser, "STOP")
            ser.close()
            log("Serial port closed")

if __name__ == "__main__":
    main()