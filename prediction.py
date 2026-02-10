# Copyright (c) 2024 Umang Bansal
# 
# This software is the property of Umang Bansal. All rights reserved.
# Unauthorized copying of this file, via any medium, is strictly prohibited.
# Licensed under the MIT License. See the LICENSE file for details.

import serial
import numpy as np
from scipy import signal
import pandas as pd
import time
import pickle
import re
import datetime

from collections import deque

# Suppress sklearn warnings
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ==================== CONFIGURATION ====================
COM_PORT = 'COM3'
BAUD_RATE = 115200
SAMPLING_RATE = 512
BUFFER_SIZE = 512

# Cooldown between predictions to prevent rapid-fire motor commands
PREDICTION_COOLDOWN = 5.0  # seconds

# ==================== LOGGING ====================
def log(msg):
    """Print a timestamped log message"""
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}")

def log_section(title):
    """Print a section header"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

# ==================== SIGNAL PROCESSING ====================
def setup_filters(sampling_rate):
    log(f"Setting up filters — Sampling rate: {sampling_rate} Hz")
    b_notch, a_notch = signal.iirnotch(50.0 / (0.5 * sampling_rate), 30.0)
    log(f"  ✅ 50 Hz Notch filter created (powerline noise removal)")
    b_bandpass, a_bandpass = signal.butter(4, [0.5 / (0.5 * sampling_rate), 30.0 / (0.5 * sampling_rate)], 'band')
    log(f"  ✅ 0.5–30 Hz Bandpass filter created (EEG range)")
    return b_notch, a_notch, b_bandpass, a_bandpass

def process_eeg_data(data, b_notch, a_notch, b_bandpass, a_bandpass):
    data = signal.filtfilt(b_notch, a_notch, data)
    data = signal.filtfilt(b_bandpass, a_bandpass, data)
    return data

def calculate_psd_features(segment, sampling_rate):
    f, psd_values = signal.welch(segment, fs=sampling_rate, nperseg=len(segment))
    bands = {'alpha': (8, 13), 'beta': (14, 30), 'theta': (4, 7), 'delta': (0.5, 3)}
    features = {}
    for band, (low, high) in bands.items():
        idx = np.where((f >= low) & (f <= high))
        features[f'E_{band}'] = np.sum(psd_values[idx])
    features['alpha_beta_ratio'] = features['E_alpha'] / features['E_beta'] if features['E_beta'] > 0 else 0
    return features

def calculate_additional_features(segment, sampling_rate):
    f, psd = signal.welch(segment, fs=sampling_rate, nperseg=len(segment))
    peak_frequency = f[np.argmax(psd)]
    spectral_centroid = np.sum(f * psd) / np.sum(psd)
    log_f = np.log(f[1:])
    log_psd = np.log(psd[1:])
    spectral_slope = np.polyfit(log_f, log_psd, 1)[0]
    return {'peak_frequency': peak_frequency, 'spectral_centroid': spectral_centroid, 'spectral_slope': spectral_slope}

# ==================== MODEL & SERIAL ====================
def load_model_and_scaler():
    log("Loading ML model and scaler...")
    with open('model.pkl', 'rb') as f:
        clf = pickle.load(f)
    log(f"  ✅ Model loaded — Type: {type(clf).__name__}")
    if hasattr(clf, 'classes_'):
        log(f"  Classes: {clf.classes_}")
    if hasattr(clf, 'n_features_in_'):
        log(f"  Features expected: {clf.n_features_in_}")
    
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    log(f"  ✅ Scaler loaded — Type: {type(scaler).__name__}")
    return clf, scaler

def clean_serial_data(raw_data):
    """Clean and validate serial data from Arduino"""
    if not raw_data:
        return None
    
    # Skip Arduino status/log messages (non-numeric lines)
    if any(tag in raw_data for tag in ['RACK:', 'READY', 'ARDUINO', 'MODE:', 'STATUS', 'APPROVED', 
                                        'REJECTED', 'MOTOR', 'SPEED', 'BUSY', 'EMERGENCY', 'COUNT',
                                        '===', 'STOPPED']):
        return None
    
    # Remove non-numeric characters
    cleaned = re.sub(r'[^\d\.\-]', '', raw_data)
    
    if cleaned and cleaned.replace('.', '').replace('-', '').isdigit():
        if cleaned.count('.') <= 1 and cleaned.count('-') <= 1:
            return cleaned
    return None

def initialize_serial(com_port, baud_rate, max_retries=5):
    """Initialize serial connection with retries and detailed logging"""
    log(f"Connecting to Arduino on {com_port} at {baud_rate} baud...")
    
    for attempt in range(max_retries):
        try:
            ser = serial.Serial(com_port, baud_rate, timeout=1)
            log(f"  ✅ Connected on attempt {attempt + 1}")
            
            # Explicitly reset Arduino via DTR
            ser.setDTR(False)
            time.sleep(1)
            ser.flushInput()
            ser.setDTR(True)  # This triggers the reset on Uno
            time.sleep(2)     # Wait for bootloader
            
            log(f"  ✅ Arduino reset triggered")
            
            # Clear junk/bootloader messages
            ser.reset_input_buffer()
            while ser.in_waiting:
                startup_msg = ser.readline().decode('latin-1', errors='ignore').strip()
                if startup_msg and "ARDUINO_READY" in startup_msg:
                    log(f"  📡 Arduino READY: {startup_msg}")
            
            log(f"  ✅ Serial stream active")
            return ser
            
        except serial.SerialException as e:
            log(f"  ❌ Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                log(f"  ⏳ Retrying in 2s...")
                time.sleep(2)
            else:
                raise e

def send_command(ser, command):
    """Send a command to Arduino and log text responses (filtering out EEG data)"""
    log(f"📤 Sending to Arduino: {command}")
    ser.write(f"{command}\n".encode())
    ser.flush()
    
    # Wait briefly and filter response
    time.sleep(0.1)
    responses = []
    while ser.in_waiting:
        try:
            resp = ser.readline().decode('latin-1').strip()
            if resp:
                # If response is just a number (EEG data), skip logging it
                is_numeric = re.match(r'^\d+$', resp) or re.match(r'^\d+\.\d+$', resp)
                if not is_numeric:
                    log(f"📡 Arduino response: {resp}")
                    responses.append(resp)
        except:
            pass
    return responses

def get_feature_array(features):
    """Convert features to array in consistent order"""
    feature_order = [
        'E_alpha', 'E_beta', 'E_theta', 'E_delta',
        'alpha_beta_ratio', 'peak_frequency', 
        'spectral_centroid', 'spectral_slope'
    ]
    return np.array([[features[key] for key in feature_order]])

# ==================== MAIN ====================
def main():
    log_section("🧠 BCI QUALITY INSPECTION SYSTEM")
    print(f"  Brain-Controlled Product Approve/Reject")
    print(f"  Relaxed (Class 0) = APPROVE — product passes through")
    print(f"  Focused (Class 1) = REJECT  — rack pushes product off")
    print(f"{'='*60}")
    
    log(f"Config: {COM_PORT} @ {BAUD_RATE} baud | Buffer: {BUFFER_SIZE} samples")
    log(f"Cooldown between predictions: {PREDICTION_COOLDOWN}s")
    
    try:
        # Initialize serial
        ser = initialize_serial(COM_PORT, BAUD_RATE)
        
        # Load ML model
        clf, scaler = load_model_and_scaler()
        
        # Setup filters
        b_notch, a_notch, b_bandpass, a_bandpass = setup_filters(SAMPLING_RATE)
        
        # Data buffer
        buffer = deque(maxlen=BUFFER_SIZE)
        
        # Statistics
        valid_readings = 0
        invalid_readings = 0
        empty_readings = 0
        approved_count = 0
        rejected_count = 0
        total_predictions = 0
        last_prediction_time = 0
        total_lines_read = 0
        
        log_section("🔴 LIVE INSPECTION STARTED")
        log("Collecting EEG data... Press Ctrl+C to stop")
        log("Maintain mental state for accurate predictions")
        log("Showing raw serial debug logs: DISABLED (Timing Mode)\n")
        
        while True:
            try:
                # Read serial data
                raw_bytes = ser.readline()
                total_lines_read += 1
                
                # Check for empty/timeout reads
                if not raw_bytes or raw_bytes == b'':
                    empty_readings += 1
                    if empty_readings % 50 == 0:
                        # Only log timeouts if they persist
                        pass 
                    continue
                
                raw_data = raw_bytes.decode('latin-1').strip()
                
                # Skip empty strings after decode
                if not raw_data:
                    empty_readings += 1
                    continue
                
                # Clean and validate
                cleaned_data = clean_serial_data(raw_data)
                
                if cleaned_data:
                    try:
                        eeg_value = float(cleaned_data)
                        buffer.append(eeg_value)
                        valid_readings += 1
                        
                        # Silent progress
                        
                    except ValueError:
                        invalid_readings += 1
                        continue
                else:
                    invalid_readings += 1
                    continue

                # Process when buffer is full
                if len(buffer) == BUFFER_SIZE:
                    current_time = time.time()
                    
                    # Cooldown check
                    if current_time - last_prediction_time < PREDICTION_COOLDOWN:
                        buffer.clear()
                        continue
                    
                    log(f"\n{'─'*50}")
                    log(f"🔍 INSPECTION #{total_predictions + 1} START — {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
                    log(f"{'─'*50}")
                    
                    # Only log errors/warnings now
                    
                    buffer_array = np.array(buffer)
                    # Suppressed detailed buffer stats to focus on timing
                    
                    # Process EEG data
                    processed_data = process_eeg_data(buffer_array, b_notch, a_notch, b_bandpass, a_bandpass)
                    
                    # Extract features
                    psd_features = calculate_psd_features(processed_data, SAMPLING_RATE)
                    additional_features = calculate_additional_features(processed_data, SAMPLING_RATE)
                    features = {**psd_features, **additional_features}
                    
                    # Scale and predict
                    feature_array = get_feature_array(features)
                    df = pd.DataFrame(feature_array, columns=[
                        'E_alpha', 'E_beta', 'E_theta', 'E_delta',
                        'alpha_beta_ratio', 'peak_frequency', 
                        'spectral_centroid', 'spectral_slope'
                    ])
                    
                    X_scaled = scaler.transform(df)
                    
                    # Get probabilities
                    prob_msg = ""
                    if hasattr(clf, 'predict_proba'):
                        probs = clf.predict_proba(X_scaled)[0]
                        prob_msg = f" (Approve: {probs[0]:.2f} | Reject: {probs[1]:.2f})"
                    
                    prediction = clf.predict(X_scaled)
                    pred_class = int(prediction[0])
                    total_predictions += 1
                    last_prediction_time = current_time
                    
                    log(f"  🧠 Prediction Complete: Class {pred_class}{prob_msg}")
                    
                    # Execute action based on prediction
                    if pred_class == 0:
                        approved_count += 1
                        log(f"  ✅ DECISION: APPROVE — Product passes")
                        log(f"  📤 Sending 'APPROVE' command at {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
                        send_command(ser, "APPROVE")
                        
                    elif pred_class == 1:
                        rejected_count += 1
                        log(f"  ❌ DECISION: REJECT — Initializing Rack Push")
                        log(f"  📤 Sending 'MOTOR_REJECT' command at {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
                        send_command(ser, "MOTOR_REJECT")
                        log(f"  ⚙ Motor Cycle: ~4.0s (1.5s push + 1.0s pause + 1.5s retract)")
                    
                    # Cooldown timer
                    log(f"\n  ⏳ Cooldown Period: {PREDICTION_COOLDOWN}s started...")
                    for i in range(int(PREDICTION_COOLDOWN), 0, -1):
                        if i % 2 == 0 or i <= 3: # Log every 2s, then every second
                            print(f"     ... {i}s remaining")
                        time.sleep(1)
                    log(f"  ✅ Cooldown Complete. Ready for next cycle.\n")
                    
                    # Clear buffer for next prediction
                    buffer.clear()
                
            except KeyboardInterrupt:
                log("\n⛔ User interrupted — stopping inspection")
                break
            except Exception as e:
                log(f"⚠ Processing error: {e}")
                continue
                
    except serial.SerialException as e:
        log(f"❌ Serial port error: {e}")
    except FileNotFoundError as e:
        log(f"❌ File error: {e}")
        log(f"Make sure model.pkl and scaler.pkl exist in the working directory")
    except Exception as e:
        log(f"❌ Unexpected error: {e}")
    finally:
        # Cleanup
        try:
            if 'ser' in locals() and ser.is_open:
                log("Sending STOP command to Arduino...")
                send_command(ser, "STOP")
                ser.close()
                log("Serial port closed")
        except:
            pass
        
        log_section("📋 FINAL INSPECTION REPORT")
        try:
            log(f"  Total lines read : {total_lines_read:,}")
            log(f"  Valid readings   : {valid_readings:,}")
            log(f"  Invalid readings : {invalid_readings:,}")
            log(f"  Empty readings   : {empty_readings:,}")
            log(f"  Total predictions: {total_predictions}")
            log(f"  ✅ Approved      : {approved_count}")
            log(f"  ❌ Rejected      : {rejected_count}")
            if total_predictions > 0:
                log(f"  Approve rate     : {approved_count/total_predictions*100:.1f}%")
                log(f"  Reject rate      : {rejected_count/total_predictions*100:.1f}%")
        except:
            pass
        print(f"{'='*60}\n")

if __name__ == '__main__':
    main()