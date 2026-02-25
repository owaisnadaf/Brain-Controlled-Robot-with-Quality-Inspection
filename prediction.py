# prediction.py – BCI with Stop-and-Go Conveyor
# Updated: No low confidence default, always take action based on prediction

import serial
import time
import pickle
import numpy as np
import re
import datetime
import os
from collections import deque
from scipy import signal

# ==================== CONFIGURATION ====================
COM_PORT = 'COM3'              # Your Arduino port
BAUD_RATE = 115200
SAMPLING_RATE = 512
BUFFER_SIZE = SAMPLING_RATE     # 1 second of data
EPSILON = 1e-10

# Timing (seconds) - CHANGE THESE BASED ON YOUR MARKS!
CONVEYOR_RUN_TIME = 2.0         # Time to move product from Mark 0 to rack
REJECTION_CYCLE_TIME = 2.9      # Total rejection cycle time (1.2+0.5+1.2)

# Model files
MODEL_FILE = 'model.pkl'
SCALER_FILE = 'scaler.pkl'

# ==================== FILTER SETUP ====================
def setup_filters(sampling_rate):
    """Design filters for EEG processing - MUST MATCH TRAINING"""
    b_notch, a_notch = signal.iirnotch(50.0, 30.0, sampling_rate)
    nyquist = sampling_rate / 2.0
    b_band, a_band = signal.butter(4, [0.5/nyquist, 40.0/nyquist], btype='band')
    return b_notch, a_notch, b_band, a_band

# ==================== SERIAL CLEANING ====================
def clean_serial(raw_data):
    """Extract numeric EEG values from Arduino stream"""
    if not raw_data:
        return None
    
    # Skip Arduino status messages
    skip_tags = ['RACK:', 'READY', 'ARDUINO', 'STATUS', 'APPROVED',
                 'REJECTED', 'MOTOR', 'BUSY', 'EMERGENCY', 'CONVEYOR',
                 'CMD', 'RECEIVED', 'SIGNAL']
    
    if any(tag in raw_data for tag in skip_tags):
        return None
    
    # Extract numeric value
    cleaned = re.sub(r'[^\d\.\-]', '', raw_data)
    if cleaned and cleaned.replace('.', '').replace('-', '').isdigit():
        try:
            val = float(cleaned)
            if 0 <= val <= 1023:  # Arduino analog range
                return val
        except:
            pass
    return None

# ==================== FEATURE EXTRACTION ====================
def extract_features(segment, sampling_rate):
    """
    Extract 8 EEG features from 1-second segment
    MUST MATCH TRAINING DATA EXACTLY
    """
    try:
        # Remove DC offset
        segment = segment - np.mean(segment)
        
        # Power Spectral Density using Welch's method
        nperseg = min(256, len(segment))
        freqs, psd = signal.welch(segment, fs=sampling_rate, nperseg=nperseg)
        psd = psd + EPSILON  # Avoid zeros
        
        # Frequency bands - EXACT matches from training
        bands = {
            'alpha': (8, 13),
            'beta':  (13, 30),
            'theta': (4, 8),
            'delta': (0.5, 4)
        }
        
        features = {}
        
        # Band powers
        for name, (low, high) in bands.items():
            idx = np.where((freqs >= low) & (freqs <= high))
            if len(idx[0]) > 0:
                features[f'E_{name}'] = np.sum(psd[idx])
            else:
                features[f'E_{name}'] = EPSILON
        
        # Alpha/Beta ratio (key discriminator)
        features['alpha_beta_ratio'] = features['E_alpha'] / max(features['E_beta'], EPSILON)
        
        # Peak frequency
        features['peak_frequency'] = freqs[np.argmax(psd)]
        
        # Spectral centroid
        features['spectral_centroid'] = np.sum(freqs * psd) / np.sum(psd)
        
        # Spectral slope (1/f characteristic)
        try:
            valid = (freqs >= 4) & (freqs <= 30) & (psd > EPSILON)
            if np.sum(valid) > 2:
                log_f = np.log(freqs[valid])
                log_psd = np.log(psd[valid])
                features['spectral_slope'] = np.polyfit(log_f, log_psd, 1)[0]
            else:
                features['spectral_slope'] = -10.0
        except:
            features['spectral_slope'] = -10.0
        
        return features
    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None

# ==================== ARDUINO INTERFACE ====================
class ArduinoInterface:
    def __init__(self, port, baud):
        self.port = port
        self.baud = baud
        self.ser = None
        self.connected = False

    def connect(self):
        print(f"Connecting to Arduino on {self.port}...")
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(2)
            self.connected = True
            print("✅ Connected successfully")
            return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("Serial port closed")

    def send_command(self, cmd):
        if not self.connected:
            return False
        print(f"➡️ Sending: {cmd}")
        self.ser.write(f"{cmd}\n".encode())
        self.ser.flush()
        time.sleep(0.1)
        return True

    def read_line(self):
        try:
            if self.ser and self.ser.in_waiting:
                return self.ser.readline().decode().strip()
        except:
            pass
        return None

# ==================== MAIN APPLICATION ====================
class BCIApp:
    def __init__(self):
        self.arduino = ArduinoInterface(COM_PORT, BAUD_RATE)
        self.buffer = deque(maxlen=BUFFER_SIZE)
        self.b_notch, self.a_notch, self.b_band, self.a_band = setup_filters(SAMPLING_RATE)
        
        self.feature_columns = [
            'E_alpha', 'E_beta', 'E_theta', 'E_delta',
            'alpha_beta_ratio', 'peak_frequency',
            'spectral_centroid', 'spectral_slope'
        ]
        
        # Load model
        self.model = None
        self.scaler = None
        self.load_model()
        
        # Settings
        self.confidence_threshold = 0.60  # Can be adjusted
        
        # Statistics
        self.total_products = 0
        self.approved = 0
        self.rejected = 0

    def load_model(self):
        if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
            print("❌ Model files not found! Run train_model.py first.")
            return
        
        with open(MODEL_FILE, 'rb') as f:
            self.model = pickle.load(f)
        with open(SCALER_FILE, 'rb') as f:
            self.scaler = pickle.load(f)
        
        print(f"✅ Model loaded: {type(self.model).__name__}")
        
        # Show feature importances
        if hasattr(self.model, 'feature_importances_'):
            imp = self.model.feature_importances_
            print("\n📊 Feature importances:")
            for name, val in zip(self.feature_columns, imp):
                print(f"   {name}: {val:.3f}")

    def collect_eeg_second(self):
        """Collect 1 second of clean EEG data"""
        self.buffer.clear()
        samples_needed = BUFFER_SIZE
        
        while len(self.buffer) < samples_needed:
            line = self.arduino.read_line()
            if line:
                val = clean_serial(line)
                if val is not None:
                    self.buffer.append(val)
            time.sleep(0.001)
        
        return len(self.buffer) == samples_needed

    def predict(self):
        """Make prediction from current buffer"""
        if len(self.buffer) < BUFFER_SIZE:
            return None
        
        data = np.array(self.buffer)
        
        # Apply filters - MUST MATCH TRAINING
        try:
            data = signal.filtfilt(self.b_notch, self.a_notch, data)
            data = signal.filtfilt(self.b_band, self.a_band, data)
        except Exception as e:
            print(f"Filtering error: {e}")
            return None
        
        # Extract features
        features = extract_features(data, SAMPLING_RATE)
        if features is None:
            return None
        
        # Print features for debugging
        print(f"\n📊 Features - α/β: {features['alpha_beta_ratio']:.2f}, "
              f"α: {features['E_alpha']:.2f}, β: {features['E_beta']:.2f}")
        
        # Prepare feature vector
        X = np.array([[features[col] for col in self.feature_columns]])
        X = np.nan_to_num(X, nan=EPSILON)
        X_scaled = self.scaler.transform(X)
        
        # Get prediction
        probs = self.model.predict_proba(X_scaled)[0]
        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        
        return {
            'class': pred_class,
            'confidence': confidence,
            'alpha_beta_ratio': features['alpha_beta_ratio'],
            'prob_approve': probs[0],
            'prob_reject': probs[1]
        }

    def run_cycle(self):
        """Run one complete product cycle"""
        print("\n" + "="*60)
        print(f"📦 PRODUCT #{self.total_products + 1}")
        print("="*60)
        
        # Step 1: Run conveyor to move product to rack
        print(f"\n🔵 Moving product to rack ({CONVEYOR_RUN_TIME} seconds)...")
        self.arduino.send_command("CONVEYOR_START")
        
        for i in range(int(CONVEYOR_RUN_TIME), 0, -1):
            print(f"   ⏱️  {i} seconds remaining...")
            time.sleep(1)
        
        # Step 2: Stop conveyor
        self.arduino.send_command("CONVEYOR_STOP")
        print("✅ Product at rack position")
        
        # Step 3: Collect EEG and decide
        print("\n🧠 Analyzing brain state for 1 second...")
        if not self.collect_eeg_second():
            print("❌ Failed to collect EEG")
            return
        
        result = self.predict()
        if result is None:
            print("❌ Failed to predict")
            return
        
        # Step 4: Display result
        print(f"\n{'='*50}")
        if result['class'] == 0:
            print(f"✅ DECISION: APPROVE (Relaxed)")
        else:
            print(f"🔥 DECISION: REJECT (Focused)")
        
        print(f"   Confidence: {result['confidence']*100:.1f}%")
        print(f"   Alpha/Beta Ratio: {result['alpha_beta_ratio']:.2f}")
        print(f"   Approve: {result['prob_approve']*100:.1f}% | Reject: {result['prob_reject']*100:.1f}%")
        print(f"{'='*50}")
        
        # Step 5: Take action based on prediction (regardless of confidence)
        if result['class'] == 1:
            # REJECT
            print("\n🔥 FIRING REJECTION MECHANISM...")
            self.arduino.send_command("MOTOR_REJECT")
            self.rejected += 1
            
            print(f"⏳ Waiting {REJECTION_CYCLE_TIME} seconds for cycle to complete...")
            time.sleep(REJECTION_CYCLE_TIME)
            
        else:  # class == 0
            # APPROVE
            print("\n✅ Product APPROVED - passes through")
            self.approved += 1
            time.sleep(1)  # Brief pause
        
        self.total_products += 1
        
        # Show stats
        print(f"\n📊 STATS: ✅ {self.approved} Approved | 🔥 {self.rejected} Rejected")
        print(f"   Total: {self.total_products} products")

    def run(self):
        """Main loop"""
        print("\n" + "="*60)
        print("🧠 BCI STOP-AND-GO CONVEYOR SYSTEM")
        print("="*60)
        print(f"⏱️  Conveyor run time: {CONVEYOR_RUN_TIME} seconds")
        print(f"⚙️  Rejection cycle: {REJECTION_CYCLE_TIME} seconds")
        print(f"🎯 Confidence threshold: {self.confidence_threshold} (for display only)")
        print("="*60)
        
        if self.model is None:
            return
        
        # Connect to Arduino
        if not self.arduino.connect():
            return
        
        print("\n🟢 System ready!")
        print("📦 Place product at Mark 0 (start position)")
        input("\nPress Enter to begin first cycle...")
        
        try:
            while True:
                self.run_cycle()
                
                print("\n" + "-"*40)
                choice = input("Press Enter for next product (q to quit): ").lower()
                if choice == 'q':
                    break
                
        except KeyboardInterrupt:
            print("\n\n⏹️ Stopped by user")
        
        finally:
            # Stop conveyor and cleanup
            self.arduino.send_command("CONVEYOR_STOP")
            self.arduino.disconnect()
            
            print("\n" + "="*60)
            print("📊 FINAL STATISTICS")
            print("-"*40)
            print(f"Total products: {self.total_products}")
            print(f"Approved: {self.approved}")
            print(f"Rejected: {self.rejected}")
            if self.total_products > 0:
                print(f"Rejection rate: {self.rejected/self.total_products*100:.1f}%")
            print("="*60)

# ==================== ENTRY POINT ====================
if __name__ == "__main__":
    app = BCIApp()
    app.run()