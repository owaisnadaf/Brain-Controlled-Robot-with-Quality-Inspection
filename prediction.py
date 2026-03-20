# prediction_advanced.py - HIGH ACCURACY (80%) Automated BCI System
# With adjustable rejection bias control

import serial
import time
import pickle
import numpy as np
import re
import datetime
import os
import sys
from collections import deque
from scipy import signal
from scipy.stats import skew, kurtosis

# ==================== CONFIGURATION ====================
COM_PORT = 'COM3'              # Your Arduino port
BAUD_RATE = 115200
SAMPLING_RATE = 512
BUFFER_SIZE = SAMPLING_RATE     # 1 second of data
EPSILON = 1e-10

# Timing (seconds) - ADJUST BASED ON YOUR BELT!
CONVEYOR_RUN_TIME = 2.0         # Time to move product from Mark 0 to rack
REJECTION_CYCLE_TIME = 3.0      # Total rejection cycle (1.2+0.5+1.2)
POST_APPROVE_PAUSE = 1.0        # Pause after approval before next cycle

# Model files (ADVANCED version!)
MODEL_FILE = 'advanced_model.pkl'
SCALER_FILE = 'advanced_scaler.pkl'
FEATURE_FILE = 'advanced_features.txt'

# ==================== REJECTION BIAS CONTROL ====================
# Lower = more approvals, Higher = more rejections
# Start with 0.5 (neutral) and adjust based on your needs
REJECTION_BIAS = 0.45  # <-- CHANGE THIS VALUE (0.3-0.7)

# Examples:
# REJECTION_BIAS = 0.30  # Much fewer rejections (only very confident rejects)
# REJECTION_BIAS = 0.40  # Fewer rejections
# REJECTION_BIAS = 0.45  # Slightly fewer rejections (recommended start)
# REJECTION_BIAS = 0.50  # Neutral (model's default)
# REJECTION_BIAS = 0.55  # Slightly more rejections
# REJECTION_BIAS = 0.60  # More rejections
# REJECTION_BIAS = 0.70  # Many rejections (only very confident approves)

# ==================== ANSI COLORS ====================
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

# ==================== FILTER SETUP ====================
def setup_filters(sampling_rate):
    """Design filters for EEG processing"""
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

# ==================== ADVANCED FEATURE EXTRACTION ====================
def extract_advanced_features(segment, sampling_rate=512):
    """
    Extract 30+ features for high accuracy
    MUST MATCH the features used in training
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
        
        # ===== 4. POWER RATIOS (KEY DISCRIMINATORS!) =====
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
        
        # Hjorth parameters
        diff1 = np.diff(segment)
        diff2 = np.diff(diff1)
        
        var_seg = np.var(segment)
        var_diff1 = np.var(diff1) if len(diff1) > 0 else 0
        var_diff2 = np.var(diff2) if len(diff2) > 0 else 0
        
        features['hjorth_activity'] = float(var_seg)
        features['hjorth_mobility'] = float(np.sqrt(var_diff1 / max(var_seg, 1e-10))) if var_seg > 0 else 0.0
        features['hjorth_complexity'] = float((np.sqrt(var_diff2 / max(var_diff1, 1e-10))) / max(features['hjorth_mobility'], 1e-10)) if features['hjorth_mobility'] > 0 else 0.0
        
    except Exception as e:
        # If any feature extraction fails, return zeros
        print(f"   ⚠️ Feature extraction error: {e}")
        # Create default features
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
        
        # Load advanced model
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.load_model()
        
        # Statistics
        self.total_products = 0
        self.approved = 0
        self.rejected = 0

    def load_model(self):
        """Load the advanced 80% accuracy model"""
        if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
            print(f"\n{Colors.WARNING}⚠️  Advanced model not found!{Colors.ENDC}")
            print("   Please run advanced_features.py first to train the model.")
            return
        
        with open(MODEL_FILE, 'rb') as f:
            self.model = pickle.load(f)
        with open(SCALER_FILE, 'rb') as f:
            self.scaler = pickle.load(f)
        
        # Load feature names if available
        if os.path.exists(FEATURE_FILE):
            with open(FEATURE_FILE, 'r') as f:
                self.feature_names = [line.strip() for line in f.readlines()]
        
        print(f"\n{Colors.OKGREEN}✅ Advanced model loaded: {type(self.model).__name__}{Colors.ENDC}")
        print(f"   Using 30+ features for 80% accuracy")

    def collect_eeg_second(self):
        """Collect 1 second of clean EEG data"""
        self.buffer.clear()
        samples_needed = BUFFER_SIZE
        start_time = time.time()
        
        while len(self.buffer) < samples_needed:
            line = self.arduino.read_line()
            if line:
                val = clean_serial(line)
                if val is not None:
                    self.buffer.append(val)
            time.sleep(0.001)
            
            # Timeout after 2 seconds
            if time.time() - start_time > 2.0:
                print(f"{Colors.WARNING}⚠️  EEG collection timeout!{Colors.ENDC}")
                return False
        
        return len(self.buffer) == samples_needed

    def predict(self):
        """Make prediction using advanced features with bias control"""
        if len(self.buffer) < BUFFER_SIZE:
            return None
        
        data = np.array(self.buffer)
        
        # Apply filters
        try:
            data = signal.filtfilt(self.b_notch, self.a_notch, data)
            data = signal.filtfilt(self.b_band, self.a_band, data)
        except Exception as e:
            print(f"Filtering error: {e}")
            return None
        
        # Extract advanced features
        features = extract_advanced_features(data, SAMPLING_RATE)
        
        # Show key metrics
        print(f"\n{Colors.OKCYAN}📊 Key Features:{Colors.ENDC}")
        print(f"   α/β Ratio: {features['ratio_alpha_beta']:.2f} | α/θ Ratio: {features['ratio_alpha_theta']:.2f}")
        print(f"   γ Power: {features['power_gamma']:.2f}")
        
        # Prepare feature vector in correct order
        if self.feature_names:
            X = np.array([[features[name] for name in self.feature_names]])
        else:
            X = np.array([list(features.values())])
        
        X = np.nan_to_num(X, nan=EPSILON, posinf=EPSILON, neginf=EPSILON)
        X_scaled = self.scaler.transform(X)
        
        # Get prediction probabilities
        probs = self.model.predict_proba(X_scaled)[0]
        
        # ===== APPLY REJECTION BIAS =====
        # Adjust the reject probability based on bias setting
        adjusted_reject_prob = probs[1] * (1 + (REJECTION_BIAS - 0.5))
        adjusted_approve_prob = probs[0] * (1 - (REJECTION_BIAS - 0.5))
        
        # Normalize to sum to 1
        total = adjusted_reject_prob + adjusted_approve_prob
        adjusted_reject_prob /= total
        adjusted_approve_prob /= total
        
        # Make decision based on adjusted probabilities
        if adjusted_reject_prob > adjusted_approve_prob:
            pred_class = 1
            confidence = adjusted_reject_prob
        else:
            pred_class = 0
            confidence = adjusted_approve_prob
        
        return {
            'class': pred_class,
            'confidence': confidence,
            'raw_reject_prob': probs[1],
            'raw_approve_prob': probs[0],
            'alpha_beta': features['ratio_alpha_beta'],
            'alpha_theta': features['ratio_alpha_theta'],
            'gamma_power': features['power_gamma']
        }

    def countdown(self, seconds, message):
        """Show countdown timer"""
        for i in range(int(seconds), 0, -1):
            sys.stdout.write(f"\r   ⏱️  {message}: {i}s remaining... ")
            sys.stdout.flush()
            time.sleep(1)
        print()  # new line

    def run_cycle(self):
        """Run one complete automated product cycle"""
        self.total_products += 1
        
        print(f"\n{Colors.BOLD}{Colors.HEADER}{'='*70}{Colors.ENDC}")
        print(f"{Colors.BOLD}📦 PRODUCT #{self.total_products}{Colors.ENDC}")
        print(f"{Colors.BOLD}{'='*70}{Colors.ENDC}")
        
        # Step 1: Run conveyor to move product to rack
        print(f"\n{Colors.OKBLUE}🔵 Moving product to rack...{Colors.ENDC}")
        self.arduino.send_command("CONVEYOR_START")
        self.countdown(CONVEYOR_RUN_TIME, "moving")
        
        # Step 2: Stop conveyor
        self.arduino.send_command("CONVEYOR_STOP")
        print(f"{Colors.OKGREEN}✅ Product at inspection position{Colors.ENDC}")
        
        # Step 3: Collect EEG and decide
        print(f"\n{Colors.OKCYAN}🧠 Analyzing brain state (30 features)...{Colors.ENDC}")
        if not self.collect_eeg_second():
            print(f"{Colors.FAIL}❌ Failed to collect EEG - skipping cycle{Colors.ENDC}")
            time.sleep(1)
            return
        
        result = self.predict()
        if result is None:
            print(f"{Colors.FAIL}❌ Failed to predict - skipping cycle{Colors.ENDC}")
            time.sleep(1)
            return
        
        # Step 4: Display result with colors
        print(f"\n{Colors.BOLD}{'='*70}{Colors.ENDC}")
        
        if result['class'] == 0:
            print(f"{Colors.OKGREEN}{Colors.BOLD}✅ DECISION: APPROVE (Relaxed){Colors.ENDC}")
        else:
            print(f"{Colors.FAIL}{Colors.BOLD}🔥 DECISION: REJECT (Focused){Colors.ENDC}")
        
        print(f"   Confidence: {result['confidence']*100:.1f}%")
        print(f"   Raw Model: Approve {result['raw_approve_prob']*100:.1f}% | Reject {result['raw_reject_prob']*100:.1f}%")
        print(f"   α/β Ratio: {result['alpha_beta']:.2f} | α/θ Ratio: {result['alpha_theta']:.2f}")
        print(f"{Colors.BOLD}{'='*70}{Colors.ENDC}")
        
        # Step 5: ALWAYS take action based on prediction
        if result['class'] == 1:  # REJECT
            print(f"\n{Colors.FAIL}🔥 FIRING REJECTION MECHANISM...{Colors.ENDC}")
            self.arduino.send_command("MOTOR_REJECT")
            self.rejected += 1
            wait_time = REJECTION_CYCLE_TIME
            self.countdown(wait_time, "rejection cycle")
        else:  # APPROVE
            print(f"\n{Colors.OKGREEN}✅ Product APPROVED - passes through{Colors.ENDC}")
            self.arduino.send_command("APPROVE")
            self.approved += 1
            wait_time = POST_APPROVE_PAUSE
            self.countdown(wait_time, "pause")
        
        # Step 6: Show running stats
        approval_rate = self.approved / max(self.total_products, 1) * 100
        rejection_rate = self.rejected / max(self.total_products, 1) * 100
        
        print(f"\n{Colors.BOLD}📊 STATS:{Colors.ENDC} "
              f"{Colors.OKGREEN}✅ {self.approved} ({approval_rate:.1f}%){Colors.ENDC} | "
              f"{Colors.FAIL}🔥 {self.rejected} ({rejection_rate:.1f}%){Colors.ENDC}")
        print(f"   Total: {self.total_products} | Bias Setting: {REJECTION_BIAS}")
        print(f"{Colors.OKBLUE}{'-'*70}{Colors.ENDC}")

    def run(self):
        """Main automated loop"""
        print(f"\n{Colors.BOLD}{Colors.HEADER}{'='*70}{Colors.ENDC}")
        print(f"{Colors.BOLD}🧠 BCI AUTOMATED SYSTEM - 80% ACCURACY{Colors.ENDC}")
        print(f"{Colors.BOLD}{'='*70}{Colors.ENDC}")
        print(f"⏱️  Conveyor run time: {CONVEYOR_RUN_TIME}s")
        print(f"⚙️  Rejection cycle: {REJECTION_CYCLE_TIME}s")
        print(f"🎯 Rejection Bias: {REJECTION_BIAS} (lower = more approvals)")
        print(f"{Colors.BOLD}{'='*70}{Colors.ENDC}")
        
        if self.model is None:
            return
        
        # Connect to Arduino
        if not self.arduino.connect():
            return
        
        print(f"\n{Colors.OKGREEN}🟢 SYSTEM READY - 80% ACCURACY MODEL LOADED{Colors.ENDC}")
        print(f"   Bias setting: {REJECTION_BIAS} (0.5 = neutral)")
        print("   Press Enter to start, then Ctrl+C to stop")
        input()
        print(f"\n{Colors.OKGREEN}🚀 Running automated cycles...{Colors.ENDC}\n")
        
        try:
            while True:
                self.run_cycle()
                
        except KeyboardInterrupt:
            print(f"\n\n{Colors.WARNING}⏹️ Stopped by user{Colors.ENDC}")
        
        finally:
            # Stop conveyor and cleanup
            self.arduino.send_command("CONVEYOR_STOP")
            self.arduino.disconnect()
            
            print(f"\n{Colors.BOLD}{'='*70}{Colors.ENDC}")
            print(f"{Colors.BOLD}FINAL STATISTICS - 80% ACCURACY MODEL{Colors.ENDC}")
            print(f"{Colors.BOLD}{'-'*70}{Colors.ENDC}")
            print(f"Total products: {self.total_products}")
            print(f"Approved: {self.approved}")
            print(f"Rejected: {self.rejected}")
            print(f"Rejection Bias Used: {REJECTION_BIAS}")
            if self.total_products > 0:
                approval_rate = self.approved / self.total_products * 100
                rejection_rate = self.rejected / self.total_products * 100
                print(f"Approval rate: {approval_rate:.1f}%")
                print(f"Rejection rate: {rejection_rate:.1f}%")
            print(f"{Colors.BOLD}{'='*70}{Colors.ENDC}\n")

# ==================== ENTRY POINT ====================
if __name__ == "__main__":
    app = BCIApp()
    app.run()