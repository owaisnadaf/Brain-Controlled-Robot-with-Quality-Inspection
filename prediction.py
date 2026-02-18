# prediction.py – Configurable BCI with cooldown timer

import serial
import time
import pickle
import numpy as np
import re
import datetime
import os
from collections import deque
from scipy import signal

# ==================== DEFAULT CONFIG (overridden by user) ====================
DEFAULT_COOLDOWN = 3.0
DEFAULT_CONFIDENCE = 0.60
DEFAULT_SHOW_ARDUINO = True

# Fixed – must match training
SAMPLING_RATE = 512
BUFFER_SIZE = SAMPLING_RATE   # 1 second of data
EPSILON = 1e-10

COM_PORT = 'COM3'
BAUD_RATE = 115200
MODEL_FILE = 'model.pkl'
SCALER_FILE = 'scaler.pkl'
LOG_DIR = 'eeg_logs'
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

# ANSI colors
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# ==================== FILTER SETUP ====================
def setup_filters(sampling_rate):
    b_notch, a_notch = signal.iirnotch(50.0, 30.0, sampling_rate)
    nyquist = sampling_rate / 2.0
    b_band, a_band = signal.butter(4, [0.5/nyquist, 40.0/nyquist], btype='band')
    return b_notch, a_notch, b_band, a_band

# ==================== SERIAL CLEANING ====================
def clean_serial(raw_data):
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
                return val
        except:
            pass
    return None

# ==================== FEATURE EXTRACTION ====================
def extract_features(segment, sampling_rate):
    try:
        segment = segment - np.mean(segment)
        nperseg = min(256, len(segment))
        freqs, psd = signal.welch(segment, fs=sampling_rate, nperseg=nperseg)
        psd = psd + EPSILON

        bands = {
            'alpha': (8, 13),
            'beta':  (13, 30),
            'theta': (4, 8),
            'delta': (0.5, 4)
        }

        features = {}
        for name, (low, high) in bands.items():
            idx = np.where((freqs >= low) & (freqs <= high))
            if len(idx[0]) > 0:
                features[f'E_{name}'] = np.sum(psd[idx])
            else:
                features[f'E_{name}'] = EPSILON

        features['alpha_beta_ratio'] = features['E_alpha'] / max(features['E_beta'], EPSILON)
        features['peak_frequency'] = freqs[np.argmax(psd)]
        features['spectral_centroid'] = np.sum(freqs * psd) / np.sum(psd)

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

# ==================== LOGGING ====================
def log(msg, level="INFO", color=None):
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    if level == "INFO":
        color = Colors.OKBLUE if color is None else color
    elif level == "ACTION":
        color = Colors.OKGREEN if color is None else color
    elif level == "WARNING":
        color = Colors.WARNING if color is None else color
    elif level == "ERROR":
        color = Colors.FAIL if color is None else color
    elif level == "ARDUINO":
        color = Colors.OKCYAN if color is None else color
    else:
        color = Colors.ENDC if color is None else color
    print(f"{color}[{timestamp}] [{level}] {msg}{Colors.ENDC}")

def log_arduino_response(line, enabled=True):
    if enabled and line:
        log(f"📡 {line}", level="ARDUINO")

def log_command(cmd):
    log(f"➡️ Sending: {cmd}", level="ACTION")

# ==================== ARDUINO INTERFACE ====================
class ArduinoInterface:
    def __init__(self, port, baud):
        self.port = port
        self.baud = baud
        self.ser = None
        self.connected = False

    def connect(self):
        log(f"Connecting to Arduino on {self.port}...")
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            self.ser.setDTR(False)
            time.sleep(1)
            self.ser.flushInput()
            self.ser.setDTR(True)
            time.sleep(2)
            self.connected = True
            log("✅ Connected successfully")
            return True
        except Exception as e:
            log(f"❌ Connection failed: {e}", level="ERROR")
            return False

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            log("Serial port closed")

    def send_command(self, cmd):
        if not self.connected:
            log("Not connected, cannot send command", level="WARNING")
            return False
        log_command(cmd)
        self.ser.write(f"{cmd}\n".encode())
        self.ser.flush()
        time.sleep(0.2)
        while self.ser.in_waiting:
            line = self.ser.readline().decode('latin-1', errors='ignore').strip()
            if line:
                log_arduino_response(line, self.parent.show_arduino if hasattr(self, 'parent') else True)
        return True

    def read_line(self):
        try:
            if self.ser and self.ser.in_waiting:
                return self.ser.readline().decode('latin-1', errors='ignore').strip()
        except:
            pass
        return None

# ==================== MAIN APPLICATION ====================
class BCIApp:
    def __init__(self):
        self.arduino = ArduinoInterface(COM_PORT, BAUD_RATE)
        self.arduino.parent = self  # to access show_arduino flag
        self.buffer = deque(maxlen=BUFFER_SIZE)
        self.b_notch, self.a_notch, self.b_band, self.a_band = setup_filters(SAMPLING_RATE)

        self.feature_columns = [
            'E_alpha', 'E_beta', 'E_theta', 'E_delta',
            'alpha_beta_ratio', 'peak_frequency',
            'spectral_centroid', 'spectral_slope'
        ]

        self.model = None
        self.scaler = None
        self.load_model()

        # User-configurable
        self.cooldown = DEFAULT_COOLDOWN
        self.confidence_threshold = DEFAULT_CONFIDENCE
        self.show_arduino = DEFAULT_SHOW_ARDUINO

        self.last_action_time = 0
        self.running = False
        self.log_file = None
        self.start_new_log()
        self.prediction_count = 0
        self.approve_count = 0
        self.reject_count = 0

    def load_model(self):
        if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
            log("❌ Model files not found! Run train_model.py first.", level="ERROR")
            return
        with open(MODEL_FILE, 'rb') as f:
            self.model = pickle.load(f)
        with open(SCALER_FILE, 'rb') as f:
            self.scaler = pickle.load(f)
        log(f"✅ Model loaded: {type(self.model).__name__}")
        if hasattr(self.model, 'feature_importances_'):
            imp = self.model.feature_importances_
            log("📊 Feature importances:")
            for name, val in zip(self.feature_columns, imp):
                log(f"   {name}: {val:.3f}")

    def start_new_log(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{LOG_DIR}/live_{timestamp}.csv"
        self.log_file = open(filename, 'w')
        self.log_file.write("timestamp,eeg_raw,alpha_beta_ratio,prediction,confidence\n")
        self.log_file.flush()
        log(f"📁 Logging raw data to {filename}")

    def close_log(self):
        if self.log_file:
            self.log_file.close()
            log("📁 Logging stopped")

    def process_buffer(self):
        if len(self.buffer) < BUFFER_SIZE:
            return None

        data = np.array(self.buffer)
        try:
            data = signal.filtfilt(self.b_notch, self.a_notch, data)
            data = signal.filtfilt(self.b_band, self.a_band, data)
        except Exception as e:
            log(f"Filtering error: {e}", level="ERROR")
            return None

        features = extract_features(data, SAMPLING_RATE)
        if features is None:
            return None

        X = np.array([[features[col] for col in self.feature_columns]])
        X = np.nan_to_num(X, nan=EPSILON, posinf=EPSILON, neginf=EPSILON)
        X_scaled = self.scaler.transform(X)

        if hasattr(self.model, 'predict_proba'):
            probs = self.model.predict_proba(X_scaled)[0]
        else:
            pred = self.model.predict(X_scaled)[0]
            probs = np.zeros(2)
            probs[pred] = 0.7
            probs[1-pred] = 0.3

        pred_class = np.argmax(probs)
        confidence = probs[pred_class]

        if self.log_file:
            timestamp = time.time()
            for raw_val in self.buffer:
                self.log_file.write(f"{timestamp:.3f},{raw_val:.3f},{features['alpha_beta_ratio']:.3f},{pred_class},{confidence:.3f}\n")
            self.log_file.flush()

        self.prediction_count += 1
        if pred_class == 0:
            self.approve_count += 1
        else:
            self.reject_count += 1

        return {
            'class': pred_class,
            'confidence': confidence,
            'prob_approve': probs[0],
            'prob_reject': probs[1],
            'alpha_beta_ratio': features['alpha_beta_ratio']
        }

    def print_prediction(self, result):
        """Print a single line per prediction."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        state = "APPROVE" if result['class'] == 0 else "REJECT"
        if result['class'] == 0:
            state_color = Colors.OKGREEN
            emoji = "✅"
        else:
            state_color = Colors.FAIL
            emoji = "🔥"
        if result['confidence'] >= 0.8:
            conf_color = Colors.OKGREEN
        elif result['confidence'] >= 0.6:
            conf_color = Colors.WARNING
        else:
            conf_color = Colors.FAIL

        line = (f"{timestamp} {emoji} {state_color}{state:8}{Colors.ENDC} "
                f"conf={conf_color}{result['confidence']*100:5.1f}%{Colors.ENDC} "
                f"α/β={result['alpha_beta_ratio']:.2f} "
                f"(A:{result['prob_approve']*100:.0f}% R:{result['prob_reject']*100:.0f}%)")
        print(line)

    def run_cooldown_timer(self, seconds):
        """Display a countdown timer on the same line, updating each second."""
        import sys
        for remaining in range(int(seconds), 0, -1):
            sys.stdout.write(f"\r⏳ Cooldown: {remaining} seconds remaining... ")
            sys.stdout.flush()
            time.sleep(1)
        sys.stdout.write("\r" + " " * 50 + "\r")  # clear line
        sys.stdout.flush()

    def configure(self):
        """Ask user for runtime parameters."""
        print("\n" + "="*60)
        print("⚙️  CONFIGURATION")
        print("="*60)
        try:
            val = input(f"Cooldown between actions (seconds) [default {DEFAULT_COOLDOWN}]: ").strip()
            if val:
                self.cooldown = float(val)
            val = input(f"Confidence threshold (0.0-1.0) [default {DEFAULT_CONFIDENCE}]: ").strip()
            if val:
                self.confidence_threshold = float(val)
            val = input("Show Arduino status messages? (y/n) [default y]: ").strip().lower()
            if val == 'n':
                self.show_arduino = False
            else:
                self.show_arduino = True
        except ValueError:
            log("Invalid input, using defaults.", level="WARNING")
        print("="*60 + "\n")

    def run(self):
        banner = f"""
{Colors.HEADER}{Colors.BOLD}╔══════════════════════════════════════════════════════════╗
║        BCI REAL‑TIME PREDICTION (SCROLLING)              ║
║        Relaxed = APPROVE  |  Focused = REJECT            ║
╚══════════════════════════════════════════════════════════╝{Colors.ENDC}
        """
        print(banner)

        if self.model is None:
            log("No model loaded. Exiting.", level="ERROR")
            return

        self.configure()

        if not self.arduino.connect():
            return

        self.running = True
        prediction_result = None
        last_prediction_time = 0

        log("🟢 Starting live prediction. Press Ctrl+C to stop.")
        print()  # empty line

        try:
            while self.running:
                line = self.arduino.read_line()
                if line:
                    val = clean_serial(line)
                    if val is not None:
                        self.buffer.append(val)
                    elif line and self.show_arduino:
                        log_arduino_response(line, self.show_arduino)

                # Process one second of data
                if len(self.buffer) == BUFFER_SIZE:
                    prediction_result = self.process_buffer()
                    self.buffer.clear()

                # Print prediction (once per second)
                if prediction_result:
                    self.print_prediction(prediction_result)

                    # Check if we can send a command
                    now = time.time()
                    if now - self.last_action_time >= self.cooldown:
                        if prediction_result['confidence'] >= self.confidence_threshold:
                            if prediction_result['class'] == 0:
                                self.arduino.send_command("APPROVE")
                            else:
                                self.arduino.send_command("MOTOR_REJECT")
                            self.last_action_time = now
                            # If we just sent a command, maybe start cooldown display?
                            # We'll let the loop continue; the cooldown will be enforced by the condition above.
                        else:
                            # confidence too low, do nothing
                            pass
                    else:
                        # In cooldown: display remaining time
                        remaining = self.cooldown - (now - self.last_action_time)
                        self.run_cooldown_timer(remaining)  # this will block for remaining seconds
                        # After timer finishes, we continue loop

                    prediction_result = None  # avoid reprinting

                time.sleep(0.001)

        except KeyboardInterrupt:
            log("\n⏹️ Interrupted by user", level="WARNING")
        finally:
            self.arduino.disconnect()
            self.close_log()
            print("\n" + "="*60)
            log("📊 Session summary:")
            if self.prediction_count > 0:
                log(f"   Total predictions: {self.prediction_count}")
                log(f"   APPROVE: {self.approve_count} ({self.approve_count/self.prediction_count*100:.1f}%)")
                log(f"   REJECT:  {self.reject_count} ({self.reject_count/self.prediction_count*100:.1f}%)")
            else:
                log("   No predictions made.")
            print("="*60 + "\n")

if __name__ == "__main__":
    app = BCIApp()
    app.run()