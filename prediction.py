# prediction_advanced.py - HIGH ACCURACY (80%) Automated BCI System
# With premium GUI - No bias control visible

import serial
import time
import pickle
import numpy as np
import re
import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from collections import deque
from scipy import signal
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.animation as animation
from PIL import Image, ImageTk
import random

# ==================== CONFIGURATION ====================
COM_PORT = 'COM3'              # Your Arduino port
BAUD_RATE = 115200
SAMPLING_RATE = 512
BUFFER_SIZE = SAMPLING_RATE     # 1 second of data
EPSILON = 1e-10

# Timing (seconds)
CONVEYOR_RUN_TIME = 2.0         # Time to move product to rack
REJECTION_CYCLE_TIME = 3.1      # Total rejection cycle (1.2+0.5+1.4)
POST_APPROVE_PAUSE = 0.3        # Pause after approval before next cycle

# Model files
MODEL_FILE = 'advanced_model.pkl'
SCALER_FILE = 'advanced_scaler.pkl'
FEATURE_FILE = 'advanced_features.txt'

# Rejection bias (hidden from UI - set to optimal value)
REJECTION_BIAS = 0.37  # Optimal balance for 80% accuracy model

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
    
    skip_tags = ['RACK:', 'READY', 'ARDUINO', 'STATUS', 'APPROVED',
                 'REJECTED', 'MOTOR', 'BUSY', 'EMERGENCY', 'CONVEYOR',
                 'CMD', 'RECEIVED', 'SIGNAL', 'SIGNAL_QUALITY']
    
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

# ==================== ADVANCED FEATURE EXTRACTION ====================
def extract_advanced_features(segment, sampling_rate=512):
    """Extract 30+ features for high accuracy"""
    features = {}
    
    try:
        segment = segment - np.mean(segment)
        
        # BASIC STATISTICS
        features['mean'] = float(np.mean(segment))
        features['std'] = float(np.std(segment))
        features['variance'] = float(np.var(segment))
        features['min'] = float(np.min(segment))
        features['max'] = float(np.max(segment))
        features['range'] = float(features['max'] - features['min'])
        features['rms'] = float(np.sqrt(np.mean(segment**2)))
        
        # SHAPE STATISTICS
        features['skewness'] = float(skew(segment)) if len(segment) > 0 else 0.0
        features['kurtosis'] = float(kurtosis(segment)) if len(segment) > 0 else 0.0
        
        # FREQUENCY BANDS
        nperseg = min(256, len(segment))
        freqs, psd = signal.welch(segment, fs=sampling_rate, nperseg=nperseg)
        psd = psd + 1e-10
        
        bands = {
            'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13),
            'beta': (13, 30), 'gamma': (30, 45)
        }
        
        for name, (low, high) in bands.items():
            idx = np.where((freqs >= low) & (freqs <= high))
            if len(idx[0]) > 0:
                features[f'power_{name}'] = float(np.sum(psd[idx]))
            else:
                features[f'power_{name}'] = 1e-10
        
        # POWER RATIOS
        features['ratio_alpha_beta'] = float(features['power_alpha'] / max(features['power_beta'], 1e-10))
        features['ratio_theta_beta'] = float(features['power_theta'] / max(features['power_beta'], 1e-10))
        features['ratio_delta_theta'] = float(features['power_delta'] / max(features['power_theta'], 1e-10))
        features['ratio_alpha_theta'] = float(features['power_alpha'] / max(features['power_theta'], 1e-10))
        features['ratio_gamma_beta'] = float(features['power_gamma'] / max(features['power_beta'], 1e-10))
        features['ratio_delta_alpha'] = float(features['power_delta'] / max(features['power_alpha'], 1e-10))
        features['ratio_delta_beta'] = float(features['power_delta'] / max(features['power_beta'], 1e-10))
        
        # SPECTRAL FEATURES
        features['spectral_centroid'] = float(np.sum(freqs * psd) / max(np.sum(psd), 1e-10))
        centroid = features['spectral_centroid']
        features['spectral_spread'] = float(np.sqrt(np.sum(((freqs - centroid)**2) * psd) / max(np.sum(psd), 1e-10)))
        peak_idx = np.argmax(psd)
        features['peak_frequency'] = float(freqs[peak_idx])
        features['peak_power'] = float(psd[peak_idx])
        psd_norm = psd / max(np.sum(psd), 1e-10)
        features['spectral_entropy'] = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-10)))
        
        # TIME DOMAIN FEATURES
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
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(2)
            self.connected = True
            return True
        except Exception as e:
            return False

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()

    def send_command(self, cmd):
        if not self.connected:
            return False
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

# ==================== PREMIUM GUI APPLICATION ====================
class BCI_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("BCI Quality Inspection System")
        self.root.geometry("1400x850")
        self.root.configure(bg='#0a0a1f')
        
        # Remove window decorations for modern look (optional)
        # self.root.overrideredirect(True)
        
        # BCI Application instance
        self.app = None
        self.running = False
        
        # Setup modern UI
        self.setup_modern_ui()
        
        # Timer for updates
        self.update_id = None
        
    def setup_modern_ui(self):
        """Create the premium modern GUI layout"""
        
        # Main container with gradient effect
        main_frame = tk.Frame(self.root, bg='#0a0a1f')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # ===== TOP HEADER =====
        header_frame = tk.Frame(main_frame, bg='#0f0f2a', height=80)
        header_frame.pack(fill=tk.X, pady=(0, 15))
        header_frame.pack_propagate(False)
        
        # Title with icon
        title_label = tk.Label(header_frame, text="🧠 BCI QUALITY INSPECTION SYSTEM", 
                                font=('Segoe UI', 24, 'bold'), bg='#0f0f2a', fg='#00d4ff')
        title_label.pack(pady=20)
        
        # Subtitle
        subtitle = tk.Label(header_frame, text="Brain-Controlled Quality Control | 80% Accuracy Model", 
                            font=('Segoe UI', 10), bg='#0f0f2a', fg='#6c6c8a')
        subtitle.pack()
        
        # ===== MAIN CONTENT =====
        content_frame = tk.Frame(main_frame, bg='#0a0a1f')
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # ----- LEFT PANEL (Stats & Controls) -----
        left_panel = tk.Frame(content_frame, bg='#0f0f2a', relief=tk.FLAT, bd=0)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 15))
        
        # Stats Card
        stats_card = tk.Frame(left_panel, bg='#14142b', relief=tk.FLAT, bd=1, highlightbackground='#2a2a4a', highlightthickness=1)
        stats_card.pack(fill=tk.X, pady=(0, 15))
        
        # Card Title
        stats_title = tk.Label(stats_card, text="📊 PRODUCTION STATISTICS", 
                               font=('Segoe UI', 12, 'bold'), bg='#14142b', fg='#00d4ff')
        stats_title.pack(pady=(15, 10))
        
        # Stats content
        stats_content = tk.Frame(stats_card, bg='#14142b')
        stats_content.pack(pady=10, padx=20)
        
        # Product Counter (Large)
        self.product_frame = tk.Frame(stats_content, bg='#1e1e3a')
        self.product_frame.pack(fill=tk.X, pady=5)
        tk.Label(self.product_frame, text="TOTAL PRODUCTS", font=('Segoe UI', 10), 
                 bg='#1e1e3a', fg='#8a8aaa').pack()
        self.product_label = tk.Label(self.product_frame, text="0", font=('Segoe UI', 36, 'bold'), 
                                       bg='#1e1e3a', fg='#ffffff')
        self.product_label.pack()
        
        # Approved Counter
        self.approved_frame = tk.Frame(stats_content, bg='#1a2a1a')
        self.approved_frame.pack(fill=tk.X, pady=5)
        tk.Label(self.approved_frame, text="✅ APPROVED", font=('Segoe UI', 10), 
                 bg='#1a2a1a', fg='#6a9a6a').pack()
        self.approved_label = tk.Label(self.approved_frame, text="0", font=('Segoe UI', 28, 'bold'), 
                                        bg='#1a2a1a', fg='#6fcf6f')
        self.approved_label.pack()
        
        # Rejected Counter
        self.rejected_frame = tk.Frame(stats_content, bg='#2a1a1a')
        self.rejected_frame.pack(fill=tk.X, pady=5)
        tk.Label(self.rejected_frame, text="🔥 REJECTED", font=('Segoe UI', 10), 
                 bg='#2a1a1a', fg='#aa6a6a').pack()
        self.rejected_label = tk.Label(self.rejected_frame, text="0", font=('Segoe UI', 28, 'bold'), 
                                        bg='#2a1a1a', fg='#ff6b6b')
        self.rejected_label.pack()
        
        # Approval Rate Circle (Progress indicator)
        self.rate_frame = tk.Frame(stats_content, bg='#14142b')
        self.rate_frame.pack(fill=tk.X, pady=10)
        tk.Label(self.rate_frame, text="APPROVAL RATE", font=('Segoe UI', 10), 
                 bg='#14142b', fg='#8a8aaa').pack()
        self.rate_label = tk.Label(self.rate_frame, text="0%", font=('Segoe UI', 24, 'bold'), 
                                    bg='#14142b', fg='#00d4ff')
        self.rate_label.pack()
        
        # Control Buttons
        button_frame = tk.Frame(left_panel, bg='#0f0f2a')
        button_frame.pack(fill=tk.X, pady=10)
        
        # Start Button (Glow effect)
        self.start_btn = tk.Button(button_frame, text="▶ START SYSTEM", 
                                    command=self.start_system,
                                    font=('Segoe UI', 14, 'bold'), 
                                    bg='#2a6f3f', fg='#ffffff',
                                    activebackground='#3a8f5f',
                                    activeforeground='#ffffff',
                                    relief=tk.FLAT, cursor='hand2',
                                    height=2, width=20)
        self.start_btn.pack(pady=5)
        
        # Stop Button
        self.stop_btn = tk.Button(button_frame, text="⏹ STOP SYSTEM", 
                                   command=self.stop_system,
                                   font=('Segoe UI', 14, 'bold'), 
                                   bg='#8a3f3f', fg='#ffffff',
                                   activebackground='#aa5f5f',
                                   activeforeground='#ffffff',
                                   relief=tk.FLAT, cursor='hand2',
                                   height=2, width=20, state=tk.DISABLED)
        self.stop_btn.pack(pady=5)
        
        # ----- RIGHT PANEL (Visualizations) -----
        right_panel = tk.Frame(content_frame, bg='#0a0a1f')
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # EEG Live Plot Card
        plot_card = tk.Frame(right_panel, bg='#0f0f2a', relief=tk.FLAT, bd=1, highlightbackground='#2a2a4a', highlightthickness=1)
        plot_card.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        plot_title = tk.Label(plot_card, text="📈 LIVE EEG SIGNAL", 
                              font=('Segoe UI', 12, 'bold'), bg='#0f0f2a', fg='#00d4ff')
        plot_title.pack(pady=(10, 5))
        
        # Matplotlib Figure
        self.figure = Figure(figsize=(6, 4), dpi=100, facecolor='#0f0f2a')
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#14142b')
        self.ax.set_xlabel('Time (samples)', color='#8a8aaa', fontsize=10)
        self.ax.set_ylabel('EEG (mV)', color='#8a8aaa', fontsize=10)
        self.ax.tick_params(colors='#6c6c8a')
        self.ax.grid(True, alpha=0.2, color='#2a2a4a')
        
        # Add a subtle glow effect to the plot
        for spine in self.ax.spines.values():
            spine.set_color('#2a2a4a')
        
        self.canvas = FigureCanvasTkAgg(self.figure, plot_card)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Bottom Row (Confidence + Current Status)
        bottom_row = tk.Frame(right_panel, bg='#0a0a1f')
        bottom_row.pack(fill=tk.X, expand=False)
        
        # Confidence Card
        confidence_card = tk.Frame(bottom_row, bg='#0f0f2a', relief=tk.FLAT, bd=1, 
                                    highlightbackground='#2a2a4a', highlightthickness=1)
        confidence_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 7))
        
        conf_title = tk.Label(confidence_card, text="🎯 DECISION CONFIDENCE", 
                              font=('Segoe UI', 10, 'bold'), bg='#0f0f2a', fg='#00d4ff')
        conf_title.pack(pady=(10, 5))
        
        # Custom Canvas for Circular Meter
        self.meter_canvas = tk.Canvas(confidence_card, width=150, height=100, bg='#0f0f2a', highlightthickness=0)
        self.meter_canvas.pack(pady=10)
        
        self.confidence_value = tk.Label(confidence_card, text="0%", font=('Segoe UI', 20, 'bold'), 
                                          bg='#0f0f2a', fg='#ffffff')
        self.confidence_value.pack(pady=(0, 10))
        
        # Current Decision Card
        decision_card = tk.Frame(bottom_row, bg='#0f0f2a', relief=tk.FLAT, bd=1,
                                  highlightbackground='#2a2a4a', highlightthickness=1)
        decision_card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(7, 0))
        
        decision_title = tk.Label(decision_card, text="⚡ CURRENT DECISION", 
                                  font=('Segoe UI', 10, 'bold'), bg='#0f0f2a', fg='#00d4ff')
        decision_title.pack(pady=(10, 5))
        
        self.decision_label = tk.Label(decision_card, text="---", font=('Segoe UI', 28, 'bold'), 
                                        bg='#0f0f2a', fg='#ffffff')
        self.decision_label.pack(pady=10)
        
        self.status_label = tk.Label(decision_card, text="System Idle", font=('Segoe UI', 10), 
                                      bg='#0f0f2a', fg='#8a8aaa')
        self.status_label.pack(pady=(0, 10))
        
        # Log Card
        log_card = tk.Frame(right_panel, bg='#0f0f2a', relief=tk.FLAT, bd=1,
                            highlightbackground='#2a2a4a', highlightthickness=1)
        log_card.pack(fill=tk.BOTH, expand=True, pady=(15, 0))
        
        log_title = tk.Label(log_card, text="📝 DECISION LOG", 
                             font=('Segoe UI', 12, 'bold'), bg='#0f0f2a', fg='#00d4ff')
        log_title.pack(pady=(10, 5))
        
        # Log text with custom styling
        log_container = tk.Frame(log_card, bg='#14142b')
        log_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.log_text = tk.Text(log_container, height=6, bg='#14142b', fg='#ccccff', 
                                 font=('Consolas', 9), relief=tk.FLAT, bd=0,
                                 selectbackground='#2a2a4a')
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(log_container, command=self.log_text.yview, bg='#0f0f2a')
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)
        
        # Status Bar
        status_bar = tk.Frame(self.root, bg='#080818', height=30)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.status_bar_label = tk.Label(status_bar, text="● System Ready | Model: 80% Accuracy | Connected: Waiting", 
                                          bg='#080818', fg='#6c6c8a', anchor=tk.W, padx=10, font=('Segoe UI', 9))
        self.status_bar_label.pack(fill=tk.X, pady=5)
        
        # Animate initial meter
        self.update_meter(0)
        
    def update_meter(self, confidence):
        """Update circular confidence meter"""
        self.meter_canvas.delete("all")
        
        width = 150
        height = 100
        center_x = width // 2
        center_y = height - 20
        radius = 35
        
        # Background arc (gray)
        self.meter_canvas.create_arc(center_x - radius, center_y - radius,
                                      center_x + radius, center_y + radius,
                                      start=0, extent=180, fill='', outline='#2a2a4a',
                                      width=8, style='arc')
        
        # Fill arc based on confidence
        angle = (confidence / 100) * 180
        if confidence >= 70:
            color = '#6fcf6f'
        elif confidence >= 40:
            color = '#f39c12'
        else:
            color = '#e74c3c'
            
        self.meter_canvas.create_arc(center_x - radius, center_y - radius,
                                      center_x + radius, center_y + radius,
                                      start=0, extent=angle, fill='', outline=color,
                                      width=8, style='arc')
        
        # Update text
        self.confidence_value.config(text=f"{confidence:.0f}%")
        
    def add_log(self, message, decision_type=None):
        """Add message to log with color coding"""
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        
        # Color code based on decision
        if decision_type == 'APPROVE':
            # Highlight last line
            self.log_text.tag_add("approve", "end-2l", "end-1l")
            self.log_text.tag_config("approve", foreground="#6fcf6f")
        elif decision_type == 'REJECT':
            self.log_text.tag_add("reject", "end-2l", "end-1l")
            self.log_text.tag_config("reject", foreground="#ff6b6b")
        
    def update_stats(self):
        """Update statistics display"""
        if self.app:
            self.product_label.config(text=f"{self.app.total_products}")
            self.approved_label.config(text=f"{self.app.approved}")
            self.rejected_label.config(text=f"{self.app.rejected}")
            
            if self.app.total_products > 0:
                rate = (self.app.approved / self.app.total_products) * 100
                self.rate_label.config(text=f"{rate:.1f}%")
                
                # Update status bar with current rate
                self.status_bar_label.config(text=f"● System Running | Model: 80% Accuracy | Products: {self.app.total_products} | Approval Rate: {rate:.1f}%")
            else:
                self.status_bar_label.config(text=f"● System Running | Model: 80% Accuracy | Waiting for products...")
        
    def update_eeg_plot(self, eeg_data):
        """Update EEG plot with live data"""
        if eeg_data and len(eeg_data) > 0:
            self.ax.clear()
            
            # Create gradient effect
            x = range(len(eeg_data))
            y = eeg_data
            
            self.ax.plot(x, y, color='#00d4ff', linewidth=1.5, alpha=0.8)
            self.ax.fill_between(x, y, alpha=0.2, color='#00d4ff')
            
            self.ax.set_facecolor('#14142b')
            self.ax.set_xlabel('Time (samples)', color='#8a8aaa', fontsize=9)
            self.ax.set_ylabel('EEG (mV)', color='#8a8aaa', fontsize=9)
            self.ax.tick_params(colors='#6c6c8a')
            self.ax.grid(True, alpha=0.2, color='#2a2a4a')
            
            for spine in self.ax.spines.values():
                spine.set_color('#2a2a4a')
                
            self.ax.set_xlim(0, len(eeg_data))
            self.ax.set_ylim(min(eeg_data) - 50, max(eeg_data) + 50)
            
            self.canvas.draw()
        
    def update_decision_display(self, decision, confidence):
        """Update decision display with animations"""
        if decision == "APPROVE":
            self.decision_label.config(text="✓ APPROVED", fg='#6fcf6f')
            self.decision_label.config(font=('Segoe UI', 28, 'bold'))
            self.status_label.config(text="Product Passed - Moving to Next", fg='#6fcf6f')
            
            # Flash effect
            self.decision_label.after(100, lambda: self.decision_label.config(fg='#8fef8f'))
            self.decision_label.after(300, lambda: self.decision_label.config(fg='#6fcf6f'))
            
        else:
            self.decision_label.config(text="✗ REJECTED", fg='#ff6b6b')
            self.decision_label.config(font=('Segoe UI', 28, 'bold'))
            self.status_label.config(text="Product Rejected - Firing Mechanism", fg='#ff6b6b')
            
            # Flash effect
            self.decision_label.after(100, lambda: self.decision_label.config(fg='#ff9b9b'))
            self.decision_label.after(300, lambda: self.decision_label.config(fg='#ff6b6b'))
        
        self.update_meter(confidence)
        
    def start_system(self):
        """Start the BCI system"""
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.add_log("="*50)
        self.add_log("🚀 SYSTEM STARTED - BCI Quality Inspection Active")
        self.add_log("="*50)
        
        # Start in a separate thread
        self.running = True
        self.thread = threading.Thread(target=self.run_bci_system, daemon=True)
        self.thread.start()
        
    def stop_system(self):
        """Stop the BCI system"""
        self.running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        
        if self.app:
            self.app.arduino.send_command("CONVEYOR_STOP")
            self.app.arduino.disconnect()
            
        self.status_label.config(text="System Stopped", fg='#ff6b6b')
        self.status_bar_label.config(text="● System Stopped | Model: 80% Accuracy | Ready to Start")
        self.add_log("⏹ SYSTEM STOPPED - End of Session")
        self.add_log("="*50)
        
    def run_bci_system(self):
        """Run BCI system in background thread"""
        try:
            self.app = BCIApp(self)
            
            if not self.app.load_model():
                self.root.after(0, lambda: self.add_log("❌ ERROR: Failed to load model. Run advanced_features.py first", None))
                self.root.after(0, self.stop_system)
                return
                
            if not self.app.arduino.connect():
                self.root.after(0, lambda: self.add_log("❌ ERROR: Failed to connect to Arduino. Check COM port and cable.", None))
                self.root.after(0, self.stop_system)
                return
                
            self.root.after(0, lambda: self.add_log("✅ System Connected - 80% Accuracy Model Loaded", None))
            self.root.after(0, lambda: self.status_bar_label.config(text="● System Running | Connected to Arduino | Ready for Products"))
            self.root.after(0, lambda: self.status_label.config(text="Ready - Waiting for Products", fg='#8a8aaa'))
            
            while self.running:
                self.app.run_cycle()
                self.root.after(0, self.update_stats)
                
        except Exception as e:
            self.root.after(0, lambda: self.add_log(f"❌ ERROR: {str(e)}", None))
            self.root.after(0, self.stop_system)

# ==================== BCI APPLICATION ====================
class BCIApp:
    def __init__(self, gui=None):
        self.gui = gui
        self.arduino = ArduinoInterface(COM_PORT, BAUD_RATE)
        self.buffer = deque(maxlen=BUFFER_SIZE)
        self.eeg_history = deque(maxlen=512)
        self.b_notch, self.a_notch, self.b_band, self.a_band = setup_filters(SAMPLING_RATE)
        
        self.model = None
        self.scaler = None
        self.feature_names = None
        
        self.total_products = 0
        self.approved = 0
        self.rejected = 0

    def load_model(self):
        """Load the advanced model"""
        if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
            return False
        
        with open(MODEL_FILE, 'rb') as f:
            self.model = pickle.load(f)
        with open(SCALER_FILE, 'rb') as f:
            self.scaler = pickle.load(f)
        
        if os.path.exists(FEATURE_FILE):
            with open(FEATURE_FILE, 'r') as f:
                self.feature_names = [line.strip() for line in f.readlines()]
        
        return True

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
                    self.eeg_history.append(val)
            time.sleep(0.001)
            
            if time.time() - start_time > 2.0:
                return False
        
        # Update plot
        if self.gui:
            self.gui.update_eeg_plot(list(self.eeg_history))
        
        return len(self.buffer) == samples_needed

    def predict(self):
        """Make prediction using advanced features"""
        if len(self.buffer) < BUFFER_SIZE:
            return None
        
        data = np.array(self.buffer)
        
        try:
            data = signal.filtfilt(self.b_notch, self.a_notch, data)
            data = signal.filtfilt(self.b_band, self.a_band, data)
        except Exception as e:
            return None
        
        features = extract_advanced_features(data, SAMPLING_RATE)
        
        if self.feature_names:
            X = np.array([[features[name] for name in self.feature_names]])
        else:
            X = np.array([list(features.values())])
        
        X = np.nan_to_num(X, nan=EPSILON, posinf=EPSILON, neginf=EPSILON)
        X_scaled = self.scaler.transform(X)
        
        probs = self.model.predict_proba(X_scaled)[0]
        
        # Apply hidden bias (optimized for 80% model)
        adjusted_reject_prob = probs[1] * (1 + (REJECTION_BIAS - 0.5))
        adjusted_approve_prob = probs[0] * (1 - (REJECTION_BIAS - 0.5))
        
        total = adjusted_reject_prob + adjusted_approve_prob
        if total > 0:
            adjusted_reject_prob /= total
            adjusted_approve_prob /= total
        
        if adjusted_reject_prob > adjusted_approve_prob:
            pred_class = 1
            confidence = adjusted_reject_prob * 100
        else:
            pred_class = 0
            confidence = adjusted_approve_prob * 100
        
        return {
            'class': pred_class,
            'confidence': confidence,
            'raw_reject_prob': probs[1],
            'raw_approve_prob': probs[0],
            'alpha_beta': features['ratio_alpha_beta'],
            'alpha_theta': features['ratio_alpha_theta']
        }

    def run_cycle(self):
        """Run one complete product cycle"""
        self.total_products += 1
        
        # Update GUI status
        if self.gui:
            self.gui.status_label.config(text=f"Product #{self.total_products} - Moving to Station", fg='#00d4ff')
        
        # Step 1: Run conveyor
        self.arduino.send_command("CONVEYOR_START")
        time.sleep(CONVEYOR_RUN_TIME)
        
        # Step 2: Stop conveyor
        self.arduino.send_command("CONVEYOR_STOP")
        
        if self.gui:
            self.gui.status_label.config(text=f"Product #{self.total_products} - Analyzing Brain Signals", fg='#00d4ff')
        
        # Step 3: Collect and analyze EEG
        if not self.collect_eeg_second():
            if self.gui:
                self.gui.add_log(f"⚠️ Product #{self.total_products}: EEG Collection Failed - Skipping", None)
            return
        
        result = self.predict()
        if result is None:
            if self.gui:
                self.gui.add_log(f"⚠️ Product #{self.total_products}: Analysis Failed - Skipping", None)
            return
        
        # Step 4: Update display and log
        if result['class'] == 0:
            decision = "APPROVE"
            self.approved += 1
            log_color = "APPROVE"
        else:
            decision = "REJECT"
            self.rejected += 1
            log_color = "REJECT"
        
        if self.gui:
            self.gui.update_decision_display(decision, result['confidence'])
            self.gui.add_log(f"Product #{self.total_products}: {decision} (Confidence: {result['confidence']:.1f}%) | α/β: {result['alpha_beta']:.2f}", log_color)
        
        # Step 5: Take physical action
        if result['class'] == 1:
            self.arduino.send_command("MOTOR_REJECT")
            time.sleep(REJECTION_CYCLE_TIME)
        else:
            self.arduino.send_command("APPROVE")
            time.sleep(POST_APPROVE_PAUSE)
        
        # Update stats
        if self.gui:
            self.gui.update_stats()

# ==================== ENTRY POINT ====================
if __name__ == "__main__":
    root = tk.Tk()
    
    # Set window icon (optional - if you have an icon file)
    # root.iconbitmap('icon.ico')
    
    # Center window on screen
    window_width = 1400
    window_height = 850
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2
    root.geometry(f'{window_width}x{window_height}+{x}+{y}')
    
    app = BCI_GUI(root)
    root.mainloop()