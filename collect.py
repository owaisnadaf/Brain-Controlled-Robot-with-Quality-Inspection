# Copyright (c) 2024 Umang Bansal
# 
# This software is the property of Umang Bansal. All rights reserved.
# Unauthorized copying of this file, via any medium, is strictly prohibited.
# Licensed under the MIT License. See the LICENSE file for details.

import serial
import csv
import time
import datetime
import os

COM_PORT = 'COM3'  # Change this to your port
BAUD_RATE = 115200

def log(msg):
    """Print a timestamped log message"""
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] {msg}")

def check_signal_quality(ser, duration=5):
    """Check baseline signal quality before collecting"""
    log("Checking signal quality...")
    values = []
    
    for _ in range(duration * 10):  # Sample for 'duration' seconds
        try:
            data = ser.readline().decode("latin-1").strip()
            if data.isdigit():
                val = int(data)
                values.append(val)
        except:
            pass
    
    if values:
        avg = sum(values) / len(values)
        std = (sum((x - avg) ** 2 for x in values) / len(values)) ** 0.5
        log(f"Signal - Avg: {avg:.0f}, Std Dev: {std:.0f}")
        
        if std < 10:
            log("⚠ WARNING: Very low signal variation! Check electrode connection.")
        elif std > 200:
            log("⚠ WARNING: Very high signal variation! Possible noise/artifacts.")
        else:
            log("✅ Signal quality looks good.")
        
        return avg, std
    return None, None

def collect_data_for_state(state_name, state_label, duration=30, samples_per_session=5):
    """
    Collect EEG data for a specific mental state and append to sample.csv
    
    Quality Inspection Mapping:
        Label 0 = Relaxed = APPROVE (product passes)
        Label 1 = Focused = REJECT  (motor pushes product off)
    """
    
    log(f"Opening serial port {COM_PORT} at {BAUD_RATE} baud...")
    ser = serial.Serial(COM_PORT, BAUD_RATE)
    
    # Force Arduino Reset
    ser.setDTR(False)
    time.sleep(1)
    ser.flushInput()
    ser.setDTR(True)
    time.sleep(2)
    ser.reset_input_buffer()
    
    log(f"Serial port opened and Arduino reset successfully")
    
    # Check signal quality first
    check_signal_quality(ser)
    
    print(f"\n{'='*60}")
    print(f"  QUALITY INSPECTION — DATA COLLECTION")
    print(f"{'='*60}")
    print(f"  State       : {state_name.upper()}")
    print(f"  Label       : {state_label}")
    action = "APPROVE (relax, let product pass)" if state_label == 0 else "REJECT (focus, push product off)"
    print(f"  Action      : {action}")
    print(f"  Sessions    : {samples_per_session}")
    print(f"  Duration    : {duration}s per session")
    print(f"  Output File : sample.csv (append mode)")
    print(f"{'='*60}\n")
    
    total_samples = 0
    
    for session in range(samples_per_session):
        print(f"\n{'─'*40}")
        log(f"SESSION {session + 1}/{samples_per_session} — {state_name.upper()}")
        print(f"{'─'*40}")
        
        if state_label == 0:
            print("\n📌 RELAXATION TECHNIQUES:")
            print("   • Close your eyes")
            print("   • Breathe slowly and deeply")
            print("   • Clear your mind")
            print("   • Think of a calm place")
            print("   • Let your jaw go loose\n")
        else:
            print("\n📌 FOCUS TECHNIQUES:")
            print("   • Open your eyes wide")
            print("   • Concentrate on a single point")
            print("   • Mentally repeat 'REJECT, REJECT, REJECT'")
            print("   • Slightly tense your muscles (but don't move)")
            print("   • Think of urgent/important tasks\n")
        
        log("Get ready in...")
        for i in range(5, 0, -1):
            print(f"   ⏳ {i}...")
            time.sleep(1)
        
        log("▶ START! Maintain the mental state NOW!")
        
        session_start = time.time()
        session_samples = 0
        last_progress = -1
        
        # Open file in append mode
        with open('sample.csv', 'a', newline='') as csvfile:
            log(f"Opened sample.csv in append mode")
            
            while time.time() - session_start < duration:
                try:
                    data = ser.readline().decode("latin-1").strip()
                    
                    # Handle both single values and comma-separated
                    if ',' in data:
                        values = data.split(',')
                    else:
                        values = [data]
                    
                    if len(values) > 0 and values[0].replace('-', '').isdigit():
                        eeg_value = int(values[0])
                        csvfile.write(f"{eeg_value},{state_label}\n")
                        session_samples += 1
                        total_samples += 1
                    
                    # Progress every 5 seconds
                    elapsed = int(time.time() - session_start)
                    if elapsed % 5 == 0 and elapsed > 0 and elapsed != last_progress:
                        last_progress = elapsed
                        remaining = duration - elapsed
                        
                        # Show live sample rate
                        current_rate = session_samples / elapsed if elapsed > 0 else 0
                        log(f"  ⏱ {elapsed}s | {session_samples} samples | {current_rate:.0f} Hz | {remaining}s left")
                        
                except Exception as e:
                    # Silently continue on errors
                    continue
        
        log(f"✅ Session {session + 1} complete!")
        log(f"   Samples this session : {session_samples}")
        log(f"   Sample rate achieved : {session_samples/duration:.1f} Hz")
        log(f"   Total samples so far : {total_samples}")
        
        # Break between sessions
        if session < samples_per_session - 1:
            log("Take a 15-second break. Relax and shake out tension...")
            for i in range(15, 0, -1):
                if i % 5 == 0:
                    print(f"   Break: {i}s remaining...")
                time.sleep(1)
    
    ser.close()
    log(f"Serial port closed")
    
    print(f"\n{'='*60}")
    log(f"🎉 COLLECTION COMPLETE for {state_name.upper()}")
    log(f"   Sessions completed  : {samples_per_session}")
    log(f"   Total new samples   : {total_samples}")
    print(f"{'='*60}\n")
    
    return total_samples

def check_existing_data():
    """Check what data already exists in sample.csv and display detailed stats"""
    log("Checking existing data in sample.csv...")
    
    try:
        file_size = os.path.getsize('sample.csv')
        log(f"File size: {file_size:,} bytes ({file_size / (1024*1024):.2f} MB)")
        
        with open('sample.csv', 'r') as f:
            lines = f.readlines()
            if lines:
                class_0 = 0
                class_1 = 0
                invalid = 0
                values_0 = []
                values_1 = []
                
                for line in lines:
                    stripped = line.strip()
                    if stripped:
                        parts = stripped.split(',')
                        if len(parts) == 2:
                            try:
                                val = int(parts[0])
                                if parts[1] == '0':
                                    class_0 += 1
                                    values_0.append(val)
                                elif parts[1] == '1':
                                    class_1 += 1
                                    values_1.append(val)
                                else:
                                    invalid += 1
                            except:
                                invalid += 1
                        else:
                            invalid += 1
                
                total = class_0 + class_1
                print(f"\n{'='*60}")
                print(f"  📊 EXISTING TRAINING DATA SUMMARY")
                print(f"{'='*60}")
                log(f"  Class 0 (Relaxed / APPROVE) : {class_0:>10,} samples")
                if values_0:
                    log(f"     Range: {min(values_0)} - {max(values_0)}")
                log(f"  Class 1 (Focused / REJECT)  : {class_1:>10,} samples")
                if values_1:
                    log(f"     Range: {min(values_1)} - {max(values_1)}")
                log(f"  Total valid samples         : {total:>10,} samples")
                if invalid > 0:
                    log(f"  ⚠ Invalid/skipped lines     : {invalid:>10,}")
                
                # Balance check
                if total > 0:
                    ratio_0 = class_0 / total * 100
                    ratio_1 = class_1 / total * 100
                    log(f"  Balance: Class 0 = {ratio_0:.1f}% | Class 1 = {ratio_1:.1f}%")
                    
                    # Recommendation
                    if class_0 < 500 or class_1 < 500:
                        log(f"  ⚠ Need more data! Aim for 1000+ samples per class.")
                    elif abs(ratio_0 - 50) > 20:
                        log(f"  ⚠ Data is imbalanced! Collect more of the minority class.")
                    else:
                        log(f"  ✅ Data quantity and balance look good.")
                
                print(f"{'='=60}\n")
                return class_0, class_1, values_0, values_1
                
    except FileNotFoundError:
        log("📝 sample.csv not found. Creating new empty file...")
        open('sample.csv', 'w').close()
        log("Created empty sample.csv")
        return 0, 0, [], []
    
    return 0, 0, [], []

def collect_baseline(ser, duration=10):
    """Collect baseline data with eyes open, relaxed"""
    log("Collecting BASELINE data (eyes open, relaxed)...")
    baseline_values = []
    
    for _ in range(duration * 10):
        try:
            data = ser.readline().decode("latin-1").strip()
            if data.replace('-', '').isdigit():
                baseline_values.append(int(data))
        except:
            pass
    
    if baseline_values:
        avg = sum(baseline_values) / len(baseline_values)
        log(f"Baseline complete. Average: {avg:.0f}")
        return avg
    return None

def main():
    print(f"\n{'='*60}")
    print(f"  🧠 BCI QUALITY INSPECTION — TRAINING DATA COLLECTION")
    print(f"  Brain-Controlled Product Approve/Reject System")
    print(f"{'='*60}")
    print(f"  Relaxed (Class 0) = APPROVE — product passes through")
    print(f"  Focused (Class 1) = REJECT  — motor pushes product off")
    print(f"{'='*60}")
    print(f"\n📋 INSTRUCTIONS:")
    print(f"  1. Place EEG electrode properly on forehead")
    print(f"  2. Ensure good contact (minimal movement)")
    print(f"  3. Follow the prompts for each mental state")
    print(f"  4. Try to maintain consistent state throughout")
    print(f"\n{'='*60}\n")
    
    log("System starting up...")
    log(f"Serial config: {COM_PORT} @ {BAUD_RATE} baud")
    
    # Quick test connection
    try:
        test_ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=2)
        test_ser.close()
        log("✅ Serial port accessible")
    except:
        log(f"❌ Cannot open {COM_PORT}. Check connection and port number.")
        return
    
    # Check existing data
    class_0, class_1, vals_0, vals_1 = check_existing_data()
    
    # Determine collection strategy
    target_per_class = 1500  # Aim for 1500 samples per class
    
    if class_0 < target_per_class and class_1 < target_per_class:
        log(f"Both classes need more data. Will collect both.")
        collect_both = True
    elif class_0 < class_1:
        log(f"Class 0 (Approve/Relaxed) needs more data.")
        collect_both = False
        collect_which = 0
    elif class_1 < class_0:
        log(f"Class 1 (Reject/Focused) needs more data.")
        collect_both = False
        collect_which = 1
    else:
        log(f"Classes are balanced. Collecting more of both.")
        collect_both = True
    
    input("\n>>> Press Enter to begin data collection...")
    
    if collect_both:
        # Collect Relaxed (Approve) data
        print("\n" + "🔥"*30)
        print("   NOW COLLECTING: RELAXED STATE (APPROVE)")
        print("🔥"*30)
        input(">>> Press Enter when ready to relax...")
        collect_data_for_state(
            state_name="approve_relaxed", 
            state_label=0, 
            duration=45,  # Longer sessions for better data
            samples_per_session=4
        )
        
        print("\n" + "⚡"*30)
        print("   NOW COLLECTING: FOCUSED STATE (REJECT)")
        print("⚡"*30)
        input(">>> Press Enter when ready to focus...")
        collect_data_for_state(
            state_name="reject_focused", 
            state_label=1, 
            duration=45,
            samples_per_session=4
        )
    else:
        # Collect only the needed class
        state = "approve_relaxed" if collect_which == 0 else "reject_focused"
        label = collect_which
        emoji = "🔥" if label == 0 else "⚡"
        
        print(f"\n{emoji*30}")
        print(f"   NOW COLLECTING: {state.upper()}")
        print(emoji*30)
        input(">>> Press Enter when ready...")
        collect_data_for_state(
            state_name=state, 
            state_label=label, 
            duration=45,
            samples_per_session=4
        )
    
    # Final stats
    log("Running final data check...")
    class_0_final, class_1_final, _, _ = check_existing_data()
    
    print(f"\n{'='*60}")
    log(f"🎉 DATA COLLECTION SESSION COMPLETE!")
    log(f"   Final Class 0 (Approve): {class_0_final:,}")
    log(f"   Final Class 1 (Reject) : {class_1_final:,}")
    log(f"   Grand Total            : {class_0_final + class_1_final:,}")
    
    if class_0_final > 1000 and class_1_final > 1000:
        log(f"✅ Dataset is ready for training!")
    else:
        log(f"⚠ Consider collecting more data (aim for 1000+ per class)")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()