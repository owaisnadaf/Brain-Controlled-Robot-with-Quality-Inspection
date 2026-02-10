import serial
import csv
import time
import datetime
import os

COM_PORT = 'COM3'
BAUD_RATE = 115200

def log(msg):
    """Print a timestamped log message"""
    timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{timestamp}] {msg}")

def collect_data_for_state(state_name, state_label, duration=30, samples_per_session=5):
    """
    Collect EEG data for a specific mental state and append to sample.csv
    
    Quality Inspection Mapping:
        Label 0 = Relaxed = APPROVE (product passes)
        Label 1 = Focused = REJECT  (motor pushes product off)
    
    Args:
        state_name: Name of the mental state (e.g., 'approve_relaxed', 'reject_focused')
        state_label: Numeric label (0 = approve/relaxed, 1 = reject/focused)
        duration: Seconds per session
        samples_per_session: Number of sessions to run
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
            log("INSTRUCTION: Close your eyes, breathe slowly, stay RELAXED")
            log("Think: 'This product is APPROVED, let it pass'")
        else:
            log("INSTRUCTION: Focus hard, concentrate intensely")
            log("Think: 'This product is REJECTED, push it off'")
        
        log("Get ready in...")
        for i in range(5, 0, -1):
            print(f"   ⏳ {i}...")
            time.sleep(1)
        
        log("▶ START! Maintain the mental state NOW!")
        
        session_start = time.time()
        session_samples = 0
        last_progress = -1
        
        # Open file in append mode — preserves all existing data
        with open('sample.csv', 'a', newline='') as csvfile:
            log(f"Opened sample.csv in append mode")
            
            while time.time() - session_start < duration:
                try:
                    data = ser.readline().decode("latin-1").strip()
                    values = data.split(',')
                    
                    if len(values) > 0 and values[0].isdigit():
                        eeg_value = values[0]
                        csvfile.write(f"{eeg_value},{state_label}\n")
                        session_samples += 1
                        total_samples += 1
                    
                    # Progress every 5 seconds
                    elapsed = int(time.time() - session_start)
                    if elapsed % 5 == 0 and elapsed > 0 and elapsed != last_progress:
                        last_progress = elapsed
                        remaining = duration - elapsed
                        log(f"  ⏱ {elapsed}s elapsed | {session_samples} samples | {remaining}s remaining")
                        
                except Exception as e:
                    log(f"  ⚠ Read error: {e}")
                    continue
        
        log(f"✅ Session {session + 1} complete!")
        log(f"   Samples this session : {session_samples}")
        log(f"   Total samples so far : {total_samples}")
        
        # Break between sessions
        if session < samples_per_session - 1:
            log("Take a 10-second break. Relax your mind...")
            for i in range(10, 0, -1):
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
                for line in lines:
                    stripped = line.strip()
                    if stripped:
                        parts = stripped.split(',')
                        if len(parts) == 2:
                            if parts[1] == '0':
                                class_0 += 1
                            elif parts[1] == '1':
                                class_1 += 1
                            else:
                                invalid += 1
                        else:
                            invalid += 1
                
                total = class_0 + class_1
                print(f"\n{'='*60}")
                print(f"  📊 EXISTING TRAINING DATA SUMMARY")
                print(f"{'='*60}")
                log(f"  Class 0 (Relaxed / APPROVE) : {class_0:>10,} samples")
                log(f"  Class 1 (Focused / REJECT)  : {class_1:>10,} samples")
                log(f"  Total valid samples         : {total:>10,} samples")
                if invalid > 0:
                    log(f"  ⚠ Invalid/skipped lines     : {invalid:>10,}")
                
                # Balance check
                if total > 0:
                    ratio_0 = class_0 / total * 100
                    ratio_1 = class_1 / total * 100
                    log(f"  Balance: Class 0 = {ratio_0:.1f}% | Class 1 = {ratio_1:.1f}%")
                    if abs(ratio_0 - 50) > 10:
                        log(f"  ⚠ WARNING: Data is imbalanced! Consider collecting more of the minority class.")
                    else:
                        log(f"  ✅ Data is well balanced")
                
                print(f"{'='*60}\n")
                return class_0, class_1
                
    except FileNotFoundError:
        log("📝 sample.csv not found. Creating new empty file...")
        open('sample.csv', 'w').close()
        log("Created empty sample.csv")
        return 0, 0
    
    return 0, 0

def main():
    print(f"\n{'='*60}")
    print(f"  🧠 BCI QUALITY INSPECTION — TRAINING DATA COLLECTION")
    print(f"  Brain-Controlled Product Approve/Reject System")
    print(f"{'='*60}")
    print(f"  Relaxed (Class 0) = APPROVE — product passes through")
    print(f"  Focused (Class 1) = REJECT  — motor pushes product off")
    print(f"{'='*60}")
    
    log("System starting up...")
    log(f"Serial config: {COM_PORT} @ {BAUD_RATE} baud")
    
    # Check existing data
    class_0, class_1 = check_existing_data()
    
    # Determine what to collect
    if class_0 < class_1:
        log(f"Class 0 (Approve/Relaxed) has fewer samples. Collecting more...")
        input("\n>>> Press Enter to collect APPROVE (Relaxed) data [Label 0]...")
        collect_data_for_state(
            state_name="approve_relaxed", 
            state_label=0, 
            duration=30,
            samples_per_session=3
        )
    elif class_1 < class_0:
        log(f"Class 1 (Reject/Focused) has fewer samples. Collecting more...")
        input("\n>>> Press Enter to collect REJECT (Focused) data [Label 1]...")
        collect_data_for_state(
            state_name="reject_focused", 
            state_label=1, 
            duration=30,
            samples_per_session=3
        )
    else:
        # Balanced or empty — collect both
        log("Data is balanced or empty. Collecting both classes...")
        
        input("\n>>> Press Enter to collect APPROVE (Relaxed) data [Label 0]...")
        collect_data_for_state(
            state_name="approve_relaxed", 
            state_label=0, 
            duration=30,
            samples_per_session=3
        )
        
        input("\n>>> Press Enter to collect REJECT (Focused) data [Label 1]...")
        collect_data_for_state(
            state_name="reject_focused", 
            state_label=1, 
            duration=30,
            samples_per_session=3
        )
    
    # Final stats
    log("Running final data check...")
    class_0_final, class_1_final = check_existing_data()
    
    print(f"\n{'='*60}")
    log(f"🎉 DATA COLLECTION SESSION COMPLETE!")
    log(f"   Final Class 0 (Approve): {class_0_final:,}")
    log(f"   Final Class 1 (Reject) : {class_1_final:,}")
    log(f"   Grand Total            : {class_0_final + class_1_final:,}")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()