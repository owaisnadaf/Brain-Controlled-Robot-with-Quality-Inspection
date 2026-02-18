# Copyright (c) 2024 Umang Bansal
# 
# This software is the property of Umang Bansal. All rights reserved.
# Unauthorized copying of this file, via any medium, is strictly prohibited.
# Licensed under the MIT License. See the LICENSE file for details.

import pandas as pd
import numpy as np
import os
import sys

# ==================== CONFIGURATION ====================
DATA_FILE = 'sample.csv'  # Your raw data file
TRAINING_FILE = 'training_data_ready.csv'  # Your training data file

print("\n" + "="*70)
print("  🧠 BCI DATA ANALYSIS - QUALITY INSPECTION SYSTEM")
print("="*70)

def check_file_exists(filename):
    """Check if file exists and return size"""
    if os.path.exists(filename):
        size = os.path.getsize(filename)
        print(f"   ✅ {filename} exists")
        print(f"      Size: {size:,} bytes ({size/1024:.2f} KB)")
        return True
    else:
        print(f"   ❌ {filename} not found")
        return False

def analyze_sample_csv():
    """Analyze the raw sample.csv file"""
    print(f"\n{'─'*70}")
    print("📊 ANALYZING sample.csv (RAW DATA)")
    print(f"{'─'*70}")
    
    if not check_file_exists(DATA_FILE):
        return None
    
    try:
        # Read the file
        with open(DATA_FILE, 'r') as f:
            lines = f.readlines()
        
        print(f"\n📄 File stats:")
        print(f"   Total lines: {len(lines):,}")
        
        # Analyze data format
        valid_lines = 0
        invalid_lines = 0
        class_0_count = 0
        class_1_count = 0
        eeg_values = []
        
        print(f"\n🔍 Scanning first 10 lines:")
        print(f"   {'Line #':<8} {'Content':<30}")
        print(f"   {'-'*40}")
        
        for i, line in enumerate(lines[:10]):
            line = line.strip()
            if line:
                print(f"   {i+1:<8} {line[:30]:<30}")
        
        # Process all lines
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            parts = line.split(',')
            if len(parts) == 2:
                try:
                    eeg = float(parts[0])
                    label = int(parts[1])
                    valid_lines += 1
                    eeg_values.append(eeg)
                    if label == 0:
                        class_0_count += 1
                    elif label == 1:
                        class_1_count += 1
                except:
                    invalid_lines += 1
            else:
                invalid_lines += 1
        
        print(f"\n📊 Summary:")
        print(f"   Valid lines: {valid_lines:,}")
        print(f"   Invalid lines: {invalid_lines:,}")
        print(f"   Class 0 (Relaxed/APPROVE): {class_0_count:,}")
        print(f"   Class 1 (Focused/REJECT): {class_1_count:,}")
        
        if valid_lines > 0:
            # EEG value statistics
            eeg_array = np.array(eeg_values)
            print(f"\n📈 EEG Value Statistics:")
            print(f"   Min: {eeg_array.min():.0f}")
            print(f"   Max: {eeg_array.max():.0f}")
            print(f"   Mean: {eeg_array.mean():.2f}")
            print(f"   Std Dev: {eeg_array.std():.2f}")
            
            # Quality check
            if eeg_array.std() < 10:
                print(f"\n⚠️  WARNING: Very low signal variation!")
                print(f"   This might indicate poor electrode connection.")
            elif eeg_array.std() > 200:
                print(f"\n⚠️  WARNING: Very high signal variation!")
                print(f"   This might indicate noise or movement artifacts.")
            else:
                print(f"\n✅ Signal variation looks good.")
        
        return {
            'valid': valid_lines,
            'invalid': invalid_lines,
            'class_0': class_0_count,
            'class_1': class_1_count,
            'eeg_values': eeg_values
        }
        
    except Exception as e:
        print(f"\n❌ Error analyzing {DATA_FILE}: {e}")
        return None

def analyze_training_data():
    """Analyze the training_data_ready.csv file"""
    print(f"\n{'─'*70}")
    print("📊 ANALYZING training_data_ready.csv (FEATURE DATA)")
    print(f"{'─'*70}")
    
    if not check_file_exists(TRAINING_FILE):
        return None
    
    try:
        # Read the CSV file
        df = pd.read_csv(TRAINING_FILE)
        
        print(f"\n📄 File stats:")
        print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"   Columns: {list(df.columns)}")
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"\n⚠️  Missing values found:")
            for col, val in missing[missing > 0].items():
                print(f"   {col}: {val}")
        else:
            print(f"\n✅ No missing values")
        
        # Class distribution
        if 'label' in df.columns:
            class_counts = df['label'].value_counts().sort_index()
            print(f"\n📊 Class Distribution:")
            print(f"   Class 0 (Relaxed/APPROVE): {class_counts.get(0, 0):,} samples")
            print(f"   Class 1 (Focused/REJECT): {class_counts.get(1, 0):,} samples")
            
            total = class_counts.get(0, 0) + class_counts.get(1, 0)
            if total > 0:
                p0 = class_counts.get(0, 0) / total * 100
                p1 = class_counts.get(1, 0) / total * 100
                print(f"\n   Balance: Class 0 = {p0:.1f}%, Class 1 = {p1:.1f}%")
                
                if class_counts.get(1, 0) == 0:
                    print(f"   ❌ CRITICAL: NO CLASS 1 DATA!")
                elif abs(p0 - 50) > 20:
                    print(f"   ⚠️  WARNING: Dataset is heavily imbalanced!")
                else:
                    print(f"   ✅ Dataset is well balanced")
        
        # Feature statistics
        feature_cols = [col for col in df.columns if col != 'label']
        print(f"\n📈 Feature Statistics (first 4 features):")
        
        for col in feature_cols[:4]:
            mean = df[col].mean()
            std = df[col].std()
            min_val = df[col].min()
            max_val = df[col].max()
            print(f"\n   {col}:")
            print(f"      Mean: {mean:.2f}")
            print(f"      Std:  {std:.2f}")
            print(f"      Min:  {min_val:.2f}")
            print(f"      Max:  {max_val:.2f}")
        
        return df
        
    except Exception as e:
        print(f"\n❌ Error analyzing {TRAINING_FILE}: {e}")
        return None

def check_class_balance():
    """Specifically check for the class imbalance issue"""
    print(f"\n{'─'*70}")
    print("🔍 CHECKING CLASS BALANCE")
    print(f"{'─'*70}")
    
    # Check training_data_ready.csv
    if os.path.exists(TRAINING_FILE):
        df = pd.read_csv(TRAINING_FILE)
        if 'label' in df.columns:
            class_0 = (df['label'] == 0).sum()
            class_1 = (df['label'] == 1).sum()
            
            print(f"\n📊 Training Data:")
            print(f"   Class 0 (Relaxed/APPROVE): {class_0} samples")
            print(f"   Class 1 (Focused/REJECT): {class_1} samples")
            
            if class_1 == 0:
                print(f"\n❌ PROBLEM FOUND: No Class 1 data in training file!")
                print(f"   This is why your model only predicts REJECT.")
                print(f"   The model was trained on ONLY relaxed data.")
            elif class_0 == 0:
                print(f"\n❌ PROBLEM FOUND: No Class 0 data in training file!")
            else:
                print(f"\n✅ Both classes present in training data")
    
    # Check sample.csv
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'r') as f:
            lines = f.readlines()
        
        class_0_raw = 0
        class_1_raw = 0
        
        for line in lines:
            line = line.strip()
            if line and ',' in line:
                parts = line.split(',')
                if len(parts) == 2:
                    try:
                        label = int(parts[1])
                        if label == 0:
                            class_0_raw += 1
                        elif label == 1:
                            class_1_raw += 1
                    except:
                        pass
        
        print(f"\n📊 Raw Data (sample.csv):")
        print(f"   Class 0 (Relaxed/APPROVE): {class_0_raw} samples")
        print(f"   Class 1 (Focused/REJECT): {class_1_raw} samples")

def generate_recommendations():
    """Generate recommendations based on findings"""
    print(f"\n{'─'*70}")
    print("💡 RECOMMENDATIONS")
    print(f"{'─'*70}")
    
    if os.path.exists(TRAINING_FILE):
        df = pd.read_csv(TRAINING_FILE)
        if 'label' in df.columns:
            class_1 = (df['label'] == 1).sum()
            
            if class_1 == 0:
                print("\n❌ CRITICAL: You have NO Focused/REJECT data!")
                print("\n🔧 FIX THIS BY:")
                print("   1. Run collect.py to collect Focused state data:")
                print("      python collect.py")
                print("   2. When prompted, choose to collect REJECT data")
                print("   3. Try to be in a focused state for 30 seconds")
                print("   4. Repeat 3-4 times to get enough samples")
                print("\n📝 After collecting Focused data:")
                print("   1. Run train_model.py again")
                print("   2. Then run prediction.py")
            else:
                print("\n✅ You have both classes in your data!")
                print("   Run train_model.py to retrain your model.")
    else:
        print("\n📝 No training data found. You need to:")
        print("   1. First run collect.py to collect data")
        print("   2. Then run train_model.py to train the model")
        print("   3. Finally run prediction.py")

# ==================== MAIN EXECUTION ====================
def main():
    print("\n🔍 Starting data analysis...\n")
    
    # Check if files exist
    print("📁 Checking files:")
    has_sample = check_file_exists(DATA_FILE)
    has_training = check_file_exists(TRAINING_FILE)
    
    if not has_sample and not has_training:
        print("\n❌ No data files found!")
        print("   Please run collect.py first to gather data.")
        return
    
    # Analyze sample.csv
    if has_sample:
        analyze_sample_csv()
    
    # Analyze training_data_ready.csv
    if has_training:
        analyze_training_data()
    
    # Check class balance specifically
    check_class_balance()
    
    # Generate recommendations
    generate_recommendations()
    
    print(f"\n{'='*70}")
    print("  ✅ ANALYSIS COMPLETE")
    print(f"{'='*70}\n")

if __name__ == '__main__':
    main()