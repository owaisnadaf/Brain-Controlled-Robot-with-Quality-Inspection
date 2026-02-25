"""
Complete Belt Tool - Test speed + Create marks
"""

import serial
import time

# Configuration
COM_PORT = 'COM3'  # Change to your Arduino port
BAUD_RATE = 115200
MAX_SPEED = 255    # MAXIMUM power (255)

def connect_arduino():
    """Connect to Arduino and set MAX power"""
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        
        # IMPORTANT: Set to MAX SPEED (255)
        ser.write(f"CONVEYOR_SPEED_{MAX_SPEED}\n".encode())
        time.sleep(0.5)
        
        print(f"✅ Connected to Arduino on {COM_PORT}")
        print(f"⚡ Motor set to MAX POWER: {MAX_SPEED} (255)")
        return ser
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        return None

def test_speed(ser):
    """Test belt at MAX POWER for different durations"""
    print("\n" + "="*50)
    print("BELT SPEED TEST - MAX POWER")
    print("="*50)
    
    # Ensure MAX power again
    ser.write(f"CONVEYOR_SPEED_{MAX_SPEED}\n".encode())
    time.sleep(0.2)
    
    while True:
        print("\n📋 Options:")
        print("   1. Run for 2 seconds")
        print("   2. Run for 5 seconds")
        print("   3. Run for 10 seconds")
        print("   4. Custom duration")
        print("   5. Back to main menu")
        
        choice = input("\nChoose option (1-5): ")
        
        if choice == '5':
            break
            
        duration = 0
        if choice == '1':
            duration = 2
        elif choice == '2':
            duration = 5
        elif choice == '3':
            duration = 10
        elif choice == '4':
            duration = float(input("Enter seconds: "))
        else:
            print("Invalid choice")
            continue
        
        print(f"\n⚡ Running belt at MAX POWER (255) for {duration} seconds...")
        input("Press Enter to start...")
        
        ser.write(b"CONVEYOR_START\n")
        
        # Countdown
        for i in range(int(duration), 0, -1):
            print(f"   {i} seconds remaining...")
            time.sleep(1)
        
        ser.write(b"CONVEYOR_STOP\n")
        print("✅ Test complete")
        
        # Ask for distance
        dist = input("\nHow far did it move? (cm, or press Enter to skip): ")
        if dist:
            speed = float(dist) / duration
            print(f"📊 Speed = {speed:.1f} cm/sec")

def mark_belt(ser):
    """Create marks on belt at MAX POWER"""
    print("\n" + "="*50)
    print("BELT MARKING - MAX POWER")
    print("="*50)
    
    # Ensure MAX power
    ser.write(f"CONVEYOR_SPEED_{MAX_SPEED}\n".encode())
    time.sleep(0.2)
    
    duration = float(input("\nHow many seconds between marks? (recommend 3-5): "))
    
    print(f"\n⏱️  Belt will run for {duration} seconds between marks at MAX POWER")
    input("\nPress Enter to start marking...")
    
    current_mark = 0
    
    try:
        while True:
            print(f"\n🎯 MARK #{current_mark}")
            
            if current_mark == 0:
                input("Place MARK 0 at start, then press Enter...")
            else:
                input(f"Press Enter to run belt at MAX POWER for {duration} seconds...")
                
                print(f"⚡ Running at MAX POWER...")
                ser.write(b"CONVEYOR_START\n")
                
                for i in range(int(duration), 0, -1):
                    print(f"   {i}s", end='\r')
                    time.sleep(1)
                
                ser.write(b"CONVEYOR_STOP\n")
                print(f"\n✏️  Place MARK {current_mark} here")
                input("Press Enter when done...")
            
            current_mark += 1
            
            if input("\nAdd another mark? (y/n): ").lower() != 'y':
                break
                
    except KeyboardInterrupt:
        print("\n\nStopped")
    
    finally:
        ser.write(b"CONVEYOR_STOP\n")
        print(f"\n✅ Created {current_mark} marks every {duration} seconds at MAX POWER")

def measure_speed(ser):
    """Measure exact belt speed at MAX POWER"""
    print("\n" + "="*50)
    print("MEASURE EXACT SPEED - MAX POWER")
    print("="*50)
    
    # Ensure MAX power
    ser.write(f"CONVEYOR_SPEED_{MAX_SPEED}\n".encode())
    time.sleep(0.2)
    
    duration = float(input("\nRun for how many seconds? (recommend 10): "))
    
    input(f"\nMark start position, then press Enter to run at MAX POWER for {duration} seconds...")
    
    ser.write(b"CONVEYOR_START\n")
    
    for i in range(int(duration), 0, -1):
        print(f"   {i}s", end='\r')
        time.sleep(1)
    
    ser.write(b"CONVEYOR_STOP\n")
    
    dist = input("\n\nMeasure distance traveled (cm): ")
    speed = float(dist) / duration
    print(f"\n📊 Belt speed at MAX POWER = {speed:.2f} cm/sec")

def main():
    print("\n" + "="*50)
    print("🔧 COMPLETE BELT TOOL - MAX POWER")
    print("   All runs at 255 PWM")
    print("="*50)
    
    ser = connect_arduino()
    if not ser:
        return
    
    while True:
        print("\n" + "="*50)
        print("MAIN MENU")
        print("="*50)
        print("1. Test belt speed (run at MAX POWER)")
        print("2. Create marks on belt (at MAX POWER)")
        print("3. Measure exact speed (at MAX POWER)")
        print("4. Exit")
        
        choice = input("\nChoose option (1-4): ")
        
        if choice == '1':
            test_speed(ser)
        elif choice == '2':
            mark_belt(ser)
        elif choice == '3':
            measure_speed(ser)
        elif choice == '4':
            break
        else:
            print("Invalid choice")
    
    ser.close()
    print("\n✅ Done. Serial closed.")

if __name__ == "__main__":
    main()