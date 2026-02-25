# test_arduino.py
import serial
import time

ser = serial.Serial('COM3', 115200, timeout=1)
time.sleep(2)

print("Reading from Arduino for 10 seconds...")
print("Should see NUMBERS (EEG data) every 1/512 second")

start = time.time()
while time.time() - start < 10:
    line = ser.readline().decode().strip()
    if line:
        print(f"→ {line}")
    time.sleep(0.01)

ser.close()