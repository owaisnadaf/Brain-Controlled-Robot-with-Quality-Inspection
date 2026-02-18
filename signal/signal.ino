/*
 * Brain-Controlled Quality Inspection System - Arduino Code
 * Controls: BioAmp EXG Pill (EEG) + L298N Motor Driver + Rack & Pinion
 * 
 * ==================== PIN CONNECTIONS ====================
 * Arduino Uno    ->   Component
 * ─────────────────────────────────────────────────────────
 * A0             ->   BioAmp EXG Pill OUTPUT (EEG signal)
 * D7             ->   L298N IN2  (Motor Direction 2)
 * D8             ->   L298N IN1  (Motor Direction 1)
 * D9             ->   L298N ENA  (PWM Speed Control)
 * 5V             ->   BioAmp EXG Pill VCC
 * GND            ->   BioAmp EXG Pill GND, L298N GND
 * 
 * L298N Module:
 * 12V Input      ->   12V Power Supply (+)
 * GND            ->   12V Power Supply (-) + Arduino GND
 * OUT1           ->   Gear Motor Terminal 1
 * OUT2           ->   Gear Motor Terminal 2
 * 
 * BioAmp EXG Pill:
 * VCC            ->   Arduino 5V
 * GND            ->   Arduino GND
 * OUT            ->   Arduino A0
 * ─────────────────────────────────────────────────────────
 * 
 * Quality Inspection Logic:
 *   APPROVE (Relaxed) = No motor action, product passes on belt
 *   REJECT  (Focused) = Motor pushes rack forward, then auto-retracts
 */

// ==================== CONFIGURATION ====================
#define SAMPLE_RATE 512          // Must match Python config
#define BAUD_RATE 115200         // Must match Python config
#define EEG_INPUT_PIN A0         // BioAmp connected here
#define LED_INDICATOR 13         // Built-in LED on Arduino Uno

// L298N Motor Driver Pins
#define MOTOR_ENABLE 9           // PWM speed control (ENA)
#define MOTOR_IN1 8              // Direction pin 1
#define MOTOR_IN2 7              // Direction pin 2

// Motor Speed (0-255 PWM)
#define PUSH_SPEED 200           // Slightly reduced for smoother operation
#define RETRACT_SPEED 180        // Slightly slower retract

// Motor Timing (milliseconds)
#define PUSH_DURATION 1200       // Reduced for faster response
#define RETRACT_DURATION 1200    // Reduced for faster response
#define SETTLE_DELAY 500         // Reduced pause

// Debug mode - set to 0 to disable debug messages
#define DEBUG_MODE 1

// ==================== STATE MACHINE ====================
enum RackState {
  RACK_HOME,         // Rack retracted, ready
  RACK_PUSHING,      // Rack extending
  RACK_SETTLING,     // Pause at full extension
  RACK_RETRACTING    // Rack pulling back
};

// ==================== GLOBAL VARIABLES ====================
unsigned long lastSampleTime = 0;
unsigned long sampleInterval = 1000000 / SAMPLE_RATE;  // microseconds

RackState rackState = RACK_HOME;
unsigned long stateStartTime = 0;

unsigned long approvedCount = 0;
unsigned long rejectedCount = 0;
unsigned long totalEEGSamples = 0;

// For signal quality monitoring
int lastEEGValue = 0;
int minEEG = 1023;
int maxEEG = 0;
unsigned long lastStatusTime = 0;
#define STATUS_INTERVAL 5000  // Report status every 5 seconds

// ==================== SETUP ====================
void setup() {
  Serial.begin(BAUD_RATE);
  
  // Pin setup
  pinMode(MOTOR_ENABLE, OUTPUT);
  pinMode(MOTOR_IN1, OUTPUT);
  pinMode(MOTOR_IN2, OUTPUT);
  pinMode(LED_INDICATOR, OUTPUT);
  
  stopMotor();
  
  // Signal Arduino is ready
  Serial.println("ARDUINO_READY");
  delay(100);
  
  if (DEBUG_MODE) {
    Serial.println("========================================");
    Serial.println("BCI QUALITY INSPECTION — ARDUINO v2");
    Serial.println("========================================");
    Serial.print("Sample Rate: "); Serial.print(SAMPLE_RATE); Serial.println(" Hz");
    Serial.print("Push Duration: "); Serial.print(PUSH_DURATION); Serial.println("ms");
    Serial.print("Motor Pins: ENA=9, IN1=8, IN2=7");
    Serial.println("\n========================================");
  }
  
  // LED blink to show ready
  for(int i=0; i<2; i++) {
    digitalWrite(LED_INDICATOR, HIGH);
    delay(100);
    digitalWrite(LED_INDICATOR, LOW);
    delay(100);
  }
}

// ==================== MAIN LOOP ====================
void loop() {
  handleEEGSampling();
  handleRackStateMachine();
  checkSerialCommands();
  reportStatus();
}

// ==================== EEG SAMPLING ====================
void handleEEGSampling() {
  unsigned long now = micros();
  if (now - lastSampleTime >= sampleInterval) {
    lastSampleTime = now;
    int eegValue = analogRead(EEG_INPUT_PIN);
    
    // Simple moving average for stability (optional)
    // eegValue = (eegValue + lastEEGValue) / 2;
    
    Serial.println(eegValue);
    totalEEGSamples++;
    
    // Track range for signal quality
    if (eegValue < minEEG) minEEG = eegValue;
    if (eegValue > maxEEG) maxEEG = eegValue;
    
    lastEEGValue = eegValue;
    
    // Blink LED for visual feedback (heartbeat)
    if (totalEEGSamples % SAMPLE_RATE == 0) {
      digitalWrite(LED_INDICATOR, !digitalRead(LED_INDICATOR));
    }
  }
}

// ==================== RACK & PINION STATE MACHINE ====================
void handleRackStateMachine() {
  unsigned long now = millis();
  unsigned long elapsed = now - stateStartTime;
  
  switch (rackState) {
    
    case RACK_HOME:
      // Nothing to do
      break;
      
    case RACK_PUSHING:
      if (elapsed >= PUSH_DURATION) {
        stopMotor();
        rackState = RACK_SETTLING;
        stateStartTime = now;
        if (DEBUG_MODE) {
          Serial.println("RACK: PUSH_COMPLETE");
        }
      }
      break;
      
    case RACK_SETTLING:
      if (elapsed >= SETTLE_DELAY) {
        startRetract();
        rackState = RACK_RETRACTING;
        stateStartTime = now;
        if (DEBUG_MODE) {
          Serial.println("RACK: RETRACTING");
        }
      }
      break;
      
    case RACK_RETRACTING:
      if (elapsed >= RETRACT_DURATION) {
        stopMotor();
        rackState = RACK_HOME;
        if (DEBUG_MODE) {
          Serial.println("RACK: HOME");
          Serial.println("READY_FOR_NEXT");
        }
      }
      break;
  }
}

// ==================== MOTOR ACTIONS ====================
void startPush() {
  digitalWrite(MOTOR_IN1, HIGH);
  digitalWrite(MOTOR_IN2, LOW);
  analogWrite(MOTOR_ENABLE, PUSH_SPEED);
  if (DEBUG_MODE) {
    Serial.println("MOTOR: PUSHING");
  }
}

void startRetract() {
  digitalWrite(MOTOR_IN1, LOW);
  digitalWrite(MOTOR_IN2, HIGH);
  analogWrite(MOTOR_ENABLE, RETRACT_SPEED);
  if (DEBUG_MODE) {
    Serial.println("MOTOR: RETRACTING");
  }
}

void stopMotor() {
  // Quick brake
  digitalWrite(MOTOR_IN1, HIGH);
  digitalWrite(MOTOR_IN2, HIGH);
  delay(20);
  digitalWrite(MOTOR_IN1, LOW);
  digitalWrite(MOTOR_IN2, LOW);
  analogWrite(MOTOR_ENABLE, 0);
  if (DEBUG_MODE) {
    Serial.println("MOTOR: STOPPED");
  }
}

// ==================== SERIAL COMMANDS ====================
void checkSerialCommands() {
  if (Serial.available() <= 0) return;
  
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  
  if (cmd.length() == 0) return;
  
  if (DEBUG_MODE) {
    Serial.print("CMD: "); Serial.println(cmd);
  }
  
  // --- REJECT: Trigger rack push-retract cycle ---
  if (cmd == "MOTOR_REJECT" || cmd == "REJECT") {
    if (rackState == RACK_HOME) {
      rejectedCount++;
      rackState = RACK_PUSHING;
      stateStartTime = millis();
      startPush();
      Serial.println("RACK: PUSHING");
      Serial.print("REJECTED:"); Serial.println(rejectedCount);
    } else {
      Serial.println("RACK: BUSY");
    }
  }
  
  // --- APPROVE: No motor action ---
  else if (cmd == "APPROVE") {
    approvedCount++;
    Serial.println("APPROVED");
    Serial.print("APPROVED:"); Serial.println(approvedCount);
  }
  
  // --- TEST MOTOR COMMANDS ---
  else if (cmd == "TEST_PUSH") {
    startPush();
    delay(1000);
    stopMotor();
    Serial.println("TEST_PUSH_DONE");
  }
  else if (cmd == "TEST_RETRACT") {
    startRetract();
    delay(1000);
    stopMotor();
    Serial.println("TEST_RETRACT_DONE");
  }
  
  // --- EMERGENCY STOP ---
  else if (cmd == "STOP" || cmd == "STOP_ALL") {
    stopMotor();
    rackState = RACK_HOME;
    Serial.println("EMERGENCY_STOP");
  }
  
  // --- STATUS REQUEST ---
  else if (cmd == "STATUS") {
    Serial.println("=== STATUS ===");
    Serial.print("State: ");
    switch(rackState) {
      case RACK_HOME: Serial.println("HOME"); break;
      case RACK_PUSHING: Serial.println("PUSHING"); break;
      case RACK_SETTLING: Serial.println("SETTLING"); break;
      case RACK_RETRACTING: Serial.println("RETRACTING"); break;
    }
    Serial.print("Approved: "); Serial.println(approvedCount);
    Serial.print("Rejected: "); Serial.println(rejectedCount);
    Serial.print("EEG Range: "); Serial.print(minEEG); Serial.print("-"); Serial.println(maxEEG);
    Serial.print("Last EEG: "); Serial.println(lastEEGValue);
    Serial.println("=============");
  }
  
  // --- RESET COUNTERS ---
  else if (cmd == "RESET") {
    approvedCount = 0;
    rejectedCount = 0;
    minEEG = 1023;
    maxEEG = 0;
    Serial.println("COUNTERS_RESET");
  }
  
  // --- TOGGLE DEBUG MODE ---
  else if (cmd == "DEBUG") {
    #ifdef DEBUG_MODE
      #undef DEBUG_MODE
      #define DEBUG_MODE 0
    #else
      #define DEBUG_MODE 1
    #endif
    Serial.print("DEBUG_MODE="); Serial.println(DEBUG_MODE);
  }
}

// ==================== STATUS REPORTING ====================
void reportStatus() {
  unsigned long now = millis();
  
  // Report signal quality every 5 seconds
  if (DEBUG_MODE && now - lastStatusTime > STATUS_INTERVAL) {
    lastStatusTime = now;
    
    int range = maxEEG - minEEG;
    Serial.print("SIGNAL: range="); Serial.print(range);
    Serial.print(" last="); Serial.print(lastEEGValue);
    Serial.print(" samples="); Serial.println(totalEEGSamples);
    
    // Signal quality indicator
    if (range < 50) {
      Serial.println("SIGNAL_QUALITY: POOR (check electrodes)");
    } else if (range < 200) {
      Serial.println("SIGNAL_QUALITY: GOOD");
    } else {
      Serial.println("SIGNAL_QUALITY: HIGH VARIATION");
    }
    
    // Reset range for next period
    minEEG = 1023;
    maxEEG = 0;
  }
}