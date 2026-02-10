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
#define PUSH_SPEED 255           // Full speed to push product off
#define RETRACT_SPEED 200        // Slightly slower retract

// Motor Timing (milliseconds) - Slowed for testing
#define PUSH_DURATION 1500       // Time to fully extend rack
#define RETRACT_DURATION 1500    // Time to fully retract rack
#define SETTLE_DELAY 1000        // Pause between push and retract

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

// ==================== SETUP ====================
void setup() {
  Serial.begin(BAUD_RATE);
  
  // Pin setup
  pinMode(MOTOR_ENABLE, OUTPUT);
  pinMode(MOTOR_IN1, OUTPUT);
  pinMode(MOTOR_IN2, OUTPUT);
  pinMode(LED_INDICATOR, OUTPUT); // Use built-in LED for visual feedback
  
  stopMotor();
  
  // Blink LED 3 times to signal reset
  for(int i=0; i<3; i++) {
    digitalWrite(LED_INDICATOR, HIGH);
    delay(100);
    digitalWrite(LED_INDICATOR, LOW);
    delay(100);
  }
  
  // Startup log - Verbose for manual debugging
  Serial.println("\n\n");
  Serial.println("========================================");
  Serial.println("  BCI QUALITY INSPECTION — ARDUINO");
  Serial.println("========================================");
  Serial.println("[BOOT] Arduino Uno initialized");
  Serial.print("[BOOT] Serial set to: "); Serial.print(BAUD_RATE); Serial.println(" baud");
  Serial.print("[BOOT] EEG Input Pin: A"); Serial.println(EEG_INPUT_PIN - A0);
  Serial.print("[BOOT] Motor Pins: ENA=D"); Serial.print(MOTOR_ENABLE);
  Serial.print(" IN1=D"); Serial.print(MOTOR_IN1);
  Serial.print(" IN2=D"); Serial.println(MOTOR_IN2);
  Serial.println("[BOOT] Motor Configuration:");
  Serial.print("   -> Push Speed: "); Serial.println(PUSH_SPEED);
  Serial.print("   -> Retract Speed: "); Serial.println(RETRACT_SPEED);
  Serial.print("   -> Push Duration: "); Serial.print(PUSH_DURATION); Serial.println("ms");
  Serial.print("   -> Retract Duration: "); Serial.print(RETRACT_DURATION); Serial.println("ms");
  Serial.print("[BOOT] Sample Rate: "); Serial.print(SAMPLE_RATE); Serial.println(" Hz");
  
  // Test EEG reading briefly
  int testVal = analogRead(EEG_INPUT_PIN);
  Serial.print("[BOOT] Test EEG Read: "); Serial.println(testVal);
  if(testVal == 0 || testVal == 1023) {
    Serial.println("[WARN] EEG value is 0 or 1023! Check connections.");
  } else {
    Serial.println("[BOOT] EEG signal detected.");
  }
  
  Serial.println("[BOOT] System ready. Streaming EEG data...");
  Serial.println("ARDUINO_READY");
  Serial.println("RACK_STATE: HOME");
  Serial.println("========================================");
  
  // Final long LED blink
  digitalWrite(LED_INDICATOR, HIGH);
  delay(1000);
  digitalWrite(LED_INDICATOR, LOW);
}

// ==================== MAIN LOOP ====================
void loop() {
  handleEEGSampling();
  handleRackStateMachine();
  checkSerialCommands();
}

// ==================== EEG SAMPLING ====================
void handleEEGSampling() {
  unsigned long now = micros();
  if (now - lastSampleTime >= sampleInterval) {
    lastSampleTime = now;
    int eegValue = analogRead(EEG_INPUT_PIN);
    Serial.println(eegValue);
    totalEEGSamples++;
    
    // Blink LED briefly every 512 samples (approx 1 sec)
    if (totalEEGSamples % 512 == 0) {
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
      break;
      
    case RACK_PUSHING:
      if (elapsed >= PUSH_DURATION) {
        stopMotor();
        rackState = RACK_SETTLING;
        stateStartTime = now;
        Serial.println("[MOTOR] Push complete — rack extended");
        Serial.println("RACK: PUSH_COMPLETE");
      }
      break;
      
    case RACK_SETTLING:
      if (elapsed >= SETTLE_DELAY) {
        startRetract();
        rackState = RACK_RETRACTING;
        stateStartTime = now;
        Serial.println("[MOTOR] Retracting rack...");
        Serial.println("RACK: RETRACTING");
      }
      break;
      
    case RACK_RETRACTING:
      if (elapsed >= RETRACT_DURATION) {
        stopMotor();
        rackState = RACK_HOME;
        Serial.println("[MOTOR] Cycle complete — rack at HOME");
        Serial.print("[STATS] Approved: "); Serial.print(approvedCount);
        Serial.print(" | Rejected: "); Serial.println(rejectedCount);
        Serial.println("RACK: HOME");
        Serial.println("READY_FOR_NEXT");
      }
      break;
  }
}

// ==================== MOTOR ACTIONS ====================
void startPush() {
  digitalWrite(MOTOR_IN1, HIGH);
  digitalWrite(MOTOR_IN2, LOW);
  analogWrite(MOTOR_ENABLE, PUSH_SPEED);
  Serial.println("[MOTOR] Forward >> PUSH");
}

void startRetract() {
  digitalWrite(MOTOR_IN1, LOW);
  digitalWrite(MOTOR_IN2, HIGH);
  analogWrite(MOTOR_ENABLE, RETRACT_SPEED);
  Serial.println("[MOTOR] Reverse << RETRACT");
}

void stopMotor() {
  // Brake briefly then release
  digitalWrite(MOTOR_IN1, HIGH);
  digitalWrite(MOTOR_IN2, HIGH);
  delay(30);
  digitalWrite(MOTOR_IN1, LOW);
  digitalWrite(MOTOR_IN2, LOW);
  analogWrite(MOTOR_ENABLE, 0);
}

// ==================== SERIAL COMMANDS ====================
void checkSerialCommands() {
  if (Serial.available() <= 0) return;
  
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  
  if (cmd.length() == 0) return;
  
  Serial.print("[CMD] Received: '"); Serial.print(cmd); Serial.println("'");
  
  // --- REJECT: Trigger rack push-retract cycle ---
  if (cmd == "MOTOR_REJECT" || cmd == "REJECT") {
    if (rackState == RACK_HOME) {
      rejectedCount++;
      Serial.println("[ACTION] ❌ REJECT — Starting rack push cycle");
      rackState = RACK_PUSHING;
      stateStartTime = millis();
      startPush();
      Serial.println("RACK: PUSHING");
      Serial.print("REJECTED_COUNT:"); Serial.println(rejectedCount);
    } else {
      Serial.println("[WARN] BUSY — Rack cycle in progress!");
    }
  }
  
  // --- APPROVE: No motor action ---
  else if (cmd == "APPROVE") {
    approvedCount++;
    Serial.println("[ACTION] ✅ APPROVE — Product passes");
    Serial.println("APPROVED");
    Serial.print("APPROVED_COUNT:"); Serial.println(approvedCount);
  }
  
  // --- TEST MOTOR ---
  else if (cmd == "TEST_PUSH") {
    Serial.println("[TEST] Manual Push...");
    startPush();
    delay(1000);
    stopMotor();
    Serial.println("[TEST] Done.");
  }
  else if (cmd == "TEST_RETRACT") {
    Serial.println("[TEST] Manual Retract...");
    startRetract();
    delay(1000);
    stopMotor();
    Serial.println("[TEST] Done.");
  }
  
  // --- EMERGENCY STOP ---
  else if (cmd == "STOP" || cmd == "STOP_ALL") {
    Serial.println("[EMERGENCY] ⛔ STOP!");
    stopMotor();
    rackState = RACK_HOME;
    Serial.println("EMERGENCY_STOP");
  }
  
  // --- STATUS ---
  else if (cmd == "STATUS") {
    Serial.println("=== SYSTEM STATUS ===");
    Serial.print("State: "); 
    if(rackState == RACK_HOME) Serial.println("HOME");
    else Serial.println("BUSY");
    Serial.print("Approve Count: "); Serial.println(approvedCount);
    Serial.print("Reject Count: "); Serial.println(rejectedCount);
    Serial.print("Total Samples: "); Serial.println(totalEEGSamples);
    Serial.print("Current EEG: "); Serial.println(analogRead(EEG_INPUT_PIN));
    Serial.println("=====================");
  }
}