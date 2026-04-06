/*
 * COMPLETE BRAIN-CONTROLLED QUALITY INSPECTION SYSTEM - UI VERSION
 * Controls: 
 *   - BioAmp EXG Pill (EEG) for brain signal detection
 *   - Conveyor Belt Motor (continuous running)
 *   - Rejection Rack Motor (fires on REJECT command)
 * 
 * UPDATED: Fixed timing (1400ms retract) and added REJECTION_DONE signal
 * 
 * ==================== PIN CONNECTIONS ====================
 * ARDUINO UNO    ->    L298N MOTOR DRIVER (Channel A - Conveyor)
 * ─────────────────────────────────────────────────────────
 * D5             ->    ENA  (Conveyor speed)
 * D6             ->    IN1  (Conveyor direction)
 * D7             ->    IN2  (Conveyor direction)
 * 
 * ARDUINO UNO    ->    L298N MOTOR DRIVER (Channel B - Rejection)
 * ─────────────────────────────────────────────────────────
 * D9             ->    ENB  (Rejection speed)
 * D8             ->    IN3  (Rejection direction)
 * D10            ->    IN4  (Rejection direction)
 * 
 * L298N OUTPUTS  ->    MOTORS
 * ─────────────────────────────────────────────────────────
 * OUT1 + OUT2    ->    Conveyor Belt Motor
 * OUT3 + OUT4    ->    Rejection Rack Motor
 * 
 * L298N POWER    ->    POWER SUPPLY
 * ─────────────────────────────────────────────────────────
 * +12V           ->    12V Power Supply (+)
 * GND            ->    12V Power Supply (-)
 * 
 * BIOAMP EXG PILL ->   ARDUINO
 * ─────────────────────────────────────────────────────────
 * VCC            ->    5V
 * GND            ->    GND
 * OUT            ->    A0
 * 
 * GROUND CONNECTIONS:
 * Arduino GND    ->    L298N GND
 * 12V Supply GND ->    L298N GND
 * 
 * ==================== SYSTEM LOGIC ====================
 * - Conveyor runs on command from Python
 * - EEG sampled at 512Hz and sent to Python
 * - Python detects mental state:
 *   - APPROVE (Relaxed) = No action, product passes
 *   - REJECT (Focused) = Trigger rejection mechanism
 * - Rejection mechanism: Push (1.2s) → Settle (0.5s) → Retract (1.4s)
 * - REJECTION_DONE signal sent when rack returns home
 */

// ==================== CONFIGURATION ====================
#define SAMPLE_RATE 512          // Must match Python config
#define BAUD_RATE 115200         // Must match Python config
#define EEG_INPUT_PIN A0         // BioAmp connected here
#define LED_INDICATOR 13         // Built-in LED on Arduino Uno

// ==================== CONVEYOR MOTOR (Channel A) ====================
#define CONVEYOR_ENA 5           // PWM speed control (ENA)
#define CONVEYOR_IN1 6           // Direction pin 1 (IN1)
#define CONVEYOR_IN2 7           // Direction pin 2 (IN2)
#define CONVEYOR_SPEED 255       // Default speed (MAX)

// ==================== REJECTION MOTOR (Channel B) ====================
#define REJECT_ENB 9             // PWM speed control (ENB)
#define REJECT_IN3 8             // Direction pin 1 (IN3)
#define REJECT_IN4 10            // Direction pin 2 (IN4)

// Rejection Motor Speed (0-255 PWM)
#define PUSH_SPEED 200           // Speed when pushing rack forward
#define RETRACT_SPEED 180        // Speed when retracting rack

// Rejection Motor Timing (milliseconds)
#define PUSH_DURATION 1200       // Rack extension time (1.2s)
#define RETRACT_DURATION 1400    // Rack retraction time (1.4s) - FIXED!
#define SETTLE_DELAY 500         // Pause at full extension (0.5s)

// Total rejection cycle: 1200 + 500 + 1400 = 3100ms (3.1s)

// Debug mode (set to 0 to disable debug messages for better performance)
#define DEBUG_MODE 1

// ==================== STATE MACHINE ====================
enum RackState {
  RACK_HOME,         // Rack retracted, ready
  RACK_PUSHING,      // Rack extending
  RACK_SETTLING,     // Pause at full extension
  RACK_RETRACTING    // Rack pulling back
};

// ==================== GLOBAL VARIABLES ====================
// EEG timing
unsigned long lastSampleTime = 0;
unsigned long sampleInterval = 1000000 / SAMPLE_RATE;  // microseconds

// Rejection state machine
RackState rackState = RACK_HOME;
unsigned long stateStartTime = 0;
bool rejectionCompleted = false;  // Flag to track completion

// Counters
unsigned long approvedCount = 0;
unsigned long rejectedCount = 0;
unsigned long totalEEGSamples = 0;

// Signal quality monitoring
int lastEEGValue = 0;
int minEEG = 1023;
int maxEEG = 0;
unsigned long lastStatusTime = 0;
#define STATUS_INTERVAL 5000  // Report status every 5 seconds

// Conveyor state
bool conveyorRunning = false;
int conveyorCurrentSpeed = CONVEYOR_SPEED;

// ==================== SETUP ====================
void setup() {
  Serial.begin(BAUD_RATE);
  
  // Initialize CONVEYOR motor pins (Channel A)
  pinMode(CONVEYOR_ENA, OUTPUT);
  pinMode(CONVEYOR_IN1, OUTPUT);
  pinMode(CONVEYOR_IN2, OUTPUT);
  
  // Initialize REJECTION motor pins (Channel B)
  pinMode(REJECT_ENB, OUTPUT);
  pinMode(REJECT_IN3, OUTPUT);
  pinMode(REJECT_IN4, OUTPUT);
  
  pinMode(LED_INDICATOR, OUTPUT);
  
  // Set conveyor direction FORWARD (default)
  digitalWrite(CONVEYOR_IN1, HIGH);
  digitalWrite(CONVEYOR_IN2, LOW);
  
  // Start with motors OFF
  analogWrite(CONVEYOR_ENA, 0);
  stopRejectionMotor();
  
  // Signal Arduino is ready
  Serial.println("ARDUINO_READY");
  Serial.println("BCI_SYSTEM_READY");
  Serial.println("✅ BCI SYSTEM WITH CONVEYOR - UI VERSION");
  Serial.println("Commands: CONVEYOR_START, CONVEYOR_STOP, CONVEYOR_SPEED_XXX, MOTOR_REJECT, APPROVE, STATUS");
  delay(100);
  
  if (DEBUG_MODE) {
    Serial.println("========================================");
    Serial.println("BCI QUALITY INSPECTION — WITH CONVEYOR");
    Serial.println("========================================");
    Serial.print("Sample Rate: "); Serial.print(SAMPLE_RATE); Serial.println(" Hz");
    Serial.print("Push Duration: "); Serial.print(PUSH_DURATION); Serial.println("ms");
    Serial.print("Settle Delay: "); Serial.print(SETTLE_DELAY); Serial.println("ms");
    Serial.print("Retract Duration: "); Serial.print(RETRACT_DURATION); Serial.println("ms");
    Serial.print("Total Cycle: "); Serial.print(PUSH_DURATION + SETTLE_DELAY + RETRACT_DURATION); Serial.println("ms");
    Serial.println("Conveyor: ENA=5, IN1=6, IN2=7");
    Serial.println("Rejection: ENB=9, IN3=8, IN4=10");
    Serial.println("========================================");
  }
  
  // LED blink to show ready (3 fast blinks for UI version)
  for(int i=0; i<3; i++) {
    digitalWrite(LED_INDICATOR, HIGH);
    delay(100);
    digitalWrite(LED_INDICATOR, LOW);
    delay(100);
  }
  
  Serial.println("READY_FOR_COMMANDS");
}

// ==================== MAIN LOOP ====================
void loop() {
  handleEEGSampling();          // Read and send EEG data
  handleRackStateMachine();     // Update rejection mechanism state
  checkSerialCommands();        // Process incoming commands
  reportStatus();               // Periodic status updates
}

// ==================== EEG SAMPLING ====================
void handleEEGSampling() {
  unsigned long now = micros();
  if (now - lastSampleTime >= sampleInterval) {
    lastSampleTime = now;
    int eegValue = analogRead(EEG_INPUT_PIN);
    
    // Send raw EEG value (Python will filter)
    Serial.println(eegValue);
    totalEEGSamples++;
    
    // Track range for signal quality
    if (eegValue < minEEG) minEEG = eegValue;
    if (eegValue > maxEEG) maxEEG = eegValue;
    
    lastEEGValue = eegValue;
    
    // Blink LED for visual feedback (heartbeat - every 512 samples = 1 second)
    if (totalEEGSamples % SAMPLE_RATE == 0) {
      digitalWrite(LED_INDICATOR, !digitalRead(LED_INDICATOR));
    }
  }
}

// ==================== REJECTION RACK STATE MACHINE ====================
void handleRackStateMachine() {
  unsigned long now = millis();
  unsigned long elapsed = now - stateStartTime;
  
  switch (rackState) {
    
    case RACK_HOME:
      // Check if we just completed a rejection cycle
      if (rejectionCompleted) {
        rejectionCompleted = false;
        // Send completion signal to Python
        Serial.println("REJECTION_DONE");
        if (DEBUG_MODE) {
          Serial.println("RACK: REJECTION_CYCLE_COMPLETE");
        }
      }
      break;
      
    case RACK_PUSHING:
      if (elapsed >= PUSH_DURATION) {
        stopRejectionMotor();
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
        stopRejectionMotor();
        rackState = RACK_HOME;
        rejectionCompleted = true;  // Flag for completion signal
        if (DEBUG_MODE) {
          Serial.println("RACK: HOME");
          Serial.println("READY_FOR_NEXT");
        }
      }
      break;
  }
}

// ==================== REJECTION MOTOR ACTIONS ====================
void startPush() {
  digitalWrite(REJECT_IN3, HIGH);
  digitalWrite(REJECT_IN4, LOW);
  analogWrite(REJECT_ENB, PUSH_SPEED);
  if (DEBUG_MODE) {
    Serial.println("REJECT:MOTOR_PUSHING");
  }
}

void startRetract() {
  digitalWrite(REJECT_IN3, LOW);
  digitalWrite(REJECT_IN4, HIGH);
  analogWrite(REJECT_ENB, RETRACT_SPEED);
  if (DEBUG_MODE) {
    Serial.println("REJECT:MOTOR_RETRACTING");
  }
}

void stopRejectionMotor() {
  digitalWrite(REJECT_IN3, LOW);
  digitalWrite(REJECT_IN4, LOW);
  analogWrite(REJECT_ENB, 0);
  if (DEBUG_MODE) {
    // Commented to reduce serial traffic during normal operation
    // Serial.println("REJECT:MOTOR_STOPPED");
  }
}

// ==================== CONVEYOR MOTOR ACTIONS ====================
void startConveyor() {
  analogWrite(CONVEYOR_ENA, conveyorCurrentSpeed);
  conveyorRunning = true;
  Serial.println("CONVEYOR:RUNNING");
  digitalWrite(LED_INDICATOR, HIGH);
}

void stopConveyor() {
  analogWrite(CONVEYOR_ENA, 0);
  conveyorRunning = false;
  Serial.println("CONVEYOR:STOPPED");
  digitalWrite(LED_INDICATOR, LOW);
}

void setConveyorSpeed(int speed) {
  speed = constrain(speed, 0, 255);
  conveyorCurrentSpeed = speed;
  
  // If conveyor is running, update speed immediately
  if (conveyorRunning) {
    analogWrite(CONVEYOR_ENA, conveyorCurrentSpeed);
  }
  
  Serial.print("CONVEYOR:SPEED_SET_TO ");
  Serial.println(conveyorCurrentSpeed);
}

// ==================== SERIAL COMMANDS ====================
void checkSerialCommands() {
  if (Serial.available() <= 0) return;
  
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  
  if (cmd.length() == 0) return;
  
  if (DEBUG_MODE) {
    // Only print in debug mode to reduce serial traffic
    // Serial.print("CMD: "); Serial.println(cmd);
  }
  
  // --- REJECT: Trigger rack push-retract cycle ---
  if (cmd == "MOTOR_REJECT" || cmd == "REJECT") {
    if (rackState == RACK_HOME) {
      rejectedCount++;
      rackState = RACK_PUSHING;
      stateStartTime = millis();
      startPush();
      Serial.println("RACK:PUSHING");
      Serial.print("REJECTED:"); Serial.println(rejectedCount);
    } else {
      Serial.println("RACK:BUSY");
    }
  }
  
  // --- APPROVE: No motor action, just log ---
  else if (cmd == "APPROVE") {
    approvedCount++;
    Serial.println("APPROVED");
    Serial.print("APPROVED:"); Serial.println(approvedCount);
  }
  
  // --- CONVEYOR CONTROL COMMANDS ---
  else if (cmd == "CONVEYOR_START") {
    startConveyor();
  }
  else if (cmd == "CONVEYOR_STOP") {
    stopConveyor();
  }
  else if (cmd.startsWith("CONVEYOR_SPEED_")) {
    String speedStr = cmd.substring(15);
    int speed = speedStr.toInt();
    setConveyorSpeed(speed);
  }
  
  // --- TEST REJECTION MOTOR COMMANDS ---
  else if (cmd == "TEST_PUSH") {
    startPush();
    delay(1000);
    stopRejectionMotor();
    Serial.println("TEST_PUSH_DONE");
  }
  else if (cmd == "TEST_RETRACT") {
    startRetract();
    delay(1000);
    stopRejectionMotor();
    Serial.println("TEST_RETRACT_DONE");
  }
  else if (cmd == "TEST_CYCLE") {
    if (rackState == RACK_HOME) {
      rackState = RACK_PUSHING;
      stateStartTime = millis();
      startPush();
      Serial.println("TEST_CYCLE_STARTED");
    }
  }
  
  // --- EMERGENCY STOP ---
  else if (cmd == "STOP" || cmd == "STOP_ALL") {
    stopRejectionMotor();
    stopConveyor();
    rackState = RACK_HOME;
    rejectionCompleted = false;
    Serial.println("EMERGENCY_STOP_ALL_MOTORS_STOPPED");
  }
  
  // --- STATUS REQUEST ---
  else if (cmd == "STATUS") {
    Serial.println("=== STATUS ===");
    Serial.print("Rack State: ");
    switch(rackState) {
      case RACK_HOME: Serial.println("HOME"); break;
      case RACK_PUSHING: Serial.println("PUSHING"); break;
      case RACK_SETTLING: Serial.println("SETTLING"); break;
      case RACK_RETRACTING: Serial.println("RETRACTING"); break;
    }
    Serial.print("Conveyor: "); Serial.println(conveyorRunning ? "RUNNING" : "STOPPED");
    Serial.print("Conveyor Speed: "); Serial.println(conveyorCurrentSpeed);
    Serial.print("Approved: "); Serial.println(approvedCount);
    Serial.print("Rejected: "); Serial.println(rejectedCount);
    Serial.print("EEG Samples: "); Serial.println(totalEEGSamples);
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
      Serial.println("DEBUG_MODE=0 (disabled)");
    #else
      #define DEBUG_MODE 1
      Serial.println("DEBUG_MODE=1 (enabled)");
    #endif
  }
  
  // --- HELP ---
  else if (cmd == "HELP") {
    Serial.println("=== AVAILABLE COMMANDS ===");
    Serial.println("CONVEYOR_START - Start conveyor belt");
    Serial.println("CONVEYOR_STOP - Stop conveyor belt");
    Serial.println("CONVEYOR_SPEED_XXX - Set speed (0-255)");
    Serial.println("MOTOR_REJECT - Trigger rejection mechanism");
    Serial.println("APPROVE - Log approval");
    Serial.println("STATUS - Display system status");
    Serial.println("STOP - Emergency stop all motors");
    Serial.println("RESET - Reset counters");
    Serial.println("TEST_PUSH - Test push motor (1s)");
    Serial.println("TEST_RETRACT - Test retract motor (1s)");
    Serial.println("TEST_CYCLE - Test full rejection cycle");
    Serial.println("HELP - Show this menu");
    Serial.println("==========================");
  }
}

// ==================== STATUS REPORTING ====================
void reportStatus() {
  unsigned long now = millis();
  
  // Report signal quality every 5 seconds (only in debug mode)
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
      Serial.println("SIGNAL_QUALITY: HIGH_VARIATION");
    }
    
    // Reset range for next period
    minEEG = 1023;
    maxEEG = 0;
  }
}