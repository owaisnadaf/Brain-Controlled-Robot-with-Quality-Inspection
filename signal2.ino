/*
 * signal.ino - Simplified for Belt Marking Tests Only
 * Controls conveyor belt for marking 1-second intervals
 */

// ==================== PIN CONNECTIONS ====================
// Conveyor Motor (L298N Channel A)
#define CONVEYOR_ENA 5    // PWM speed control
#define CONVEYOR_IN1 6    // Direction pin 1
#define CONVEYOR_IN2 7    // Direction pin 2

// Built-in LED
#define LED_INDICATOR 13

// ==================== CONFIGURATION ====================
#define BAUD_RATE 115200

// Conveyor state
bool conveyorRunning = false;
int currentSpeed = 0;

// ==================== SETUP ====================
void setup() {
  Serial.begin(BAUD_RATE);
  
  // Initialize conveyor pins
  pinMode(CONVEYOR_ENA, OUTPUT);
  pinMode(CONVEYOR_IN1, OUTPUT);
  pinMode(CONVEYOR_IN2, OUTPUT);
  pinMode(LED_INDICATOR, OUTPUT);
  
  // Set direction FORWARD (default)
  digitalWrite(CONVEYOR_IN1, HIGH);
  digitalWrite(CONVEYOR_IN2, LOW);
  
  // Start with motor OFF
  analogWrite(CONVEYOR_ENA, 0);
  
  // Signal ready
  Serial.println("✅ BELT MARKING TOOL READY");
  Serial.println("Commands: CONVEYOR_START, CONVEYOR_STOP, CONVEYOR_SPEED_XXX");
  Serial.println("Example: CONVEYOR_SPEED_255 for max power");
  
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
  checkSerialCommands();
}

// ==================== SERIAL COMMANDS ====================
void checkSerialCommands() {
  if (Serial.available() <= 0) return;
  
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  
  if (cmd.length() == 0) return;
  
  Serial.print("Received: ");
  Serial.println(cmd);
  
  // --- CONVEYOR START ---
  if (cmd == "CONVEYOR_START") {
    if (!conveyorRunning) {
      // If no speed set, use max
      if (currentSpeed == 0) {
        currentSpeed = 255;
      }
      analogWrite(CONVEYOR_ENA, currentSpeed);
      conveyorRunning = true;
      Serial.println("CONVEYOR:RUNNING");
      digitalWrite(LED_INDICATOR, HIGH);
    } else {
      Serial.println("CONVEYOR:ALREADY_RUNNING");
    }
  }
  
  // --- CONVEYOR STOP ---
  else if (cmd == "CONVEYOR_STOP") {
    analogWrite(CONVEYOR_ENA, 0);
    conveyorRunning = false;
    Serial.println("CONVEYOR:STOPPED");
    digitalWrite(LED_INDICATOR, LOW);
  }
  
  // --- CONVEYOR SPEED SET ---
  else if (cmd.startsWith("CONVEYOR_SPEED_")) {
    String speedStr = cmd.substring(15); // After "CONVEYOR_SPEED_"
    int speed = speedStr.toInt();
    speed = constrain(speed, 0, 255);
    currentSpeed = speed;
    
    // If conveyor is running, update speed immediately
    if (conveyorRunning) {
      analogWrite(CONVEYOR_ENA, currentSpeed);
    }
    
    Serial.print("CONVEYOR:SPEED_SET_TO ");
    Serial.println(currentSpeed);
  }
  
  // --- STATUS CHECK ---
  else if (cmd == "STATUS") {
    Serial.print("STATUS: Conveyor=");
    Serial.print(conveyorRunning ? "RUNNING" : "STOPPED");
    Serial.print(", Speed=");
    Serial.println(currentSpeed);
  }
  
  // --- HELP ---
  else if (cmd == "HELP") {
    Serial.println("Available commands:");
    Serial.println("  CONVEYOR_START - Start motor");
    Serial.println("  CONVEYOR_STOP - Stop motor");
    Serial.println("  CONVEYOR_SPEED_XXX - Set speed (0-255)");
    Serial.println("  STATUS - Check current state");
    Serial.println("  HELP - Show this message");
  }
  
  else {
    Serial.println("ERROR: Unknown command. Type HELP for list.");
  }
}