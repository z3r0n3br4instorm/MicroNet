#include <Arduino.h>
#include "nn.h"
#include <SPIFFS.h>
#include <Wire.h> 
#include <LiquidCrystal_I2C.h>
#include <ESP32Servo.h>


NeuralNetwork* nn;
unsigned long lastPrintTime = 0;
long duration, inches, cm;
long backDuration, backInches, backCm;
const int pingPin = 27;
const int backPingPin = 14;
VectorXf output;

int LCD_SDA_PIN = 22;
int LCD_SCL_PIN = 21;

int in1 = 25;
int in2 = 33;
int in3 = 32;
int in4 = 26;

const int servoPin = 13;
Servo myservo;

const int VERY_NEAR_THRESHOLD = 10;
const int NORMAL_THRESHOLD = 30;       

enum DistanceCategory {
  VERY_NEAR = 0,
  NORMAL = 1,
  FAR = 2
};

TaskHandle_t Task1;
TaskHandle_t Task2;

const char* WEIGHTS_FILE = "/nn_weights.dat";
int currentAction = -1;
const float MIN_REWARD_FACTOR = 0.1;
const float REWARD_DECAY_RATE = 0.5; // Increased decay rate for more effective penalty
// Action repetition counters
unsigned long actionCounters[3] = {0, 0, 0}; // For forward, backward, turn
const unsigned long ACTION_REPETITION_THRESHOLD = 200; // Lower threshold to apply penalty sooner
float repetitionPenaltyFactor = 1.0;

LiquidCrystal_I2C lcd(0x27,16,2);

void sensors(void * pvParameters);
void action(void * pvParameters);

void directionControl() {
  digitalWrite(in1, HIGH);
  digitalWrite(in2, LOW);
  digitalWrite(in3, HIGH);
  digitalWrite(in4, LOW);
  delay(2000);

  digitalWrite(in1, LOW);
  digitalWrite(in2, HIGH);
  digitalWrite(in3, LOW);
  digitalWrite(in4, HIGH);
  delay(2000);

  digitalWrite(in1, LOW);
  digitalWrite(in2, LOW);
  digitalWrite(in3, LOW);
  digitalWrite(in4, LOW);
}


void setup() {
  Serial.begin(115200);
  delay(1000);
  
  Wire.begin(LCD_SDA_PIN, LCD_SCL_PIN);

  pinMode(in1, OUTPUT);
  pinMode(in2, OUTPUT);
  pinMode(in3, OUTPUT);
  pinMode(in4, OUTPUT);
  
  digitalWrite(in1, LOW);
  digitalWrite(in2, LOW);
  digitalWrite(in3, LOW);
  digitalWrite(in4, LOW);

  myservo.attach(servoPin);
  myservo.write(0);

  lcd.init();
  lcd.backlight();
  lcd.setCursor(0,0);
  lcd.print("MicroNet 1.0v");
  lcd.setCursor(0,1);
  lcd.print("Initializing...");

  directionControl();
  
  nn = new NeuralNetwork(2, 1, 6, 3);
  nn->displayNetworkInfo();
  nn->build_nn();
  nn->initWeightStorage();
  
  // Loading weights
  
  // if (!nn->loadWeights(WEIGHTS_FILE)) {
  //   Serial.println("Using neural network with random weights...");
  //   nn->saveWeights(WEIGHTS_FILE);
  // } else {
  //   Serial.println("Neural network weights loaded from storage.");
  // }
  
  VectorXf input(2);
  input << 0.5, 0.5;
  
  Serial.println("Running feedforward with test input:");
  output = nn->feedForward(input);
  
  Serial.print("Output: [");
  for (int i = 0; i < output.size(); i++) {
    Serial.print(output(i));
    if (i < output.size() - 1) {
      Serial.print(", ");
    }
  }
  Serial.println("]");

  xTaskCreatePinnedToCore(
    sensors,
    "SensorsTask",
    10000,
    NULL,
    1,
    &Task1,
    0);

  delay(500);

  xTaskCreatePinnedToCore(
    action,
    "ActionTask",
    10000,
    NULL,
    1,
    &Task2,
    1);

  Serial.println("Tasks started on both cores");
}

long microsecondsToInches(long microseconds) {
  // https://www.parallax.com/package/ping-ultrasonic-distance-sensor-downloads/
  return microseconds / 74 / 2;
}

long microsecondsToCentimeters(long microseconds) {
  // The speed of sound is 340 m/s or 29 microseconds per centimeter.
  // The ping travels out and back, so to find the distance of the object we
  // take half of the distance travelled.
  return microseconds / 29 / 2;
}

void sensors(void * pvParameters) {  
  Serial.println("Sensor task running on core " + String(xPortGetCoreID()));
  
  for (;;) {
    // Front sensor measurement
    pinMode(pingPin, OUTPUT);
    digitalWrite(pingPin, LOW);
    delayMicroseconds(2);
    digitalWrite(pingPin, HIGH);
    delayMicroseconds(5);
    digitalWrite(pingPin, LOW);

    pinMode(pingPin, INPUT);
    duration = pulseIn(pingPin, HIGH);

    inches = microsecondsToInches(duration);
    cm = microsecondsToCentimeters(duration);

    pinMode(backPingPin, OUTPUT);
    digitalWrite(backPingPin, LOW);
    delayMicroseconds(2);
    digitalWrite(backPingPin, HIGH);
    delayMicroseconds(5);
    digitalWrite(backPingPin, LOW);

    pinMode(backPingPin, INPUT);
    backDuration = pulseIn(backPingPin, HIGH);

    backInches = microsecondsToInches(backDuration);
    backCm = microsecondsToCentimeters(backDuration);

    // Determine the category based on the distance
    String category;
    if (cm <= VERY_NEAR_THRESHOLD) {
      category = "Very Near";
    } else if (cm <= NORMAL_THRESHOLD) {
      category = "Normal";
    } else {
      category = "Far";
    }

    // Serial.print("Core ");
    // Serial.print(xPortGetCoreID());
    // Serial.print(": ");
    // Serial.print(inches);
    // Serial.print("in, ");
    // Serial.print(cm);
    // Serial.print("cm - ");
    // Serial.print(category);
    // Serial.println();

    delay(50);
  }
}

void action(void * pvParameters) {
  Serial.println("Action task running on core " + String(xPortGetCoreID()));
  
  unsigned long lastSaveTime = millis();  // Track when we last saved weights
  unsigned long lastCounterResetTime = millis(); // Track when we last reset counters
  const unsigned long COUNTER_RESET_INTERVAL = 3600000; // Reset counters every hour (3600000 ms)
  
  for(;;) {
    unsigned long currentTime = millis();

    // Run neural network training every 100 millis
    if (currentTime - lastPrintTime >= 50) {
      lastPrintTime = currentTime;
      
      // Use the ultrasonic sensor readings as input
      // Normalize the distances to 0-1 range (assume max distance is 400cm)
      const float MAX_DISTANCE = 400.0;
      float normalizedFrontDistance = constrain(cm, 0, MAX_DISTANCE) / MAX_DISTANCE;
      float normalizedBackDistance = constrain(backCm, 0, MAX_DISTANCE) / MAX_DISTANCE;
      
      // Create input vector with normalized distances from both sensors
      VectorXf input(2);
      input << normalizedFrontDistance, normalizedBackDistance;
      
      // Feed the input to the neural network
      Serial.println("\nCore " + String(xPortGetCoreID()) + ": Running feedforward with distance inputs:");
      Serial.print("Input: [");
      Serial.print(normalizedFrontDistance);
      Serial.print(", ");
      Serial.print(normalizedBackDistance);
      Serial.print("] (Front: ");
      Serial.print(cm);
      Serial.print("cm, Back: ");
      Serial.print(backCm);
      Serial.println("cm)");
      
      // Get network's prediction
      VectorXf output = nn->feedForward(input);
      
      // Print the network's output
      Serial.print("Output: [");
      for (int i = 0; i < output.size(); i++) {
        Serial.print(output(i));
        if (i < output.size() - 1) {
          Serial.print(", ");
        }
      }
      Serial.println("]");
      
      // Determine the predicted category (index of maximum value)
      int predictedCategory = 0;
      float maxValue = output(0);
      for (int i = 1; i < output.size(); i++) {
        if (output(i) > maxValue) {
          maxValue = output(i);
          predictedCategory = i;
        }
      }
      
      // Display current distance
      Serial.print("Current Distance: Front=");
      Serial.print(cm);
      Serial.print("cm, Back=");
      Serial.print(backCm);
      Serial.println("cm");
      VectorXf expectedOutput = VectorXf::Zero(3);
      
      int highestOutput = 0;
      maxValue = output(0);
      for (int i = 1; i < output.size(); i++) {
        if (output(i) > maxValue) {
          maxValue = output(i);
          highestOutput = i;
        }
      }
      
      
      // Implement reward decay for repetitive actions
      float rewardFactor = 1.0;  // Default reward factor
      
      // Track current action for information only
      if (highestOutput != currentAction) {
        // Action has changed
        currentAction = highestOutput;
        Serial.println("Action changed");
      }
      
      // Increment action counter for the current action
      actionCounters[highestOutput]++;
      
      // Output current action repetition count
      Serial.print("Current action (");
      switch(highestOutput) {
        case 0: Serial.print("Forward"); break;
        case 1: Serial.print("Backward"); break;
        case 2: Serial.print("Turn"); break;
      }
      Serial.print(") repetitions: ");
      Serial.println(actionCounters[highestOutput]);
      
      // Calculate repetition penalty for each action individually
      float actionPenaltyFactors[3] = {1.0, 1.0, 1.0};
      
      for (int i = 0; i < 3; i++) {
        if (actionCounters[i] >= ACTION_REPETITION_THRESHOLD) {
          // Calculate penalty based on how much the counter exceeds the threshold
          float excessRatio = (float)(actionCounters[i] - ACTION_REPETITION_THRESHOLD) / ACTION_REPETITION_THRESHOLD;
          // Apply exponential decay with a minimum floor
          actionPenaltyFactors[i] = max(MIN_REWARD_FACTOR, exp(-excessRatio * REWARD_DECAY_RATE));
          
          if (i == highestOutput) {
            Serial.print("Action ");
            Serial.print(i);
            Serial.print(" performed ");
            Serial.print(actionCounters[i]);
            Serial.print(" times - Penalty factor: ");
            Serial.println(actionPenaltyFactors[i]);
          }
        }
      }
      
      // Store the global repetition penalty for logging
      repetitionPenaltyFactor = actionPenaltyFactors[highestOutput];
      
      // Create adjusted expected output based on repetition penalties
      // Initialize expected output with zeros
      expectedOutput = VectorXf::Zero(3);
      
      // Simplified learning approach with adjusted reward factor:
      if (cm < VERY_NEAR_THRESHOLD && highestOutput != 1 && backCm < VERY_NEAR_THRESHOLD && highestOutput != 0) {
        // Calculate adjusted reward for turning
        expectedOutput(2) = 1.0; // Turn
        Serial.println("VERY NEAR OBSTACLE DETECTED! Training to turn");
        
        // Apply reinforcement learning with adjusted reward based on repetition
        float adjustedReward = 0.9 * actionPenaltyFactors[2];
        Serial.print("Using adjusted reward for turn: ");
        Serial.println(adjustedReward);
        nn->normalized_reinforced_train(0.01, adjustedReward, expectedOutput);
      } else if (cm < VERY_NEAR_THRESHOLD && highestOutput != 1) {
        // Train to back up
        expectedOutput(1) = 1.0; // Back up
        Serial.println("CRASH DETECTED! Training to back up");
        
        // Apply reinforcement learning with adjusted reward
        float adjustedReward = 0.9 * actionPenaltyFactors[1];
        Serial.print("Using adjusted reward for backing up: ");
        Serial.println(adjustedReward);
        nn->normalized_reinforced_train(0.01, adjustedReward, expectedOutput);
      } else if (backCm < VERY_NEAR_THRESHOLD && highestOutput != 0) {
        // Train to go forward
        expectedOutput(0) = 1.0; // Forward
        Serial.println("BACK OBSTACLE DETECTED! Training to go forward");
        
        // Apply reinforcement learning with adjusted reward
        float adjustedReward = 0.9 * actionPenaltyFactors[0];
        Serial.print("Using adjusted reward for forward: ");
        Serial.println(adjustedReward);
        nn->normalized_reinforced_train(0.01, adjustedReward, expectedOutput);
      } else if (cm > 100 && backCm > 100 && highestOutput != 0) {
        // Train to go forward in clear path
        expectedOutput(0) = 1.0; // Forward
        Serial.println("Clear path detected - Providing reward for exploration");
        
        // Apply reinforcement learning with smaller base reward for this scenario
        float adjustedReward = 0.2 * actionPenaltyFactors[0];
        Serial.print("Using adjusted reward for exploration: ");
        Serial.println(adjustedReward);
        nn->normalized_reinforced_train(0.01, adjustedReward, expectedOutput);
      } else {
        if (cm < VERY_NEAR_THRESHOLD && highestOutput == 1) {
          Serial.println("- Already backing up from obstacle");
        } else if (backCm < VERY_NEAR_THRESHOLD && highestOutput == 0) {
          Serial.println("- Already moving forward from back obstacle");
        } else if (cm > 100 && backCm > 100 && highestOutput == 0) {
          Serial.println("- Already exploring clear path");
        }
      }
      
      // Use neural network outputs to control motors
      Serial.print("NN Output: Forward=");
      Serial.print(output(0));
      Serial.print(" Backward=");
      Serial.print(output(1));
      Serial.print(" Turn=");
      Serial.println(output(2));
      
      // Print action counters occasionally
      if (currentTime % 5000 < 50) { // Print every ~5 seconds
        Serial.println("=== Action Statistics ===");
        Serial.print("Forward: count=");
        Serial.print(actionCounters[0]);
        Serial.print(", penalty=");
        Serial.println(actionPenaltyFactors[0], 4);
        
        Serial.print("Backward: count=");
        Serial.print(actionCounters[1]);
        Serial.print(", penalty=");
        Serial.println(actionPenaltyFactors[1], 4);
        
        Serial.print("Turn: count=");
        Serial.print(actionCounters[2]);
        Serial.print(", penalty=");
        Serial.println(actionPenaltyFactors[2], 4);
        Serial.println("========================");
      }
      
      lcd.setCursor(0,0);
      lcd.print("MicroNet 1.0v");
      lcd.setCursor(0,1);
      lcd.print("[");
      lcd.print(output(0), 2); // Forward with 2 decimal places
      lcd.print(" ");
      lcd.print(output(1), 2); // Backward with 2 decimal places 
      lcd.print(" ");
      lcd.print(output(2), 2); // Turn with 2 decimal places
      lcd.print("]");


      
      // Motor control based on neural network output (using highestOutput determined earlier)
      switch (highestOutput) {
        case 0: // Forward
          digitalWrite(in1, LOW);
          digitalWrite(in2, HIGH);
          digitalWrite(in3, LOW);
          digitalWrite(in4, HIGH);
          Serial.println("Action: Moving forward");
          break;
          
        case 1: // Backward
          digitalWrite(in1, HIGH);
          digitalWrite(in2, LOW);
          digitalWrite(in3, HIGH);
          digitalWrite(in4, LOW);
          Serial.println("Action: Backing up");
          break;
          
        case 2: // Turn
          Serial.println("Action: Turning right");
          digitalWrite(in1, HIGH);
          digitalWrite(in2, LOW);
          digitalWrite(in3, LOW);
          digitalWrite(in4, HIGH);
          break;
      }
      
      // Save weights periodically (every 30 seconds)
      if (currentTime - lastSaveTime > 30000) {
        Serial.println("Saving neural network weights...");
        nn->saveWeights(WEIGHTS_FILE);
        lastSaveTime = currentTime;
      }
      
      // Reset action counters and penalty factors periodically
      if (currentTime - lastCounterResetTime > COUNTER_RESET_INTERVAL) {
        Serial.println("Resetting action counters and penalty factors...");
        for (int i = 0; i < 3; i++) {
          actionCounters[i] = 0; // Reset counters to 0
        }
        repetitionPenaltyFactor = 1.0; // Reset repetition penalty
        lastCounterResetTime = currentTime;
        Serial.println("All action counters and penalties have been reset");
      }
    }
    
    delay(0);
  }
}

void loop() {
  delay(1000);
}