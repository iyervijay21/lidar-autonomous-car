// Differential-drive motor controller for an L298N driver.
// Receives one command per line over serial at 115200 baud:
//   F<speed>  forward      e.g. F180
//   L<speed>  turn left    (left wheel slower, right wheel forward)
//   R<speed>  turn right
//   S000      stop
// Safety: motors stop if no valid command arrives for WATCHDOG_MS.

const uint8_t ENA = 5, IN1 = 7, IN2 = 8;    // left motor
const uint8_t ENB = 6, IN3 = 9, IN4 = 10;   // right motor
const unsigned long WATCHDOG_MS = 500;

unsigned long lastCommand = 0;
char buffer[8];
uint8_t length = 0;

void setMotor(uint8_t en, uint8_t a, uint8_t b, int speed) {
  digitalWrite(a, speed >= 0 ? HIGH : LOW);
  digitalWrite(b, speed >= 0 ? LOW : HIGH);
  analogWrite(en, constrain(abs(speed), 0, 255));
}

void drive(int left, int right) {
  setMotor(ENA, IN1, IN2, left);
  setMotor(ENB, IN3, IN4, right);
}

void stopMotors() { drive(0, 0); }

void apply(char action, int speed) {
  switch (action) {
    case 'F': drive(speed, speed); break;
    case 'L': drive(speed / 3, speed); break;
    case 'R': drive(speed, speed / 3); break;
    default:  stopMotors(); break;
  }
}

void setup() {
  uint8_t pins[] = {ENA, IN1, IN2, ENB, IN3, IN4};
  for (uint8_t i = 0; i < sizeof(pins); i++) pinMode(pins[i], OUTPUT);
  stopMotors();
  Serial.begin(115200);
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      buffer[length] = '\0';
      if (length == 4 && strchr("FLRS", buffer[0])) {
        apply(buffer[0], atoi(buffer + 1));
        lastCommand = millis();
      }
      length = 0;
    } else if (length < sizeof(buffer) - 1) {
      buffer[length++] = c;
    } else {
      length = 0;  // overlong line: drop it
    }
  }
  if (millis() - lastCommand > WATCHDOG_MS) stopMotors();
}
