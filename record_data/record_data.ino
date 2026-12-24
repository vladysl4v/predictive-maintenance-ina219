#include <Wire.h>
#include <U8g2lib.h>
#include <Adafruit_INA219.h>
#include <ESP32Servo.h>

#define SDA_PIN 8
#define SCL_PIN 9
#define SERVO_PIN 10

const unsigned long SAMPLE_MS = 25;   // 40hz
const unsigned long SERVO_MS  = 8;
const unsigned long PAUSE_MS  = 300;
const unsigned long OLED_MS   = 200;  // 5hz screen

const int MIN_ANGLE = 10;
const int MAX_ANGLE = 170;

const int GRAPH_W = 128;
const float MAX_MA = 1000.0;
float history[GRAPH_W];
float latest_mA = 0.0;
float peak_mA = 0.0;

int pos = MIN_ANGLE;
int stepDir = 1;
bool isPaused = false;
unsigned long pauseStart = 0;

unsigned long lastSample = 0;
unsigned long lastServo  = 0;
unsigned long lastOled   = 0;

U8G2_SH1106_128X64_NONAME_F_HW_I2C u8g2(U8G2_R0, U8X8_PIN_NONE);
Adafruit_INA219 ina219;
Servo myServo;

void drawOled() {
  u8g2.clearBuffer();
  u8g2.setFont(u8g2_font_5x8_tr);
  u8g2.setCursor(0, 9);
  u8g2.print((int)latest_mA);
  u8g2.print("mA");

  u8g2.setCursor(40, 9);
  u8g2.print("Pk:");
  u8g2.print((int)peak_mA);

  u8g2.setCursor(82, 9);
  u8g2.print("Mx:");
  u8g2.print((int)MAX_MA);

  u8g2.drawHLine(0, 12, 128);

  for (int x = 1; x < GRAPH_W; x++) {
    int y1 = 63 - (int)((history[x - 1] / MAX_MA) * 50.0);
    int y2 = 63 - (int)((history[x] / MAX_MA) * 50.0);
    u8g2.drawLine(x - 1, y1, x, y2);
  }
  u8g2.sendBuffer();
}

void setup() {
  Serial.begin(115200);
  Serial.setTxTimeoutMs(0);

  // motor first
  myServo.setPeriodHertz(50);
  myServo.attach(SERVO_PIN, 600, 2300);
  myServo.write(pos);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  u8g2.begin();

  if (!ina219.begin()) {
    u8g2.clearBuffer();
    u8g2.setFont(u8g2_font_6x10_tr);
    u8g2.drawStr(0, 20, "INA219 not found!");
    u8g2.sendBuffer();
    while (true);
  }

  Serial.println("ms,current_mA");
}

void loop() {
  unsigned long now = millis();

  if (isPaused) {
    if (now - pauseStart >= PAUSE_MS) {
      isPaused = false;
      lastServo = now;
    }
  } else if (now - lastServo >= SERVO_MS) {
    lastServo = now;
    pos += stepDir;
    if (pos >= MAX_ANGLE) {
      pos = MAX_ANGLE;
      stepDir = -1;
      isPaused = true;
      pauseStart = now;
    } else if (pos <= MIN_ANGLE) {
      pos = MIN_ANGLE;
      stepDir = 1;
      isPaused = true;
      pauseStart = now;
    }
    myServo.write(pos);
  }

  if (now - lastSample >= SAMPLE_MS) {
    lastSample = now;
    latest_mA = ina219.getCurrent_mA();
    if (latest_mA > peak_mA) peak_mA = latest_mA;

    Serial.print(now);
    Serial.print(",");
    Serial.println(latest_mA, 2);

    for (int i = 0; i < GRAPH_W - 1; i++) history[i] = history[i + 1];
    history[GRAPH_W - 1] = constrain(latest_mA, 0.0f, MAX_MA);
  }

  if (now - lastOled >= OLED_MS && (now - lastServo) > 2) {
    lastOled = now;
    drawOled();
  }
}
