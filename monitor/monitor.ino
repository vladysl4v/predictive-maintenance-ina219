#include <Chirale_TensorFlowLite.h>
#include <Wire.h>
#include <U8g2lib.h>
#include <Adafruit_INA219.h>
#include <ESP32Servo.h>
#include <math.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "model.h"

#define SDA_PIN   8
#define SCL_PIN   9
#define SERVO_PIN 10

const unsigned long SAMPLE_MS = 25;   // 40hz
const unsigned long SERVO_MS  = 8;
const unsigned long PAUSE_MS  = 300;
const unsigned long OLED_MS   = 200;

const int MIN_ANGLE = 10;
const int MAX_ANGLE = 170;

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
bool modelReady = false;

constexpr int kTensorArenaSize = 96 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

constexpr int kSampleLength = 80;
constexpr int kNumClasses   = 2;
constexpr int kInferStride  = 40;

const int GRAPH_W     = 128;
const int WIN_START_X = GRAPH_W - kSampleLength;
const float MAX_MA    = 750.0f;

float history[GRAPH_W] = {0.0f};
float latest_mA = 0.0f;
int samplesCollected = 0;
int samplesSinceInfer = 0;

bool hasPrediction = false;
int predictedClass = 0;
float probNotOk = 0.0f;
unsigned long lastInferWallMs = 0;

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

void setup() {
  Serial.begin(115200);
  Serial.setTxTimeoutMs(0);

  myServo.setPeriodHertz(50);
  myServo.attach(SERVO_PIN, 600, 2300);
  myServo.write(pos);

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  Wire.setTimeOut(50);

  u8g2.begin();
  if (!ina219.begin()) {
    u8g2.clearBuffer();
    u8g2.setFont(u8g2_font_6x10_tr);
    u8g2.drawStr(0, 20, "INA219 not found!");
    u8g2.sendBuffer();
    while (true);
  }

  tflite::InitializeTarget();

  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("wrong schema version");
    return;
  }

  static tflite::MicroMutableOpResolver<6> resolver;
  if (resolver.AddPad() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk ||
      resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddTranspose() != kTfLiteOk ||
      resolver.AddMean() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk) {
    Serial.println("ops failed");
    return;
  }

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("arena too small");
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
  modelReady = true;

  Serial.printf("Model ready (%u bytes used)\n", (unsigned)interpreter->arena_used_bytes());
}

void runInference() {
  if (!modelReady) return;

  for (int i = 0; i < kSampleLength; i++) {
    input->data.f[i] = (history[WIN_START_X + i] - g_norm_mean) / g_norm_std;
  }

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("invoke failed");
    return;
  }

  int predicted = (output->data.f[1] > output->data.f[0]) ? 1 : 0;

  float m = max(output->data.f[0], output->data.f[1]);
  float e0 = expf(output->data.f[0] - m);
  float e1 = expf(output->data.f[1] - m);
  probNotOk = e1 / (e0 + e1);

  predictedClass = predicted;
  hasPrediction = true;
  lastInferWallMs = millis();

  Serial.printf("Predicted: %s (p=%.3f)\n", predicted == 1 ? "FAULT" : "OK", probNotOk);
}

int mapY(float mA) {
  float c = constrain(mA, 0.0f, MAX_MA);
  return 61 - (int)((c / MAX_MA) * 44.0f);
}

void drawOled() {
  u8g2.clearBuffer();
  u8g2.setFont(u8g2_font_6x10_tr);

  if (!modelReady) {
    u8g2.setDrawColor(1);
    u8g2.drawStr(2, 10, "MODEL INIT ERR");
    u8g2.drawHLine(0, 13, 128);
  } else if (hasPrediction && predictedClass == 1) {
    u8g2.setDrawColor(1);
    u8g2.drawBox(0, 0, 128, 13);
    u8g2.setDrawColor(0);
    u8g2.setCursor(2, 10);
    u8g2.print("FAULT ");
    u8g2.print((int)(probNotOk * 100.0f + 0.5f));
    u8g2.print("%");
    u8g2.setCursor(86, 10);
    u8g2.print((int)latest_mA);
    u8g2.print("mA");
    u8g2.setDrawColor(1);
  } else {
    u8g2.setDrawColor(1);
    u8g2.setCursor(2, 10);
    if (!hasPrediction) {
      u8g2.print("INIT ");
      u8g2.print(samplesCollected);
      u8g2.print("/");
      u8g2.print(kSampleLength);
    } else {
      u8g2.print("OK ");
      u8g2.print((int)((1.0f - probNotOk) * 100.0f + 0.5f));
      u8g2.print("%");
    }
    u8g2.setCursor(86, 10);
    u8g2.print((int)latest_mA);
    u8g2.print("mA");
    u8g2.drawHLine(0, 13, 128);
  }

  // 2s window box
  for (int y = 15; y < 63; y += 3) u8g2.drawPixel(WIN_START_X, y);
  u8g2.drawHLine(WIN_START_X, 15, GRAPH_W - WIN_START_X);
  u8g2.drawVLine(WIN_START_X, 15, 3);
  u8g2.drawVLine(GRAPH_W - 1, 15, 3);
  u8g2.drawHLine(WIN_START_X, 63, GRAPH_W - WIN_START_X);
  u8g2.drawVLine(WIN_START_X, 61, 3);
  u8g2.drawVLine(GRAPH_W - 1, 61, 3);

  u8g2.setFont(u8g2_font_4x6_tr);
  u8g2.drawStr(WIN_START_X + 3, 22, "WIN 2s");
  if (hasPrediction && (millis() - lastInferWallMs < 250)) {
    u8g2.drawBox(123, 17, 3, 3);
  }

  for (int x = 1; x < GRAPH_W; x++) {
    int y1 = mapY(history[x - 1]);
    int y2 = mapY(history[x]);
    u8g2.drawLine(x - 1, y1, x, y2);
    if (x >= WIN_START_X) {
      u8g2.drawLine(x - 1, max(16, y1 - 1), x, max(16, y2 - 1));
    }
  }

  u8g2.sendBuffer();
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

    for (int i = 0; i < GRAPH_W - 1; i++) history[i] = history[i + 1];
    history[GRAPH_W - 1] = latest_mA;

    if (samplesCollected < kSampleLength) {
      samplesCollected++;
    } else {
      samplesSinceInfer++;
      if (samplesSinceInfer >= kInferStride) {
        samplesSinceInfer = 0;
        runInference();
      }
    }
  }

  if (now - lastOled >= OLED_MS && (now - lastServo) > 2) {
    lastOled = now;
    drawOled();
  }
}
