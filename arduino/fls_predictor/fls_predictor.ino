// FLS displacement predictor — inference on an Arduino UNO (ATmega328P).
//
// The model tables live in flash (model.h, PROGMEM); SRAM holds only one
// firing vector.  Host sends five raw features per line:
//
//     v m c dx dy\n          (local variance, mean, contrast, previous dx/dy)
//
// The board replies with the predicted next displacement and the inference
// time in microseconds:
//
//     dx dy us\n
//
// Everything here is inference only: feature extraction from a 256x256 frame
// does not fit in 2 KB of SRAM and is done on the host (or from a 7x7 patch).

#include "model.h"

static float logits[FLS_N_RULES];

// ---------------------------------------------------------------- input line
static bool readLine(char *buf, size_t n) {
  static size_t i = 0;
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') { buf[i] = '\0'; i = 0; return true; }
    if (c != '\r' && i < n - 1) buf[i++] = c;
  }
  return false;
}

// ---------------------------------------------------------------- inference
static void predict(const float x[FLS_D], float y[2]) {
  float xz[FLS_D];
  for (int k = 0; k < FLS_D; k++) {
    float m = pgm_read_float(&FLS_XM[k]);
    float s = pgm_read_float(&FLS_XS[k]);
    xz[k] = (x[k] - m) / s;
  }

  float mx = -1e30f;
  for (int j = 0; j < FLS_N_RULES; j++) {
    float acc = 0.0f;
    for (int k = 0; k < FLS_D; k++) {
      float c = pgm_read_float(&FLS_CENTERS[j * FLS_D + k]);
      float s = pgm_read_float(&FLS_SIGMA[j * FLS_D + k]);
      float d = (xz[k] - c) / s;
      acc += d * d;
    }
    logits[j] = -0.5f * acc;
    if (logits[j] > mx) mx = logits[j];
  }

  float sum = 0.0f;
  for (int j = 0; j < FLS_N_RULES; j++) {
    logits[j] = expf(logits[j] - mx);
    sum += logits[j];
  }
  float inv = 1.0f / sum;

  y[0] = 0.0f;
  y[1] = 0.0f;
  for (int j = 0; j < FLS_N_RULES; j++) {
    float phi = logits[j] * inv;
    y[0] += phi * pgm_read_float(&FLS_W[j * 2 + 0]);
    y[1] += phi * pgm_read_float(&FLS_W[j * 2 + 1]);
  }
  for (int i = 0; i < 2; i++) {
    float m = pgm_read_float(&FLS_YM[i]);
    float s = pgm_read_float(&FLS_YS[i]);
    y[i] = y[i] * s + m;
  }
}

// ---------------------------------------------------------------------- loop
void setup() {
  Serial.begin(115200);
  Serial.print(F("READY "));
  Serial.println(F(FLS_MODEL_NAME));
}

void loop() {
  char buf[64];
  if (!readLine(buf, sizeof(buf))) return;

  float x[FLS_D];
  char *p = buf;
  bool ok = true;
  for (int k = 0; k < FLS_D; k++) {
    char *end = p;
    x[k] = strtod(p, &end);
    if (end == p) { ok = false; break; }
    p = end;
  }
  if (!ok) { Serial.println(F("ERR")); return; }

  float y[2];
  unsigned long t0 = micros();
  predict(x, y);
  unsigned long dt = micros() - t0;

  Serial.print(y[0], 4);
  Serial.print(' ');
  Serial.print(y[1], 4);
  Serial.print(' ');
  Serial.println(dt);
}
