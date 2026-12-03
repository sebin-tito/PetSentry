#include <Arduino.h>
#include "esp_camera.h"
#include "img_converters.h"
#include <WiFi.h>
#include <driver/i2s.h>

// ===== YOUR CAMERA PINS =====
#define XCLK_GPIO_NUM    15
#define SIOD_GPIO_NUM     4
#define SIOC_GPIO_NUM     5

#define Y2_GPIO_NUM      11
#define Y3_GPIO_NUM       9
#define Y4_GPIO_NUM       8
#define Y5_GPIO_NUM      10
#define Y6_GPIO_NUM      12
#define Y7_GPIO_NUM      18
#define Y8_GPIO_NUM      17
#define Y9_GPIO_NUM      16

#define VSYNC_GPIO_NUM    6
#define HREF_GPIO_NUM     7
#define PCLK_GPIO_NUM    13

#define PWDN_GPIO_NUM    -1
#define RESET_GPIO_NUM   -1

// ===== INMP441 PINS (I2S_NUM_1) =====
#define I2S_WS           1
#define I2S_SCK          20
#define I2S_SD           21
#define I2S_PORT         I2S_NUM_1
#define I2S_SAMPLE_RATE  16000

// ===== WIFI =====
#include "secrets.h"

WiFiServer server(80);
bool mic_ok = false;

bool initMicrophone() {
  const i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = I2S_SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = 256,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  const i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  if (i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL) != ESP_OK) {
    Serial.println("MIC FAILED: driver install");
    return false;
  }

  if (i2s_set_pin(I2S_PORT, &pin_config) != ESP_OK) {
    Serial.println("MIC FAILED: pin config");
    return false;
  }

  i2s_zero_dma_buffer(I2S_PORT);
  Serial.println("MIC OK");
  return true;
}

void logMicSampleIfReady() {
  if (!mic_ok) return;

  static unsigned long last_print = 0;
  int32_t sample = 0;
  size_t bytes_read = 0;

  // Non-blocking read so camera & Wi-Fi stay responsive
  esp_err_t res = i2s_read(I2S_PORT, &sample, sizeof(sample), &bytes_read, 0);
  if (res == ESP_OK && bytes_read == sizeof(sample)) {
    if (millis() - last_print >= 100) {
      last_print = millis();
      int32_t clean_sample = sample >> 8;
      Serial.print("MIC: ");
      Serial.println(clean_sample);
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(2000);

  // CAMERA
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;

  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_RGB565;

  config.frame_size = FRAMESIZE_XGA;
  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

  Serial.println("Starting camera...");

  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("CAMERA FAILED");
    return;
  }

  Serial.println("CAMERA OK");

  // INMP441 MICROPHONE
  mic_ok = initMicrophone();

  // WIFI
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting WiFi");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("WIFI CONNECTED");

  Serial.print("OPEN THIS IP IN LAPTOP: ");
  Serial.println(WiFi.localIP());

  server.begin();
}

void loop() {
  logMicSampleIfReady();

  WiFiClient client = server.available();

  if (!client) {
    return;
  }

  // Wait for browser request
  unsigned long timeout = millis();

  while (client.connected() && !client.available()) {
    logMicSampleIfReady();
    if (millis() - timeout > 3000) {
      client.stop();
      return;
    }
    delay(1);
  }

  // Read request
  String request = client.readStringUntil('\r');
  client.readStringUntil('\n');

  // ===== WEB PAGE =====
  if (request.indexOf("GET / ") >= 0) {

    client.println("HTTP/1.1 200 OK");
    client.println("Content-Type: text/html");
    client.println("Connection: close");
    client.println();

    client.println("<html>");
    client.println("<head><title>ESP32-S3 GC2145</title></head>");
    client.println("<body>");
    client.println("<h2>ESP32-S3 GC2145 Live Feed</h2>");
    client.println("<img src=\"/stream\" width=\"640\">");
    client.println("</body>");
    client.println("</html>");

    delay(10);
    client.stop();
    return;
  }

  // ===== VIDEO STREAM =====
  if (request.indexOf("GET /stream") >= 0) {

    client.println("HTTP/1.1 200 OK");
    client.println("Content-Type: multipart/x-mixed-replace; boundary=frame");
    client.println("Cache-Control: no-cache");
    client.println("Connection: close");
    client.println();

    while (client.connected()) {
      logMicSampleIfReady();

      camera_fb_t *fb = esp_camera_fb_get();

      if (!fb) {
        Serial.println("FRAME FAILED");
        break;
      }

      uint8_t *jpg_buf = NULL;
      size_t jpg_len = 0;

      bool converted = frame2jpg(
        fb,
        60,
        &jpg_buf,
        &jpg_len
      );

      esp_camera_fb_return(fb);

      if (!converted) {
        Serial.println("JPEG CONVERSION FAILED");
        break;
      }

      client.println("--frame");
      client.println("Content-Type: image/jpeg");
      client.print("Content-Length: ");
      client.println(jpg_len);
      client.println();

      client.write(jpg_buf, jpg_len);
      client.println();

      free(jpg_buf);

      delay(50);
    }

    client.stop();
  }
}