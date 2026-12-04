
#include <Arduino.h>
#include "esp_camera.h"
#include "img_converters.h"
#include <WiFi.h>
#include <driver/i2s.h>
#include "secrets.h"

// ===== CAMERA PINS =====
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

// ===== INMP441 =====
#define I2S_WS           1
#define I2S_SCK          20
#define I2S_SD           21
#define I2S_PORT         I2S_NUM_1
#define SAMPLE_RATE      16000
#define BUFFER_SIZE      256

// ===== SERIAL =====
#define SERIAL_BAUD      921600

WiFiServer server(80);

bool mic_ok = false;
bool audio_started = false;

int32_t rawSamples[BUFFER_SIZE];
int16_t pcmSamples[BUFFER_SIZE];

// Command reception
char commandBuffer[32];
int commandIndex = 0;

// =====================================================
// MICROPHONE INITIALIZATION
// =====================================================

bool initMicrophone() {

    const i2s_config_t config = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate = SAMPLE_RATE,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
        .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count = 8,
        .dma_buf_len = BUFFER_SIZE,
        .use_apll = false,
        .tx_desc_auto_clear = false,
        .fixed_mclk = 0
    };

    const i2s_pin_config_t pins = {
        .bck_io_num = I2S_SCK,
        .ws_io_num = I2S_WS,
        .data_out_num = I2S_PIN_NO_CHANGE,
        .data_in_num = I2S_SD
    };

    if (i2s_driver_install(I2S_PORT, &config, 0, NULL) != ESP_OK) {
        return false;
    }

    if (i2s_set_pin(I2S_PORT, &pins) != ESP_OK) {
        i2s_driver_uninstall(I2S_PORT);
        return false;
    }

    i2s_zero_dma_buffer(I2S_PORT);
    return true;
}

// =====================================================
// CONTINUOUS MICROPHONE TASK
// =====================================================

void microphoneTask(void *parameter) {

    while (true) {

        size_t bytesRead = 0;

        esp_err_t result = i2s_read(
            I2S_PORT,
            rawSamples,
            sizeof(rawSamples),
            &bytesRead,
            portMAX_DELAY
        );

        if (result != ESP_OK || bytesRead == 0) {
            continue;
        }

        int count = bytesRead / sizeof(int32_t);

        for (int i = 0; i < count; i++) {
            pcmSamples[i] = (int16_t)(rawSamples[i] >> 16);
        }

        // Binary signed 16-bit PCM; do not print text after this starts.
        Serial.write(
            (uint8_t *)pcmSamples,
            count * sizeof(int16_t)
        );
    }
}

// =====================================================
// WAIT FOR PYTHON START COMMAND
// =====================================================

void checkAudioCommand() {

    if (audio_started || !mic_ok) {
        return;
    }

    while (Serial.available()) {

        char c = (char)Serial.read();

        if (c == '\n' || c == '\r') {

            commandBuffer[commandIndex] = '\0';

            if (strcmp(commandBuffer, "START_AUDIO") == 0) {

                BaseType_t result = xTaskCreate(
                    microphoneTask,
                    "MicrophoneTask",
                    4096,
                    NULL,
                    2,
                    NULL
                );

                if (result == pdPASS) {
                    audio_started = true;
                } else {
                    Serial.println("AUDIO_TASK_FAILED");
                }
            }

            commandIndex = 0;
        }
        else if (commandIndex < (int)sizeof(commandBuffer) - 1) {
            commandBuffer[commandIndex++] = c;
        }
        else {
            commandIndex = 0;
        }
    }
}

// =====================================================
// CAMERA INITIALIZATION
// =====================================================

bool initCamera() {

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

    return esp_camera_init(&config) == ESP_OK;
}

// =====================================================
// SETUP
// =====================================================

void setup() {

    Serial.begin(SERIAL_BAUD);
    Serial.setTimeout(50);
    delay(2000);

    Serial.println();
    Serial.println("Starting PetSentry...");

    // Camera
    Serial.println("Starting camera...");

    if (!initCamera()) {
        Serial.println("CAMERA FAILED");
        while (true) delay(1000);
    }

    Serial.println("CAMERA OK");

    // Microphone
    mic_ok = initMicrophone();

    if (!mic_ok) {
        Serial.println("MIC FAILED");
        while (true) delay(1000);
    }

    Serial.println("MIC OK");

    // Wi-Fi
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    Serial.print("Connecting WiFi");

    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }

    Serial.println();
    Serial.println("WIFI CONNECTED");

    Serial.print("CAMERA IP: ");
    Serial.println(WiFi.localIP());

    server.begin();

    Serial.println("CAMERA SERVER READY");
    Serial.println("Waiting for Python START_AUDIO command...");

    // Python waits for this exact line before sending START_AUDIO.
    Serial.println("READY");
}

// =====================================================
// MAIN LOOP - CAMERA SERVER
// =====================================================

void loop() {

    checkAudioCommand();

    WiFiClient client = server.available();

    if (!client) {
        delay(1);
        return;
    }

    unsigned long timeout = millis();

    while (client.connected() && !client.available()) {

        checkAudioCommand();

        if (millis() - timeout > 3000) {
            client.stop();
            return;
        }

        delay(1);
    }

    String request = client.readStringUntil('\r');
    client.readStringUntil('\n');

    // Root page
    if (request.indexOf("GET / ") >= 0) {

        client.println("HTTP/1.1 200 OK");
        client.println("Content-Type: text/html");
        client.println("Connection: close");
        client.println();

        client.println("<html>");
        client.println("<head><title>PetSentry ESP32</title></head>");
        client.println("<body>");
        client.println("<h2>PetSentry Live Camera</h2>");
        client.println("<img src=\"/stream\" width=\"640\">");
        client.println("</body>");
        client.println("</html>");

        client.stop();
        return;
    }

    // MJPEG stream
    if (request.indexOf("GET /stream") >= 0) {

        client.println("HTTP/1.1 200 OK");
        client.println("Content-Type: multipart/x-mixed-replace; boundary=frame");
        client.println("Cache-Control: no-cache");
        client.println("Connection: close");
        client.println();

        while (client.connected()) {

            // Keep checking for Python's command even during video streaming.
            checkAudioCommand();

            camera_fb_t *fb = esp_camera_fb_get();

            if (!fb) {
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
