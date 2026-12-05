// ESP32-CAM (AI Thinker) + SHT31: фото й показники -> хмара.
// Якщо інтернету немає, фото чекають на microSD-карті й відправляються пізніше.
// Датчика ґрунту немає.

#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_SHT31.h>
#include <vector>
#include <algorithm>
#include "FS.h"
#include "SD_MMC.h"

// ====== НАЛАШТУВАННЯ (змініть під себе) ======
const char* WIFI_SSID  = "ВАША_МЕРЕЖА";
const char* WIFI_PASS  = "ВАШ_ПАРОЛЬ";
const char* SERVER_URL = "https://plant-monitor-yulia.onrender.com/upload";
const char* API_KEY    = "ВАШ_КЛЮЧ";
const char* DEVICE_ID  = "esp32cam-01";          // для кожної камери свій: cam-02, cam-03...
const unsigned long INTERVAL_MS = 5UL * 60UL * 1000UL;  // 5 хвилин
const int SDA_PIN = 13;   // піни SHT31. НЕ можна 2, 14, 15 (їх займає SD), 0, 1, 3, 12, 16
const int SCL_PIN = 4;    // вільні піни при SD: 13 і 4 (на 4 ще світлодіод-спалах, може слабо блимати)
const framesize_t FRAME_SIZE = FRAMESIZE_SVGA;   // 800x600. UXGA = 1600x1200 (важчі файли)
const int MAX_UPLOADS_PER_CYCLE = 20;            // скільки накопичених фото відправляти за раз
// ============================================

Adafruit_SHT31 sht31;
bool shtOk = false;
bool sdOk = false;
uint32_t seqNo = 0;

bool initCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = 5; c.pin_d1 = 18; c.pin_d2 = 19; c.pin_d3 = 21;
  c.pin_d4 = 36; c.pin_d5 = 39; c.pin_d6 = 34; c.pin_d7 = 35;
  c.pin_xclk = 0; c.pin_pclk = 22; c.pin_vsync = 25; c.pin_href = 23;
  c.pin_sccb_sda = 26; c.pin_sccb_scl = 27;
  c.pin_pwdn = 32; c.pin_reset = -1;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAME_SIZE;
  c.jpeg_quality = 12;
  c.fb_count = 1;
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (psramFound()) c.fb_location = CAMERA_FB_IN_PSRAM;
  return esp_camera_init(&c) == ESP_OK;
}

camera_fb_t* grabFrame() {
  camera_fb_t* fb = esp_camera_fb_get();   // перший кадр відкидаємо
  if (fb) esp_camera_fb_return(fb);
  delay(200);
  return esp_camera_fb_get();
}

bool wifiConnect(unsigned long timeoutMs) {
  if (WiFi.status() == WL_CONNECTED) return true;
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < timeoutMs) delay(250);
  return WiFi.status() == WL_CONNECTED;
}

void syncTime() {
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  unsigned long start = millis();
  while (time(nullptr) < 1700000000 && millis() - start < 5000) delay(200);
}

bool timeValid() { return time(nullptr) > 1700000000; }

// Повертає HTTP-код (200 = успіх), або від'ємне число при помилці зв'язку
int upload(const uint8_t* buf, size_t len, float t, float h, bool simulated, long age) {
  WiFiClientSecure client;
  client.setInsecure();   // лише для прототипу
  HTTPClient http;
  http.setTimeout(60000);
  if (!http.begin(client, SERVER_URL)) return -1;
  http.addHeader("X-Api-Key", API_KEY);
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device-Id", DEVICE_ID);
  http.addHeader("X-Temperature", String(t, 1));
  http.addHeader("X-Humidity", String(h, 1));
  http.addHeader("X-Simulated", simulated ? "1" : "0");
  if (age > 0) http.addHeader("X-Age-Seconds", String(age));
  int code = http.POST((uint8_t*)buf, len);
  http.end();
  return code;
}

// ---------- Черга на SD ----------
String pathFor(uint32_t n, const char* ext) {
  char name[32];
  snprintf(name, sizeof(name), "/q/%08lu.%s", (unsigned long)n, ext);
  return String(name);
}

void initSeq() {
  File dir = SD_MMC.open("/q");
  if (!dir) return;
  for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
    uint32_t n = strtoul(String(f.name()).substring(0, 8).c_str(), nullptr, 10);
    if (n >= seqNo) seqNo = n + 1;
  }
}

bool saveToQueue(camera_fb_t* fb, float t, float h, bool simulated) {
  uint32_t n = seqNo++;
  File img = SD_MMC.open(pathFor(n, "jpg"), FILE_WRITE);
  if (!img) return false;
  size_t written = img.write(fb->buf, fb->len);
  img.close();
  if (written != fb->len) { SD_MMC.remove(pathFor(n, "jpg")); return false; }
  File meta = SD_MMC.open(pathFor(n, "txt"), FILE_WRITE);
  if (!meta) return false;
  // температура, вологість, simulated, час зйомки (0 = невідомий)
  meta.printf("%.1f %.1f %d %lu\n", t, h, simulated ? 1 : 0,
              timeValid() ? (unsigned long)time(nullptr) : 0UL);
  meta.close();
  return true;
}

void flushQueue() {
  std::vector<String> names;
  File dir = SD_MMC.open("/q");
  if (!dir) return;
  for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
    String n = String(f.name());
    if (n.endsWith(".jpg")) names.push_back(n.substring(0, 8));
  }
  std::sort(names.begin(), names.end());
  int sent = 0;
  for (const String& base : names) {
    if (sent >= MAX_UPLOADS_PER_CYCLE) break;
    String imgPath = "/q/" + base + ".jpg", metaPath = "/q/" + base + ".txt";
    float t = 0, h = 0; int sim = 1; unsigned long taken = 0;
    File meta = SD_MMC.open(metaPath);
    if (meta) {
      String line = meta.readStringUntil('\n');
      meta.close();
      sscanf(line.c_str(), "%f %f %d %lu", &t, &h, &sim, &taken);
    }
    File img = SD_MMC.open(imgPath);
    if (!img) continue;
    size_t len = img.size();
    uint8_t* buf = (uint8_t*)(psramFound() ? ps_malloc(len) : malloc(len));
    if (!buf) { img.close(); break; }
    img.read(buf, len);
    img.close();
    long age = (taken > 0 && timeValid()) ? (long)time(nullptr) - (long)taken : 0;
    if (age < 0) age = 0;
    int code = upload(buf, len, t, h, sim == 1, age);
    free(buf);
    Serial.printf("Черга %s -> HTTP %d (вік %ld c)\n", base.c_str(), code, age);
    if (code == 200) { SD_MMC.remove(imgPath); SD_MMC.remove(metaPath); sent++; }
    else break;   // зв'язок поганий: спробуємо в наступному циклі
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\nPlant monitor: старт");

  if (!initCamera()) { Serial.println("Помилка камери, перезапуск"); delay(3000); ESP.restart(); }

  Wire.begin(SDA_PIN, SCL_PIN);
  shtOk = sht31.begin(0x44) || sht31.begin(0x45);
  Serial.println(shtOk ? "SHT31 OK" : "SHT31 не знайдено (буде simulated=1)");

  // 1-бітний режим SD, щоб вільнити піни; світлодіод спалаху вимкнено
  if (SD_MMC.begin("/sdcard", true) && SD_MMC.cardType() != CARD_NONE) {
    SD_MMC.mkdir("/q");
    sdOk = true;
    initSeq();
    Serial.printf("SD OK, наступний номер %lu\n", (unsigned long)seqNo);
  } else {
    Serial.println("SD-карти немає: фото відправляються без черги");
  }
}

void loop() {
  float t = NAN, h = NAN;
  bool simulated = false;
  if (shtOk) { t = sht31.readTemperature(); h = sht31.readHumidity(); }
  if (isnan(t) || isnan(h)) { t = 0; h = 0; simulated = true; }

  camera_fb_t* fb = grabFrame();
  if (!fb) {
    Serial.println("Не вдалося зробити фото");
  } else {
    Serial.printf("Фото %u байт, T=%.1f H=%.1f\n", (unsigned)fb->len, t, h);
    bool queued = sdOk && saveToQueue(fb, t, h, simulated);

    if (wifiConnect(20000)) {
      if (!timeValid()) syncTime();
      if (queued) {
        flushQueue();
      } else {
        int code = upload(fb->buf, fb->len, t, h, simulated, 0);
        Serial.printf("Пряма відправка -> HTTP %d\n", code);
      }
    } else {
      Serial.println(queued ? "Wi-Fi немає: фото збережено на SD" : "Wi-Fi немає, фото втрачено");
    }
    esp_camera_fb_return(fb);
  }
  WiFi.disconnect(true);
  delay(INTERVAL_MS);
}
