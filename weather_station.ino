
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_SHT31.h>
#include <LiquidCrystal_I2C.h>
#include <ArduinoJson.h>

const char* WIFI_SSID  = "Athar";
const char* WIFI_PASS  = "koolerss";
const char* SERVER_URL = "http://172.20.10.2:5000/predict";   // ISI: http://IP_LAPTOP:5000/predict

#define LDR_PIN  34
#define RAIN_PIN 35
#define UV_PIN   32

#define SEPARATE_I2C 0
#if SEPARATE_I2C
  #define SHT_BUS Wire1
#else
  #define SHT_BUS Wire
#endif
#define LCD_SDA  21   
#define LCD_SCL  22
#define SHT_SDA  25   
#define SHT_SCL  26


const bool CALIBRATION_MODE = false;
int LDR_DARK_RAW   = 4000, LDR_BRIGHT_RAW = 300;
int RAIN_DRY_RAW   = 4095, RAIN_WET_RAW   = 1200;


const float UV_MV_PER_INDEX = 100.0;
const float UV_OFFSET_MV    = 0.0;

Adafruit_SHT31 sht31 = Adafruit_SHT31(&SHT_BUS);
LiquidCrystal_I2C lcd(0x27, 16, 2);   

int readAvg(int pin) {
  long s = 0;
  for (int i = 0; i < 16; i++) { s += analogRead(pin); delay(2); }
  return s / 16;
}
float readUVmV() {
  long s = 0;
  for (int i = 0; i < 16; i++) { s += analogReadMilliVolts(UV_PIN); delay(2); }
  return s / 16.0;
}
int toPercent(int raw, int a, int b) { return constrain(map(raw, a, b, 0, 100), 0, 100); }

void show(const char* l1, const char* l2) {
  char b1[17], b2[17];
  snprintf(b1, sizeof(b1), "%-16s", l1);
  snprintf(b2, sizeof(b2), "%-16s", l2);
  lcd.setCursor(0, 0); lcd.print(b1);
  lcd.setCursor(0, 1); lcd.print(b2);
}

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  show("Menyambung WiFi", WIFI_SSID);
  for (int i = 0; i < 30 && WiFi.status() != WL_CONNECTED; i++) delay(500);
}

void setup() {
  Serial.begin(115200);
  Wire.begin(LCD_SDA, LCD_SCL);       
  Wire.setClock(50000);                
  delay(200);
  lcd.init(); delay(100); lcd.backlight(); lcd.clear();
  if (SEPARATE_I2C) Wire1.begin(SHT_SDA, SHT_SCL);   
  analogReadResolution(12);
  if (!sht31.begin(0x44)) { show("SHT31 tidak ada", "cek kabel I2C"); delay(3000); }
  connectWiFi();
}

void loop() {
  int ldrRaw = readAvg(LDR_PIN), rainRaw = readAvg(RAIN_PIN);
  float uvmV = readUVmV();
  if (CALIBRATION_MODE) {
    Serial.printf("LDR_RAW=%d  RAIN_RAW=%d  UV_mV=%.0f\n", ldrRaw, rainRaw, uvmV);
    delay(500);
    return;
  }

  float t = sht31.readTemperature(), h = sht31.readHumidity();
  if (isnan(t) || isnan(h)) { show("SHT31 error", "cek kabel"); delay(2000); return; }
  int light = toPercent(ldrRaw, LDR_DARK_RAW, LDR_BRIGHT_RAW);  
  int rain  = toPercent(rainRaw, RAIN_DRY_RAW, RAIN_WET_RAW);    
  float uv  = max(0.0f, uvmV - UV_OFFSET_MV) / UV_MV_PER_INDEX;  

  char line1[17], line1b[17];
  snprintf(line1, sizeof(line1), "%4.1fC %3.0f%% L%3d", t, h, light);
  snprintf(line1b, sizeof(line1b), "UV%4.1f Hujan%3d%%", uv, rain);

  if (WiFi.status() != WL_CONNECTED) connectWiFi();

  String label = rain >= 40 ? "Hujan(sensor)" : "Server offline", forecast = "";
  if (WiFi.status() == WL_CONNECTED) {
    JsonDocument doc;
    doc["temp"] = t; doc["hum"] = h; doc["light"] = light; doc["rain"] = rain;
    doc["uv"] = ((int)(uv * 10)) / 10.0;
    String body; serializeJson(doc, body);

    HTTPClient http;
    http.begin(SERVER_URL);
    http.addHeader("Content-Type", "application/json");
    http.setTimeout(8000);
    int code = http.POST(body);
    if (code == 200) {
      JsonDocument res;
      if (!deserializeJson(res, http.getString())) {
        label = res["label"].as<String>();
        forecast = res["forecast"].as<String>();
      }
    }
    http.end();
  }

  show(line1, label.c_str());                                  
  delay(5000);
  show(line1b, forecast.length() ? forecast.c_str() : label.c_str());   
  delay(5000);
}
