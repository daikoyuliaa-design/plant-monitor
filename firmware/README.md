# Прошивка ESP32-CAM (учасник №1)

Покладіть сюди скетч, наприклад `firmware/plant_cam/plant_cam.ino`, та схему підключення.

Паролі Wi-Fi та API-ключ НЕ пишіть у скетчі. Винесіть їх у файл `secrets.h`
(він у `.gitignore`), а в репозиторій додайте зразок `secrets.example.h`:

```cpp
#define WIFI_SSID "назва_мережі"
#define WIFI_PASS "пароль"
#define SERVER_URL "https://НАЗВА.onrender.com/upload"
#define API_KEY "ключ"
```
