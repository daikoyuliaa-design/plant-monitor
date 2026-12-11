# API (домовленість між учасниками)

## POST /upload  (пристрій -> сервер)
Тіло: сирі байти JPEG (до 500 КБ), `Content-Type: image/jpeg`.

| Заголовок | Приклад | Опис |
|---|---|---|
| X-Device-Id | esp32cam-01 | обов'язковий |
| X-Temperature | 24.3 | °C |
| X-Humidity | 44.6 | % |
| X-Soil | 35 | %, 0 = сухо. Необов'язковий (без датчика ґрунту не надсилати) |
| X-Soil-Raw | 3100 | 0..4095. Необов'язковий |
| X-Age-Seconds | 600 | Необов'язковий: скільки секунд тому зроблено фото (якщо воно чекало на SD-карті) |
| X-Simulated | 0 | 1 = тестові значення SHT31 |
| X-Api-Key | ... | потрібен, якщо на сервері задано API_KEY |

Відповідь: `{"ok": true, "id": 12}`.
Коди помилок: 400 не JPEG, 401 ключ, 413 завелике, 415 не той Content-Type, 422 немає обов'язкового заголовка або значення поза межами.

## GET (сайт -> сервер)
- `/api/latest?device_id=esp32cam-01`
- `/api/history?device_id=esp32cam-01&limit=50` (нові спочатку)
- `/api/photos/{id}`
- `/api/export?key=КЛЮЧ` - ZIP з усіма фото й `data.csv` (для вивантаження після тесту)

Приклад запису:
```json
{"id": 12, "device_id": "esp32cam-01", "created_at": "2026-11-27T10:00:00+00:00",
 "temperature": 24.3, "humidity": 44.6, "soil": 35.0, "soil_raw": 3100, "simulated": 0,
 "photo": "12.jpg", "ai_status": "done", "ai_label": "Tomato with Early Blight",
 "ai_category": "fungal", "ai_confidence": 0.87}
```
`ai_status`: pending, done, no_model, error.
`ai_category`: healthy, fungal, bacterial, viral, pest, other, uncertain, no_plant, bad_photo.
`uncertain` - модель не впевнена (мітка `ai_label` лише підказка, не діагноз). `no_plant` і `bad_photo` - кадр непридатний (немає рослини, занадто темно чи розмито), `ai_label` порожній: бот має попросити перезняти фото.
`/api/export` повертає лише ті фото, які ще лишилися в базі (останні MAX_PHOTOS).
Час у UTC, сайт переводить у місцевий.

## Для учасника №1: перехід на хмару (HTTPS)
Хмарний сервер працює через HTTPS, тому звичайного HTTP з локального тесту недостатньо.

```cpp
#include <WiFiClientSecure.h>
#include <HTTPClient.h>

WiFiClientSecure client;
client.setInsecure();          // без перевірки сертифіката: лише для прототипу
HTTPClient http;
http.setTimeout(60000);        // сервер після простою прокидається близько хвилини
http.begin(client, SERVER_URL);
http.addHeader("X-Api-Key", API_KEY);
// решта заголовків і http.POST(fb->buf, fb->len) - як і раніше
```
