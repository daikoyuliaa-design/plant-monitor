"""Імітує ESP32-CAM.
python send_test.py фото.jpg [адреса] [ключ]"""
import sys
import urllib.error
import urllib.request
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit(__doc__)
url = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000").rstrip("/") + "/upload"
headers = {
    "Content-Type": "image/jpeg", "X-Device-Id": "test-pc", "X-Temperature": "24.3",
    "X-Humidity": "44.6", "X-Soil": "35", "X-Soil-Raw": "3100", "X-Simulated": "1",
}
if len(sys.argv) > 3:
    headers["X-Api-Key"] = sys.argv[3]
request = urllib.request.Request(url, Path(sys.argv[1]).read_bytes(), headers)
try:
    with urllib.request.urlopen(request, timeout=90) as response:
        print(response.status, response.read().decode())
except urllib.error.HTTPError as error:
    print(error.code, error.read().decode())
