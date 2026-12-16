"""Керування обліковими даними пристроїв у БД.

Використання (з папки server, де задано DATABASE_URL):
  python manage_devices.py add cam-02 "Теплиця #2"     (нова камера: ключ + PIN + токен)
  python manage_devices.py pair-code esp32cam-01        (лише новий PIN для /pair; ключ камери НЕ змінюється)
  python manage_devices.py list

УВАГА: "add" для камери, яка вже має ключ, видає НОВИЙ ключ і відрізає стару прошивку.
Тому для існуючої камери "add" заблоковано, потрібен прапорець --force.
"""
import secrets
import sys

import storage


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)

    cmd = sys.argv[1]
    if cmd == "add":
        if len(sys.argv) < 3:
            sys.exit("Вкажіть device_id: python manage_devices.py add cam-02 [назва]")
        device_id = sys.argv[2].strip()
        rest = [a for a in sys.argv[3:] if a != "--force"]
        name = rest[0].strip() if rest else device_id
        existing = {d["device_id"]: d for d in storage.list_devices()}
        if existing.get(device_id, {}).get("has_api_key") and "--force" not in sys.argv:
            sys.exit(f"{device_id} уже має ключ. Новий ключ відріже стару прошивку. "
                     "Якщо це свідомо, додайте --force. Лише PIN для бота: pair-code")
        api_key = secrets.token_urlsafe(32)
        pair_code = f"{secrets.randbelow(900000) + 100000}"  # 6-значний PIN для /pair
        read_token = secrets.token_urlsafe(24)

        storage.set_device_credentials(
            device_id,
            api_key=api_key,
            pair_code=pair_code,
            read_token=read_token,
            name=name,
        )
        print(f"Пристрій:   {device_id} ({name})")
        print(f"API_KEY:    {api_key}   (вшити у plant_cam.ino)")
        print(f"PAIR_CODE:  {pair_code}   (дати покупцю для команди /pair {device_id} {pair_code})")
        print(f"READ_TOKEN: {read_token}   (токен доступу до дашборду лише цієї камери)")
    elif cmd == "pair-code":
        if len(sys.argv) < 3:
            sys.exit("Вкажіть device_id: python manage_devices.py pair-code esp32cam-01")
        device_id = sys.argv[2].strip()
        pair_code = f"{secrets.randbelow(900000) + 100000}"
        storage.set_device_credentials(device_id, pair_code=pair_code)
        print(f"Пристрій:  {device_id}")
        print(f"PAIR_CODE: {pair_code}   (у Telegram: /pair {device_id} {pair_code})")
        print("Ключ камери (API_KEY) не змінено.")
    elif cmd == "list":
        for d in storage.list_devices():
            flags = []
            if d["has_api_key"]:
                flags.append("API_KEY")
            if d["has_pair_code"]:
                flags.append("PIN")
            if d["has_read_token"]:
                flags.append("READ_TOKEN")
            status = ", ".join(flags) if flags else "без ключів"
            print(f"#{d['id']}  {d['device_id']}  ({d['name']})  — {status}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()