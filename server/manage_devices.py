"""Керування індивідуальними ключами пристроїв у БД.

Використання (з папки server, де задано DATABASE_URL):
  python manage_devices.py add cam-02 "Теплиця #2"
  python manage_devices.py list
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
        name = sys.argv[3].strip() if len(sys.argv) > 3 else device_id
        raw_key = secrets.token_urlsafe(32)
        storage.set_device_api_key(device_id, raw_key, name=name)
        print(f"Пристрій: {device_id} ({name})")
        print(f"API_KEY (збережіть зараз, у БД лежить лише хеш): {raw_key}")
    elif cmd == "list":
        for d in storage.list_devices():
            mark = "персональний ключ" if d["has_api_key"] else "без персонального ключа"
            print(f"#{d['id']}  {d['device_id']}  ({d['name']})  — {mark}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()