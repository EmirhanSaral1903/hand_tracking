"""
Kalici ayarlar — son kullanilan mod, palet, kamera, acik/kapali ozellikler
ve oyun rekoru config.json dosyasinda saklanir.
"""

from __future__ import annotations

import json
import os

from hand_common import DATA_DIR

CONFIG_PATH = os.path.join(DATA_DIR, "config.json")

DEFAULTS = {
    "mode": 3,
    "palette": "Neon",
    "camera": "0",
    "trail": True,
    "draw": True,
    "hud": True,
    "menu": True,
    "permanent": False,
    "audio": False,
    "high_score": 0,
}


def load(path: str = CONFIG_PATH) -> dict:
    """Ayarlari oku. Dosya yoksa / bozuksa / alan hataliysa varsayilan kullanilir."""
    cfg = dict(DEFAULTS)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return cfg
    except (OSError, ValueError) as exc:
        print(f"[UYARI] Ayar dosyasi okunamadi, varsayilanlar kullaniliyor: {exc}")
        return cfg
    if isinstance(data, dict):
        for key, value in data.items():
            if key in DEFAULTS and type(value) is type(DEFAULTS[key]):
                cfg[key] = value
    return cfg


def save(cfg: dict, path: str = CONFIG_PATH) -> bool:
    """Ayarlari atomik olarak yaz (yarim kalan yazma dosyayi bozmaz)."""
    data = {k: cfg[k] for k in DEFAULTS if k in cfg}
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except OSError as exc:
        print(f"[UYARI] Ayarlar kaydedilemedi: {exc}")
        return False
