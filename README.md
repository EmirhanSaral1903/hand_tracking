# hand_tracking

Webcam ile gercek zamanli el takibi ve gorsel efektler (OpenCV + MediaPipe Tasks API).

## Kurulum

```bash
pip install -r requirements.txt
```

Ilk calistirmada `hand_landmarker.task` modeli (~7 MB) otomatik olarak script klasorune indirilir.

## Scriptler

| Dosya | Aciklama |
|---|---|
| `hand_tracking_like_starwars.py` | Iki el arasinda parlayan isinlar, el iskeleti, jest algilama (Fist, Peace, Pointing...) |
| `hand_tracking_effects_cont.py` | Efekt modlari + havada yazi: tek parmakla yaz, yumrukla sil, cizimler 15 sn sonra solar |
| `hand_tracking_effects_maybetter.py` | Parcacik efektleri + hiza duyarli firca ile cizim |
| `hand_common.py` | Ortak yardimcilar (model indirme, kamera, jest tespiti, FPS) |

```bash
python hand_tracking_effects_cont.py
```

## Jestler

- **Tek isaret parmagi** -> cizim / yazi
- **Yumruk** -> silgi
- **Diger** -> secili efekt modu

## Klavye

| Tus | Islev |
|---|---|
| `1` `2` `3` | Mod: Iskelet / Parlama / Iz |
| `R` | Renk paleti degistir |
| `T` | Parmak izi ac/kapa (`effects_cont`) |
| `C` | Cizimi temizle |
| `S` | Ekran goruntusu kaydet (`cizim_*.png`) |
| `Q` / `ESC` | Cikis |
