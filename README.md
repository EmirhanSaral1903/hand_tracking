# hand_tracking

Webcam ile gerçek zamanlı el takibi ve görsel efektler (OpenCV + MediaPipe Tasks API).

## Kurulum

```bash
pip install -r requirements.txt
```

İlk çalıştırmada `hand_landmarker.task` modeli (~7 MB) otomatik olarak script klasörüne indirilir.

## Scriptler

| Dosya | Açıklama |
|---|---|
| `hand_tracking_like_starwars.py` | İki el arasında parlayan ışınlar, el iskeleti, jest algılama (Fist, Peace, Pointing...) |
| `hand_tracking_effects_cont.py` | Efekt modları + havada yazı: tek parmakla yaz, yumrukla sil, çizimler 15 sn sonra solar |
| `hand_tracking_effects_maybetter.py` | Parçacık efektleri + hıza duyarlı fırça ile çizim |
| `hand_common.py` | Ortak yardımcılar (model indirme, kamera, jest tespiti, FPS) |

```bash
python hand_tracking_effects_cont.py
```

## Jestler

- **Tek işaret parmağı** → çizim / yazı
- **Yumruk** → silgi
- **Diğer** → seçili efekt modu

## Klavye

| Tuş | İşlev |
|---|---|
| `1` `2` `3` | Mod: İskelet / Parlama / İz |
| `R` | Renk paletini değiştir |
| `T` | Parmak izini aç/kapa (`effects_cont`) |
| `C` | Çizimi temizle |
| `S` | Ekran görüntüsü kaydet (`cizim_*.png`) |
| `Q` / `ESC` | Çıkış |

## Yapılan iyileştirmeler

### Tüm scriptler (ortak `hand_common.py` modülü)
- **Model indirme:** Model artık çalışma klasörüne değil, script klasörüne iniyor. İndirme yarıda kalırsa bozuk dosya bırakmıyor (`.part` dosyası), hata açıkça yazılıyor.
- **Kamera kontrolü:** Kamera açılamazsa program sessizce kapanmak yerine anlaşılır bir hata veriyor. Windows'ta daha hızlı açılan DirectShow ve MJPG kullanılıyor.
- **Zaman damgası:** MediaPipe'a giden zaman damgası her karede kesin olarak artıyor. Eskiden `time.time()` (programı çökertebiliyordu) ya da sahte `+=30` kullanılıyordu.
- **El kimliği:** Eller sıra numarasıyla değil sağ/sol etiketiyle takip ediliyor. İki el yer değiştirince çizgiler artık öbür ele atlamıyor.
- **Parmak tespiti:** Y koordinatı yerine bileğe olan mesafelere bakılıyor, el eğikken de çalışıyor. Baş parmağın hep "açık" görünmesi düzeltildi.
- **Jest titremesi:** Son 5 karenin çoğunluk oyu kullanılıyor.
- **Yazı:** OpenCV fontları Türkçe karakter çizemediği için ekranda `??` çıkıyordu; metinler otomatik ASCII'ye çevriliyor.
- **Kapanış:** Pencere X ile kapatılınca program da kapanıyor; kamera ve model her durumda (`try/finally`) düzgün bırakılıyor.
- Kod tekrarı kaldırıldı, kullanılmayan import ve değişkenler temizlendi.

### `hand_tracking_effects_maybetter.py`
- Dosya adındaki yazım hatası düzeltildi (`hand_tracikg_...` → `hand_tracking_...`).
- **Renk hatası:** Çizim renkleri ters çıkıyordu (BGR/RGB karışması), düzeltildi.
- **Mod 3:** İz katmanı el ekrandayken hiç sönmüyor ve ekranı dolduruyordu, artık her karede sönüyor.
- **Mod 2:** Mod 1 ile birebir aynıydı; parmak uçları arası ağ ve parçacıklar eklendi.
- **Parçacıklar:** Kararmak yerine küçülerek kayboluyor (kameranın üstünde siyah nokta bırakmıyor), sayıya üst sınır kondu, hafif yerçekimi eklendi.
- **Performans:** Maske ve sönümleme işlemleri OpenCV'ye taşındı; çizim süresi ~12 FPS'ten ~40 FPS'e çıktı.
- `S` ile kaydetme, bildirimler ve tuş yardımı eklendi; takip kopunca ekran boyu çizgi çekilmesi engellendi.

### `hand_tracking_effects_cont.py`
- **Performans:** Her çizgi parçası ve her parlama için tam ekran yeni görüntü oluşturuluyordu; çizim uzadıkça FPS hızla düşüyordu. Artık tüm parlamalar tek katmanda çizilip karede bir kez (yarı çözünürlükte) bulanıklaştırılıyor.
- **Hayalet çizgiler:** Kaybolan el yeniden görününce eski yerinden çizgi/iz çekiyordu, düzeltildi.
- İzlerin iki kez çizilip birikmesi (gölgelenme) kaldırıldı.
- Silgi animasyonu her karede yeniden eklenmiyor (sınırlandı).
- `T` ile iz aç/kapa eklendi; `S` ile kaydedilen görüntüde artık bilgi paneli yok.

### `hand_tracking_like_starwars.py`
- **Performans:** El başına ~50 ayrı bulanıklaştırma yerine karede tek bir (yarı çözünürlükte) bulanıklaştırma.
- Ellerin sırası sabit; ışın renkleri kareden kareye zıplamıyor.
- Jest algılama ortak, daha sağlam fonksiyonu kullanıyor; "Rock" jesti eklendi.

### Proje
- `README.md` ve `requirements.txt` eklendi.
- `.gitignore` indirilen model dosyasını ve kaydedilen `cizim_*.png` görüntülerini dışarıda bırakıyor.
