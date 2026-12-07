"""
Mikrofon ses seviyesi (0-1) — efektlerin sese tepki vermesi icin.

Otomatik kazanc kullanir: sessiz ortamda da yuksek sesli ortamda da
seviye 0-1 araliginda anlamli kalir. sounddevice yoksa ya da mikrofon
acilamazsa sessizce devre disi kalir (error alanina neden yazilir).
"""

from __future__ import annotations

import numpy as np

NOISE_GATE = 0.004      # bu RMS'in altindaki ses yok sayilir
PEAK_FLOOR = 0.02       # otomatik kazancin asiri hassaslasmasini engeller
PEAK_DECAY = 0.995      # kare basina tepe degeri sonumlemesi


class AudioLevel:
    def __init__(self):
        self.level = 0.0
        self.error = ""
        self._rms = 0.0
        self._peak = PEAK_FLOOR
        self._stream = None

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self) -> bool:
        if self._stream is not None:
            return True
        try:
            import sounddevice as sd
            self._stream = sd.InputStream(channels=1, samplerate=16000, blocksize=512,
                                          callback=self._callback)
            self._stream.start()
        except Exception as exc:   # kutuphane / mikrofon yok, izin yok...
            self._stream = None
            self.error = str(exc) or exc.__class__.__name__
            return False
        self.error = ""
        return True

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        self._stream = None
        self.level = self._rms = 0.0

    def _callback(self, indata, frames, time_info, status):
        self._rms = float(np.sqrt(np.mean(np.square(indata, dtype=np.float64))))

    def feed(self, rms: float) -> None:
        """Test / harici kaynak icin RMS degerini elle ver."""
        self._rms = rms

    def update(self) -> float:
        """Kare basina bir kez cagir; yumusatilmis seviyeyi dondurur."""
        rms = self._rms
        self._peak = max(rms, self._peak * PEAK_DECAY, PEAK_FLOOR)
        target = 0.0 if rms < NOISE_GATE else min(1.0, rms / self._peak)
        speed = 0.5 if target > self.level else 0.08     # hizli yukselis, yavas dusus
        self.level += (target - self.level) * speed
        return self.level
