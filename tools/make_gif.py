"""
V ile alinan MP4 kaydindan README icin hafif bir GIF uretir.

Ornek:
    py tools/make_gif.py kayit_20261207_210000.mp4 docs/enerji.gif --start 2 --duration 4

Gereksinim: pillow  (pip install -r requirements-dev.txt)
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="MP4 -> GIF (README demolari icin)",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("video", help="kaynak video (kayit_*.mp4)")
    p.add_argument("output", nargs="?", help="cikti GIF (varsayilan: videoyla ayni ad)")
    p.add_argument("--start", type=float, default=0.0, help="baslangic saniyesi")
    p.add_argument("--duration", type=float, default=4.0, help="sure (sn)")
    p.add_argument("--width", type=int, default=480, help="GIF genisligi (px)")
    p.add_argument("--fps", type=int, default=12, help="GIF kare hizi")
    p.add_argument("--colors", type=int, default=128, help="renk sayisi (2-256, az = kucuk dosya)")
    args = p.parse_args(argv)
    if args.duration <= 0 or args.fps <= 0 or args.width < 16 or not 2 <= args.colors <= 256:
        p.error("gecersiz sure / fps / genislik / renk sayisi")
    if args.output is None:
        args.output = os.path.splitext(args.video)[0] + ".gif"
    return args


def read_frames(path, start, duration, width, fps):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"[HATA] Video acilamadi: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, t, step = [], start, 1.0 / fps
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    idx = int(start * src_fps)
    while t < start + duration:
        ok, frame = cap.read()
        if not ok:
            break
        if idx / src_fps + 1e-6 >= t:            # hedef FPS'e indir
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t += step
        idx += 1
    cap.release()
    return frames


def main(argv=None):
    args = parse_args(argv)
    try:
        from PIL import Image
    except ImportError:
        sys.exit("[HATA] pillow gerekli: pip install pillow")
    frames = read_frames(args.video, args.start, args.duration, args.width, args.fps)
    if not frames:
        sys.exit("[HATA] Videodan kare okunamadi (baslangic suresi videodan uzun olabilir).")
    images = [Image.fromarray(f).quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)
              for f in frames]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    images[0].save(args.output, save_all=True, append_images=images[1:], loop=0,
                   duration=int(1000 / args.fps), optimize=True)
    size_kb = os.path.getsize(args.output) / 1024
    print(f"Hazir: {args.output}  ({len(images)} kare, {size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
