"""Generate the test images in data/input/ from lena.png.
Python is only used for tooling here; the filter itself is C++.
Usage: python scripts/make_inputs.py [--max 8192]
"""
import argparse
import os
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
IN = os.path.join(ROOT, "data", "input")

ap = argparse.ArgumentParser()
ap.add_argument("--max", type=int, default=8192, help="largest square size to generate")
args = ap.parse_args()

rng = np.random.default_rng(42)          # fixed seed -> reproducible inputs
lena = Image.open(os.path.join(IN, "lena.png"))          # 512x512 RGBA, grayscale content
gray = np.asarray(lena.convert("L"))


def save(name, arr_or_img):
    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    img.save(os.path.join(IN, name))
    print(f"{name:22s} {img.size[0]}x{img.size[1]} mode={img.mode}")


# 1-channel grayscale
save("lena_gray.png", gray)

# Salt-and-pepper noise (5% of pixels), 1 channel: shows the smoothing clearly
noisy = gray.copy()
m = rng.random(gray.shape)
noisy[m < 0.025] = 0
noisy[m > 0.975] = 255
save("lena_noisy.png", noisy)

# RGB with three DIFFERENT channels, so a channel mix-up would show:
# R = lena, G = lena mirrored left-right, B = diagonal gradient
h, w = gray.shape
grad = ((np.add.outer(np.arange(h), np.arange(w)) * 255) // (h + w - 2)).astype(np.uint8)
color = np.dstack([gray, gray[:, ::-1], grad])
save("lena_rgb.png", color)
color_img = Image.fromarray(color)

# Odd size: uneven row split for OpenMP and MPI
save("odd_1001x777.png", color_img.resize((1001, 777), Image.BICUBIC))

# Tiny image with random pixels: border handling, and h < P error check for MPI
save("tiny_7x5.png", rng.integers(0, 256, (5, 7, 3), dtype=np.uint8))

# Large RGB images for timing (lena upscaled)
size = 1024
while size <= args.max:
    save(f"lena_{size}.png", color_img.resize((size, size), Image.BICUBIC))
    size *= 2
