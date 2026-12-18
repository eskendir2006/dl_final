"""Apply EXIF rotation to the pixels and save without EXIF (removes GPS). Run from the repo root.
The file names in data/test are the ones Label Studio gave the photos on export.
"""
from pathlib import Path
from PIL import Image, ImageOps

src = Path("originals/test")
dst = Path("data/test/images")
dst.mkdir(parents=True, exist_ok=True)

for i, p in enumerate(sorted(src.glob("*.jpg")), start=1):
    img = ImageOps.exif_transpose(Image.open(p))      # apply rotation to the pixels
    img.convert("RGB").save(dst / f"test_{i:03d}.jpg", quality=95)  # saved without EXIF → no GPS