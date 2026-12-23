"""Verification test: an uploaded photo loads upright, capped in size, with its EXIF.

- A portrait phone photo carries an Orientation tag; drawn without it, the outlines sit
  on a sideways photo.
- The long side is capped at the size the models were trained and evaluated at (1280 px):
  full-size 5712 px photos measured worst (median area error 83.8 % against 41.9 %).
  The 35 mm-equivalent focal length does not depend on resolution.
- An iPhone HEIC or a broken file gets a plain message key, not a traceback.

Run: python tests/test_photo.py
"""
import io
import re
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from gradio_app.photo import MAX_SIDE, PhotoError, load_photo  # noqa: E402

failures = []
tmp = Path(tempfile.mkdtemp())


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def jpeg(name, size, exif=None, colour=(90, 90, 90)):
    path = tmp / name
    Image.new("RGB", size, colour).save(path, "JPEG", **({"exif": exif} if exif is not None else {}))
    return str(path)


def raises_key(path):
    try:
        load_photo(path)
    except PhotoError as exc:
        return exc.key
    return None


# Orientation 6: the sensor image is stored 40 wide, 20 high; upright it is 20 x 40.
exif = Image.Exif()
exif[0x0112] = 6
rotated = load_photo(jpeg("portrait.jpg", (40, 20), exif))
check("an EXIF rotation is applied", rotated.rgb.shape[:2] == (40, 20), str(rotated.rgb.shape))

big = load_photo(jpeg("big.jpg", (3000, 2000)))
check("the long side is capped at 1280 px with the aspect kept",
      big.rgb.shape[:2] == (853, 1280), str(big.rgb.shape))
trained = re.search(r"^LONG_SIDE = (\d+)", (Path(__file__).parent.parent / "scripts" /
                    "add_a4_photos.py").read_text(encoding="utf-8"), re.M)
check("the cap is the long side the A4 training photos were shrunk to",
      trained and int(trained.group(1)) == MAX_SIDE, f"{trained and trained.group(1)} vs {MAX_SIDE}")
small = load_photo(jpeg("small.jpg", (800, 600)))
check("a small photo is not enlarged", small.rgb.shape[:2] == (600, 800), str(small.rgb.shape))
check("pixels come back as RGB", small.rgb.shape[2] == 3 and small.rgb.dtype.name == "uint8")
check("the file name travels with the photo", small.name == "small.jpg", small.name)

exif = Image.Exif()
exif.get_ifd(0x8769)[0xA405] = 26
tagged = load_photo(jpeg("tagged.jpg", (64, 48), exif))
check("the 35 mm focal length is read from EXIF", tagged.focal_35mm == 26.0, str(tagged.focal_35mm))
check("a photo without EXIF has no focal length", small.focal_35mm is None)
check("Photo carries no unused GPS fields", not hasattr(tagged, "lat") and not hasattr(tagged, "lon"))

png = tmp / "shot.png"
Image.new("RGBA", (30, 20), (1, 2, 3, 128)).save(png)
check("a PNG with transparency loads as RGB", load_photo(str(png)).rgb.shape == (20, 30, 3))

heic = tmp / "IMG_0001.HEIC"
heic.write_bytes(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64)
check("an iPhone HEIC is refused with a plain key", raises_key(str(heic)) == "unsupported_file")
good = io.BytesIO()
Image.new("RGB", (200, 200), (10, 200, 30)).save(good, "JPEG")
broken = tmp / "broken.jpg"
broken.write_bytes(good.getvalue()[:300])
check("a truncated JPEG is refused with a plain key", raises_key(str(broken)) == "unsupported_file")
text = tmp / "notes.jpg"
text.write_text("not a photo")
check("a file that is not an image is refused with a plain key",
      raises_key(str(text)) == "unsupported_file")
for label, dims in (("wide thin", (5000, 1)), ("tall thin", (1, 5000))):
    thin = tmp / f"{label.replace(' ', '_')}.png"
    Image.new("RGB", dims, (90, 90, 90)).save(thin)
    check(f"a {label} image that shrinks to zero pixels is refused with a plain key",
          raises_key(str(thin)) == "unsupported_file")

sys.exit(1 if failures else 0)
