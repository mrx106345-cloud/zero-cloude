"""Generate ZeroCloud's own brand artwork, and the splash that shows the Pryonx mark.

Two different logos live here, on purpose:

* the **ZeroCloud app icon** is a new monogram (a Z and a C in the Pryonx palette) - it is
  what the task bar, the window and the installer show, so it has to be its own mark;
* the **splash screen** shows the **Pryonx (PX) logo only** - the parent-brand credit, shown
  once at launch and nowhere else.

Everything is drawn from the same gradient as the Pryonx mark sampled from the office
product, so the two read as one family. Run it whenever the artwork should change::

    python tools/make_brand_assets.py
    python tools/make_brand_assets.py --force

Writes into ``assets/``:

* ``zero_cloud.png`` / ``zero_cloud.ico`` - the application icon (ICO carries every size);
* ``zero_cloud-splash.png`` - the launch splash, Pryonx mark centred on the app backdrop;
* ``pryonx-mark.png`` - the parent PX mark, copied for the splash to composite at runtime.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
OFFICE_ASSETS = Path(r"C:\Users\user\Desktop\office\assets")

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)
ICON_RENDER_SIZE = 256
SPLASH_SIZE = (560, 320)

#: The Pryonx gradient, left (navy) to right (cyan), sampled from the office logo.
GRADIENT = [(16, 64, 128), (16, 80, 160), (16, 96, 192), (32, 112, 208), (34, 200, 224)]
SHEEN = (224, 240, 240)
#: App dark backdrop, matching the YourDoc icon so both products sit together in a taskbar.
BACKDROP_TOP = (18, 21, 28)
BACKDROP_BOTTOM = (27, 33, 48)


def _lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _gradient_rgb(t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    span = len(GRADIENT) - 1
    index = min(int(t * span), span - 1)
    return _lerp(GRADIENT[index], GRADIENT[index + 1], t * span - index)


def _backdrop(size: int):
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    for y in range(size):
        t = y / max(size - 1, 1)
        painter.line([(0, y), (size, y)], fill=_lerp(BACKDROP_TOP, BACKDROP_BOTTOM, t) + (255,))
    return image


def _draw_monogram(size: int):
    """The Z+C monogram: layered offset strokes with a cyan sheen, drawn as geometry.

    Drawn with lines and arcs rather than a font so the mark is identical on every machine
    regardless of which fonts happen to be installed.
    """
    from PIL import Image, ImageDraw

    ss = 4                                   # supersample, then downscale for clean edges
    canvas = size * ss
    image = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)

    stroke = round(canvas * 0.085)
    pad = round(canvas * 0.24)
    gap = round(canvas * 0.04)
    half = (canvas - 2 * pad - gap) // 2
    z_box = (pad, pad, pad + half, canvas - pad)
    c_box = (pad + half + gap, pad, canvas - pad, canvas - pad)

    def joint(points, colour, width):
        for start, end in zip(points, points[1:]):
            painter.line([start, end], fill=colour, width=width)
        for x, y in points:
            r = width // 2
            painter.ellipse([x - r, y - r, x + r, y + r], fill=colour)

    # A soft shadow pass, offset up-left in the deep navy, gives the letterforms depth.
    shadow = (10, 40, 90, 200)
    z_pts = [(z_box[0], z_box[1]), (z_box[2], z_box[1]),
             (z_box[0], z_box[3]), (z_box[2], z_box[3])]
    joint([(x - gap // 2, y - gap // 2) for x, y in z_pts], shadow, stroke)
    painter.arc([c_box[0] - gap // 2, c_box[1] - gap // 2, c_box[2] - gap // 2, c_box[3] - gap // 2],
                start=50, end=310, fill=shadow, width=stroke)

    # The main pass, in the sheen colour, with the last segment in cyan for the brand accent.
    joint(z_pts, SHEEN + (255,), stroke)
    painter.arc(c_box, start=50, end=310, fill=SHEEN + (255,), width=stroke)
    painter.arc(c_box, start=300, end=310, fill=(34, 200, 224, 255), width=stroke)

    return image.resize((size, size), Image.LANCZOS)


def build_icon(size: int = ICON_RENDER_SIZE):
    """Composite the monogram onto the rounded-square backdrop.

    The backdrop is what keeps a 16 px task-bar icon legible: the light strokes would
    otherwise float on whatever colour the user's task bar happens to be.
    """
    from PIL import Image, ImageDraw

    supersample = 4
    canvas = size * supersample
    gradient = _backdrop(canvas)

    mask = Image.new("L", (canvas, canvas), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, canvas - 1, canvas - 1], radius=round(canvas * 0.22), fill=255)

    icon = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    icon.paste(gradient, (0, 0), mask)

    monogram = _draw_monogram(round(canvas * 0.68))
    icon.alpha_composite(monogram, ((canvas - monogram.width) // 2,
                                    (canvas - monogram.height) // 2))
    return icon.resize((size, size), Image.LANCZOS)


def build_splash():
    """The launch splash: the Pryonx mark centred on the app backdrop."""
    from PIL import Image

    width, height = SPLASH_SIZE
    backdrop = Image.new("RGBA", (width, height), BACKDROP_TOP + (255,))
    top = _backdrop(height).resize((width, height), Image.LANCZOS)
    backdrop.alpha_composite(top)

    mark_path = ASSETS / "pryonx-mark.png"
    if mark_path.is_file():
        mark = Image.open(mark_path).convert("RGBA")
        target_w = round(width * 0.30)
        mark = mark.resize((target_w, round(mark.height * target_w / mark.width)),
                           Image.LANCZOS)
        backdrop.alpha_composite(mark, ((width - mark.width) // 2,
                                        (height - mark.height) // 2))
    return backdrop


def copy_parent_mark() -> bool:
    source = OFFICE_ASSETS / "pryonx-mark.png"
    if not source.is_file():
        print(f"warning: parent mark not found at {source}; splash will have no logo",
              file=sys.stderr)
        return False
    shutil.copyfile(source, ASSETS / "pryonx-mark.png")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate the ZeroCloud brand assets.")
    parser.add_argument("--force", action="store_true", help="rebuild even if present")
    args = parser.parse_args(argv)

    ASSETS.mkdir(parents=True, exist_ok=True)

    icon = build_icon(ICON_RENDER_SIZE)
    icon.save(ASSETS / "zero_cloud.png")
    icon.save(ASSETS / "zero_cloud.ico", sizes=[(s, s) for s in ICON_SIZES])
    print(f"  wrote {ASSETS / 'zero_cloud.png'}")
    print(f"  wrote {ASSETS / 'zero_cloud.ico'}  ({len(ICON_SIZES)} sizes)")

    copy_parent_mark()
    build_splash().save(ASSETS / "zero_cloud-splash.png")
    print(f"  wrote {ASSETS / 'zero_cloud-splash.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
