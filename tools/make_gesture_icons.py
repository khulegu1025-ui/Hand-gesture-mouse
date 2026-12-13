"""Render the gesture pictures (assets/gestures/*.png and docs/gestures.png).

Developer tool, Windows only (uses the Segoe UI Emoji font). The finished PNGs are saved in the
project, so you only need to run this if you want to change the pictures:

    python tools/make_gesture_icons.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gesture.gestures import GESTURE_INFO, GESTURES  # noqa: E402

FONT_PATH = r"C:\Windows\Fonts\seguiemj.ttf"
ICON_SIZE = 256


def render_emoji(emoji: str) -> Image.Image:
    font = ImageFont.truetype(FONT_PATH, 109)
    canvas = Image.new("RGBA", (220, 220), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((110, 110), emoji, font=font, embedded_color=True, anchor="mm")
    box = canvas.getbbox()
    if box is None:
        raise RuntimeError(f"The font could not draw {emoji!r}")
    canvas = canvas.crop(box)
    side = max(canvas.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(canvas, ((side - canvas.width) // 2, (side - canvas.height) // 2))
    return square.resize((ICON_SIZE, ICON_SIZE), Image.LANCZOS)


def main() -> None:
    out_dir = ROOT / "assets" / "gestures"
    out_dir.mkdir(parents=True, exist_ok=True)
    icons = {}
    for g in GESTURES:
        icons[g] = render_emoji(GESTURE_INFO[g]["emoji"])
        icons[g].save(out_dir / f"{g}.png")
        print("saved", out_dir / f"{g}.png")

    # one cheat sheet picture with all seven gestures
    card_w, card_h, cols = 360, 500, 4
    rows = (len(GESTURES) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * card_w, rows * card_h + 70), (250, 250, 252))
    d = ImageDraw.Draw(sheet)
    title_font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 34)
    name_font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 26)
    text_font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 20)
    d.text((20, 14), "Hand Gesture Mouse: the 7 gestures", font=title_font, fill=(30, 30, 40))
    for i, g in enumerate(GESTURES):
        x, y = (i % cols) * card_w + 12, 70 + (i // cols) * card_h
        d.rounded_rectangle((x, y, x + card_w - 24, y + card_h - 16), 18, fill=(255, 255, 255),
                            outline=(210, 214, 225), width=2)
        icon_small = icons[g].resize((190, 190), Image.LANCZOS)
        sheet.paste(icon_small, (x + (card_w - 24 - 190) // 2, y + 14), icon_small)
        info = GESTURE_INFO[g]
        d.text((x + 16, y + 214), info["short"], font=name_font, fill=(20, 60, 140))
        d.text((x + 16, y + 250), "= " + info["mouse"], font=text_font, fill=(40, 120, 60))
        words, line, ly = info["how"].split(), "", y + 284
        for w in words:
            if d.textlength(line + w, font=text_font) > card_w - 56:
                d.text((x + 16, ly), line, font=text_font, fill=(60, 60, 70))
                line, ly = "", ly + 25
            line += w + " "
        d.text((x + 16, ly), line, font=text_font, fill=(60, 60, 70))
    (ROOT / "docs").mkdir(exist_ok=True)
    sheet.save(ROOT / "docs" / "gestures.png")
    print("saved", ROOT / "docs" / "gestures.png")


if __name__ == "__main__":
    main()
