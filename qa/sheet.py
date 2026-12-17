"""Assemble views captured by closeups.cjs; label the tiles for review."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
keys = "portrait lips eyelid cheek neck arm leg hand turn lift knee hip".split()
sheet = Image.new("RGB", (4 * 384, 3 * 414), "#171b21")
draw = ImageDraw.Draw(sheet)
for i, key in enumerate(keys):
    x, y = i % 4 * 384, i // 4 * 414
    with Image.open(root / (key + ".png")) as tile:
        sheet.paste(tile.resize((384, 384), Image.Resampling.LANCZOS), (x, y))
    draw.text(
        (x + 12, y + 389),
        key.upper(),
        fill="#b7e8de",
        font=ImageFont.load_default(size=16),
    )
sheet.save(root / "sheet.png")
