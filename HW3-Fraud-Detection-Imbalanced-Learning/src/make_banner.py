"""Banner built from the supplied logo files."""
from pathlib import Path
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

A = Path(__file__).resolve().parents[1] / "assets"
W, H, GOLD = 1600, 600, "#887149"


def font(size, bold=False):
    return ImageFont.truetype(font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Serif", weight="bold" if bold else "normal")), size)


img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
bear = Image.open(A / "grizzly.png").convert("RGBA")
mark = Image.open(A / "ou_wordmark.png").convert("RGBA")
bear.thumbnail((420, 300))
mark.thumbnail((720, 300))
x = (W - bear.width - mark.width - 120) // 2
img.paste(bear, (x, 40 + (300 - bear.height) // 2), bear)
d.line((x + bear.width + 60, 60, x + bear.width + 60, 320), fill=GOLD, width=4)
img.paste(mark, (x + bear.width + 120, 40 + (300 - mark.height) // 2), mark)
d.rectangle((0, 380, W, H), fill="#0b0b0b")
for text, y, f, color in [
        ("Credit-Card Fraud Detection under Extreme Class Imbalance", 430, font(42, True), "white"),
        ("SMOTE vs Random Forest  |  Time-ordered split  |  Repeated splits  |  Alert budgets", 495, font(24), "#C9A24D"),
        ("Oakland University student course project  -  CSI 5170/4170 HW3  -  Manidip Debnath", 550, font(21), "#cccccc")]:
    d.text((W / 2, y), text, font=f, fill=color, anchor="mm")
img.save(A / "banner.png")
