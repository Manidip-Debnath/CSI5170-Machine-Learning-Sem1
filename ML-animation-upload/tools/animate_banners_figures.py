"""Animate the banners (the bear moves) and the result figures shown in the READMEs.

Figures are revealed left to right and then held. The pictures are the saved results; nothing is
live or invented. Originals are kept and submitted files are not touched.
"""
import math
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

# bear window (left, top, right, bottom) in each banner's own pixels
BEAR = {".": (184, 28, 592, 350), "HW1": (184, 28, 592, 350), "HW2": (184, 28, 592, 350),
        "HW3": (184, 28, 592, 350), "HW4": (60, 18, 382, 232), "HW5": (194, 28, 646, 342)}


def save(frames, durations, path, colors=128):
    base = frames[len(frames) // 2].convert("RGB").quantize(colors, method=Image.Quantize.MEDIANCUT)
    q = [f.convert("RGB").quantize(palette=base, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)


def banner(folder, box):
    img = Image.open(folder / "assets/banner.png").convert("RGB")
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    frames, n = [], 20
    for i in range(n):
        t = 2 * math.pi * i / n
        zoom = 1 + 0.045 * max(0.0, math.sin(t))          # leans in
        dy = 7 * math.sin(2 * t)                          # bobs
        cw, ch = w / zoom, h / zoom
        cx, cy = left + w / 2, top + h / 2 - dy
        window = img.transform((w, h), Image.Transform.EXTENT,
                               (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2), Image.Resampling.BICUBIC)
        frame = img.copy()
        frame.paste(window, (left, top))
        frames.append(frame.resize((1200, round(img.height * 1200 / img.width)), Image.Resampling.LANCZOS))
    save(frames, 80, folder / "assets/banner_animated.gif", colors=192)


def reveal(src, dst):
    img = Image.open(src).convert("RGBA")
    flat = Image.new("RGB", img.size, "white")
    flat.paste(img, mask=img)
    if flat.width > 1100:
        flat = flat.resize((1100, round(flat.height * 1100 / flat.width)), Image.Resampling.LANCZOS)
    frames, n = [], 18
    for i in range(1, n + 1):
        f = Image.new("RGB", flat.size, "white")
        x = round(flat.width * i / n)
        f.paste(flat.crop((0, 0, x, flat.height)), (0, 0))
        if i < n:
            f.paste((184, 154, 90), (x - 3, 0, x, flat.height))
        frames.append(f)
    frames.append(flat)
    save(frames, [90] * n + [4000], dst)


def main():
    folders = {".": ROOT} | {k: next(ROOT.glob(k + "-*")) for k in ("HW1", "HW2", "HW3", "HW4", "HW5")}
    for key, folder in folders.items():
        banner(folder, BEAR[key])
        readme = folder / "README.md"
        text = readme.read_bytes().decode()
        text = text.replace("assets/banner.png", "assets/banner_animated.gif")
        shown = set(re.findall(r'(?:\]\(|src=")((?:figures/|assets/pipeline|assets/concept_map)[^")\s]*\.png)', text))
        for rel in sorted(shown):
            out = Path(rel).parent / "animated" / (Path(rel).stem + ".gif")
            (folder / out).parent.mkdir(parents=True, exist_ok=True)
            reveal(folder / rel, folder / out)
            text = text.replace(f"]({rel})", f"]({out.as_posix()})").replace(f'src="{rel}"', f'src="{out.as_posix()}"')
        readme.write_bytes(text.encode())
        print(key, len(shown), "figures")


if __name__ == "__main__":
    main()
