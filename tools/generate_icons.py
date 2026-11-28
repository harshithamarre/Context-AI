"""Render assets/icons/contextai.png and contextai.ico (same design as ui/icons.py).

    python tools/generate_icons.py
"""

from pathlib import Path

from PIL import Image, ImageDraw

INK, ACCENT = (16, 19, 26, 255), (124, 156, 255, 255)


def render(size: int) -> Image.Image:
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    m = s * 0.06
    d.rounded_rectangle((m, m, s - m, s - m), radius=s * 0.24, fill=INK, outline=ACCENT, width=max(2, int(s * 0.045)))
    bar_w, gap = s * 0.1, s * 0.07
    x = (s - (3 * bar_w + 2 * gap)) / 2
    for h in (0.26, 0.5, 0.34):
        bh = s * h
        d.rounded_rectangle((x, (s - bh) / 2, x + bar_w, (s + bh) / 2), radius=bar_w / 2, fill=ACCENT)
        x += bar_w + gap
    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "assets" / "icons"
    out.mkdir(parents=True, exist_ok=True)
    render(256).save(out / "contextai.png")
    render(256).save(out / "contextai.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("Wrote", out)


if __name__ == "__main__":
    main()
