"""Draws the app icon (icona.ico + icona.png). Needs Pillow; run again only to change the icon."""
from PIL import Image, ImageDraw, ImageFilter

S = 1024                     # drawn large, then scaled down for smooth edges
TOP, BOTTOM = (124, 92, 255), (25, 195, 240)      # violet to cyan, as in the app
WHITE, INK, BLUSH = (255, 255, 255), (45, 40, 90), (255, 150, 170)


def background():
    grad = Image.new("RGB", (S, S))
    px = grad.load()
    for y in range(S):
        for x in range(S):
            k = (x * 0.35 + y) / (S * 1.35)
            px[x, y] = tuple(int(a + (b - a) * k) for a, b in zip(TOP, BOTTOM))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((40, 40, S - 40, S - 40), radius=230, fill=255)
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)
    return out


def limb(d, pts, width, fill=WHITE):
    d.line(pts, fill=fill, width=width, joint="curve")
    r = width // 2
    for x, y in (pts[0], pts[-1]):
        d.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def figure():
    """A little person stretching, arms up, standing on one leg (tree pose), with a happy face."""
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, w = 512, 86
    w = 80
    limb(d, [(cx, 520), (cx, 690)], w + 16)                         # body
    limb(d, [(cx - 20, 585), (cx - 235, 455), (cx - 45, 190)], w)   # arms up, hands meeting above the head
    limb(d, [(cx + 20, 585), (cx + 235, 455), (cx + 45, 190)], w)
    limb(d, [(cx, 690), (cx, 890)], w)                              # standing leg
    limb(d, [(cx, 690), (cx + 185, 745), (cx + 20, 815)], w)        # bent leg, foot on the other one
    d.ellipse((cx - 118, 300, cx + 118, 536), fill=WHITE)           # head
    d.ellipse((cx - 62, 392, cx - 30, 430), fill=INK)               # eyes
    d.ellipse((cx + 30, 392, cx + 62, 430), fill=INK)
    d.arc((cx - 44, 410, cx + 44, 486), start=25, end=155, fill=INK, width=15)   # smile
    d.ellipse((cx - 98, 436, cx - 56, 466), fill=BLUSH)
    d.ellipse((cx + 56, 436, cx + 98, 466), fill=BLUSH)
    return layer


def main():
    bg = background()
    fig = figure()
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    shadow.paste((30, 20, 90, 110), (0, 18), fig.split()[3])
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    icon = Image.alpha_composite(Image.alpha_composite(bg, shadow), fig)
    icon.resize((256, 256), Image.LANCZOS).save("icona.png")
    icon.save("icona.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])


if __name__ == "__main__":
    main()
