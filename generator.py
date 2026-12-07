"""Безкінечний генератор мемних накладок. Кожен виклик збирає новий мем із випадкових частин
(форма, очі, рот, кольори, аксесуари), тому варіантів — практично безліч.

generate(group_id, rng) -> Item   (Item.img — BGRA numpy, Item.mode — куди ставити)
"""
import math
import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# id: (назва в інтерфейсі, куди ставити, підказка)
GROUPS = {
    "emoji":   ("Емодзі-обличчя", "face"),
    "monster": ("Монстри, роботи, інопланетяни", "face"),
    "undead":  ("Черепи, привиди, зомбі", "face"),
    "animal":  ("Тварини", "face"),
    "doodle":  ("Каракулі (rage-стиль)", "face"),
    "censor":  ("Цензура й глітч", "face"),
    "glasses": ("Окуляри", "eyes"),
    "eyes":    ("Очі (вирячені, лазерні, ❤…)", "eyes"),
    "nose":    ("Носи й вуса", "nose"),
    "hats":    ("Капелюхи, роги, німби", "head"),
}


@dataclass
class Item:
    img: np.ndarray            # BGRA
    mode: str                  # face / eyes / nose / head
    mult: float = 1.0          # множник розміру відносно стандартного для режиму
    dy: float = 0.0            # зсув униз у частках висоти обличчя
    name: str = ""

    @property
    def aspect(self):
        return self.img.shape[0] / self.img.shape[1]


# ------------------------------------------------------------------ допоміжне
def shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c[:3])


def hsv(h, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


INK = (45, 28, 14)


class C:
    """Полотно з супер-семплінгом; координати задаються в «базових» пікселях."""

    def __init__(self, w, h, k=3):
        self.w, self.h, self.k = w, h, k
        self.im = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def P(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def ell(self, cx, cy, rx, ry=None, fill=None, out=None, w=0):
        ry = rx if ry is None else ry
        k = self.k
        self.d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k],
                       fill=fill, outline=out, width=int(w * k))

    def poly(self, pts, fill=None, out=None, w=0):
        self.d.polygon(self.P(pts), fill=fill)
        if out and w:
            p = self.P(pts)
            self.d.line(p + [p[0]], fill=out, width=int(w * self.k), joint="curve")

    def line(self, pts, fill, w=6):
        self.d.line(self.P(pts), fill=fill, width=int(w * self.k), joint="curve")

    def rrect(self, x0, y0, x1, y1, r=0, fill=None, out=None, w=0):
        k = self.k
        self.d.rounded_rectangle([x0 * k, y0 * k, x1 * k, y1 * k], radius=r * k,
                                 fill=fill, outline=out, width=int(w * k))

    def arc(self, cx, cy, rx, ry, a0, a1, fill, w=6):
        k = self.k
        self.d.arc([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], a0, a1,
                   fill=fill, width=int(w * k))

    def chord(self, cx, cy, rx, ry, a0, a1, fill, out=None, w=0):
        k = self.k
        self.d.chord([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], a0, a1,
                     fill=fill, outline=out, width=int(w * k))

    def text(self, x, y, s, size, fill):
        try:
            f = ImageFont.load_default(size=int(size * self.k))
        except Exception:
            return
        self.d.text((x * self.k, y * self.k), s, font=f, fill=fill, anchor="mm")

    def done(self):
        im = self.im.resize((self.w, self.h), Image.LANCZOS)
        a = np.array(im)
        return cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA)


def bez(p0, p1, p2, n=24):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in (i / n for i in range(n + 1))]


def heart(cx, cy, s):
    pts = []
    for i in range(60):
        t = i / 60 * 2 * math.pi
        x = 16 * math.sin(t) ** 3
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((cx + x * s / 16, cy + y * s / 16))
    return pts


def star(cx, cy, r, n=5, inner=0.45, rot=-math.pi / 2):
    return [(cx + (r if i % 2 == 0 else r * inner) * math.cos(rot + i * math.pi / n),
             cy + (r if i % 2 == 0 else r * inner) * math.sin(rot + i * math.pi / n)) for i in range(2 * n)]


def wob(rng, pts, j=3.0):
    return [(x + rng.uniform(-j, j), y + rng.uniform(-j, j)) for x, y in pts]


SKIN = [(255, 205, 40), (255, 215, 90), (130, 210, 90), (120, 190, 255), (240, 95, 75),
        (190, 120, 240), (255, 140, 190), (170, 170, 175), (255, 160, 60), (90, 220, 200)]


# ------------------------------------------------------------------ спільні очі/роти (для емодзі та ін.)
def draw_eye(c, rng, kind, x, y, s, look, ink=INK):
    if kind == "round":
        c.ell(x, y, 40 * s, 50 * s, fill=(255, 255, 255), out=ink, w=5)
        c.ell(x + look[0] * 14, y + look[1] * 16, 19 * s, 24 * s, fill=ink)
        c.ell(x + look[0] * 14 - 6, y + look[1] * 16 - 9, 6 * s, 7 * s, fill=(255, 255, 255))
    elif kind == "dot":
        c.ell(x, y, 20 * s, 28 * s, fill=ink)
        c.ell(x - 6, y - 9, 6 * s, fill=(255, 255, 255))
    elif kind == "big":
        c.ell(x, y, 52 * s, 60 * s, fill=(255, 255, 255), out=ink, w=5)
        c.ell(x, y, 9 * s, fill=ink)
    elif kind == "happy":
        c.arc(x, y + 18, 38 * s, 34 * s, 200, 340, ink, 14)
    elif kind == "sleep":
        c.line([(x - 36 * s, y + 8), (x + 36 * s, y + 8)], ink, 12)
    elif kind == "x":
        for a, b in (((-30, -30), (30, 30)), ((-30, 30), (30, -30))):
            c.line([(x + a[0] * s, y + a[1] * s), (x + b[0] * s, y + b[1] * s)], ink, 14)
    elif kind == "heart":
        c.poly(heart(x, y, 90 * s), fill=(235, 40, 70), out=(150, 10, 30), w=4)
    elif kind == "star":
        c.poly(star(x, y, 52 * s), fill=(255, 225, 60), out=(190, 140, 0), w=5)
    elif kind == "sidesmile":
        c.line([(x - 30 * s, y - 25 * s), (x + 20 * s, y), (x - 30 * s, y + 25 * s)], ink, 14)


EYE_KINDS = ["round", "dot", "big", "happy", "sleep", "x", "heart", "star", "round", "dot"]


def draw_mouth(c, rng, kind, y, ink=INK):
    cx = 256
    if kind == "smile":
        c.arc(cx, y - 60, 120, 100, 30, 150, ink, 14)
    elif kind == "grin":
        c.chord(cx, y - 70, 140, 130, 0, 180, fill=(90, 30, 25), out=ink, w=6)
        c.chord(cx, y - 70, 140, 130, 0, 180, fill=(90, 30, 25))
        c.rrect(cx - 120, y - 70, cx + 120, y - 40, 0, fill=(255, 255, 255))
        c.ell(cx, y + 28, 50, 28, fill=(235, 90, 100))
    elif kind == "frown":
        c.arc(cx, y + 60, 100, 80, 215, 325, ink, 14)
    elif kind == "flat":
        c.line([(cx - 85, y), (cx + 85, y)], ink, 16)
    elif kind == "o":
        c.ell(cx, y + 10, 34, 46, fill=(90, 30, 25), out=ink, w=6)
    elif kind == "wavy":
        c.line(bez((cx - 100, y), (cx - 50, y - 40), (cx, y)) + bez((cx, y), (cx + 50, y + 40), (cx + 100, y))[1:], ink, 13)
    elif kind == "tongue":
        c.arc(cx, y - 50, 110, 85, 30, 150, ink, 14)
        c.rrect(cx - 28, y + 22, cx + 28, y + 85, 26, fill=(235, 90, 100), out=ink, w=5)
    elif kind == "grit":
        c.rrect(cx - 105, y - 35, cx + 105, y + 35, 14, fill=(255, 255, 255), out=ink, w=7)
        for i in range(1, 6):
            c.line([(cx - 105 + i * 35, y - 35), (cx - 105 + i * 35, y + 35)], ink, 5)
        c.line([(cx - 105, y), (cx + 105, y)], ink, 5)
    elif kind == "smirk":
        c.line(bez((cx - 90, y + 15), (cx, y + 30), (cx + 100, y - 25)), ink, 14)
        c.line([(cx + 100, y - 25), (cx + 112, y - 38)], ink, 12)
    elif kind == "teeth":
        c.chord(cx, y - 60, 125, 110, 20, 160, fill=(255, 255, 255), out=ink, w=7)


MOUTH_KINDS = ["smile", "grin", "frown", "flat", "o", "wavy", "tongue", "grit", "smirk", "teeth", "grin", "smile"]


# ------------------------------------------------------------------ face: емодзі
def g_emoji(rng):
    c = C(512, 512)
    base = rng.choice(SKIN)
    c.ell(256, 256, 244, fill=base, out=shade(base, 0.7), w=9)
    c.ell(190, 130, 120, 70, fill=tuple(min(255, v + 25) for v in base))  # блік
    c.ell(256, 256, 236, fill=None)
    # перемальовуємо блік м'якше: невелика світла пляма
    ek = rng.choice(EYE_KINDS)
    s = rng.uniform(0.85, 1.25)
    look = (rng.uniform(-1, 1), rng.uniform(-0.6, 0.8))
    ex = rng.choice([92, 100, 110])
    ey = rng.choice([195, 205, 215])
    ek2 = ek if rng.random() < 0.8 else rng.choice(EYE_KINDS)
    draw_eye(c, rng, ek, 256 - ex, ey, s, look)
    draw_eye(c, rng, ek2, 256 + ex, ey, s * (rng.choice([1, 1, 1.35, 0.7])), look)
    mk = rng.choice(MOUTH_KINDS)
    draw_mouth(c, rng, mk, rng.choice([365, 375, 385]))
    # брови
    br = rng.choice(["none", "none", "angry", "sad", "raised", "one"])
    if br == "angry":
        c.line([(150, 140), (225, 165)], INK, 18); c.line([(362, 140), (287, 165)], INK, 18)
    elif br == "sad":
        c.line([(150, 165), (225, 135)], INK, 16); c.line([(362, 165), (287, 135)], INK, 16)
    elif br == "raised":
        c.arc(160, 150, 55, 40, 200, 340, INK, 14); c.arc(352, 150, 55, 40, 200, 340, INK, 14)
    elif br == "one":
        c.line([(150, 150), (225, 150)], INK, 16); c.arc(352, 140, 55, 40, 200, 340, INK, 14)
    # аксесуари
    for ex_ in rng.sample(["blush", "tears", "sweat", "none", "none", "stream"], k=rng.choice([1, 1, 2])):
        if ex_ == "blush":
            for sx in (-1, 1):
                c.ell(256 + sx * 150, 310, 42, 24, fill=(255, 110, 130))
        elif ex_ == "sweat":
            c.poly(bez((420, 90), (470, 165), (420, 190), 12) + bez((420, 190), (370, 165), (420, 90), 12), fill=(110, 190, 255), out=(40, 120, 200), w=4)
        elif ex_ in ("tears", "stream"):
            for sx in (-1, 1):
                x = 256 + sx * 100
                if ex_ == "stream":
                    c.poly([(x - 18, 250), (x + 18, 250), (x + 40, 430), (x - 40, 430)], fill=(90, 190, 255))
                else:
                    c.ell(x + sx * 12, 305, 22, 34, fill=(90, 190, 255), out=(40, 120, 200), w=4)
    return Item(c.done(), "face", name="emoji")


# ------------------------------------------------------------------ face: монстри/роботи/прибульці
def g_monster(rng):
    c = C(512, 512)
    kind = rng.choice(["blob", "blob", "robot", "alien", "cyclops"])
    if kind in ("blob", "cyclops"):
        col = hsv(rng.random(), rng.uniform(0.45, 0.8), rng.uniform(0.7, 0.95))
        edge = shade(col, 0.6)
        for _ in range(rng.choice([0, 2, 3])):          # роги / вуха
            x = rng.choice([110, 140, 380, 400])
            hc = rng.choice([(245, 235, 200), shade(col, 0.7)])
            c.poly([(x - 40, 120), (x + (-30 if x < 256 else 30), 10), (x + 40, 130)], fill=hc, out=edge, w=5)
        c.ell(256, 270, 238, 220, fill=col, out=edge, w=9)
        for _ in range(rng.randint(3, 9)):               # плями
            c.ell(rng.randint(80, 430), rng.randint(110, 440), rng.randint(8, 22), fill=shade(col, rng.choice([0.85, 1.15])))
        n = 1 if kind == "cyclops" else rng.randint(2, 5)
        eyes = []
        if n == 1:
            eyes = [(256, 190, 85)]
        else:
            for _ in range(n * 8):
                if len(eyes) >= n: break
                x, y, r = rng.randint(120, 390), rng.randint(110, 270), rng.randint(30, 62)
                if all(math.hypot(x - a, y - b) > (r + q) * 0.95 for a, b, q in eyes):
                    eyes.append((x, y, r))
        for x, y, r in eyes:
            c.ell(x, y, r, fill=(255, 255, 255), out=INK, w=5)
            lx, ly = rng.uniform(-0.4, 0.4) * r, rng.uniform(-0.3, 0.5) * r
            c.ell(x + lx, y + ly, r * 0.45, fill=rng.choice([INK, (20, 20, 20), shade(col, 0.4)]))
        # зубата паща
        my = rng.randint(345, 385)
        c.chord(256, my - 60, 165, 120, 0, 180, fill=(70, 20, 30), out=INK, w=6)
        top = my - 60
        teeth = rng.randint(5, 9)
        xs = [256 - 150 + i * 300 / teeth for i in range(teeth + 1)]
        for i in range(teeth):
            ty = top + 4
            c.poly([(xs[i] + 4, ty), (xs[i + 1] - 4, ty), ((xs[i] + xs[i + 1]) / 2, ty + rng.randint(28, 55))], fill=(250, 250, 240), out=None)
    elif kind == "robot":
        met = rng.choice([(170, 180, 195), (200, 170, 120), (120, 150, 200), (190, 190, 190)])
        c.line([(256, 60), (256, 10)], shade(met, 0.6), 12)
        c.ell(256, 20, 20, fill=rng.choice([(235, 50, 50), (60, 220, 90), (255, 200, 40)]), out=INK, w=4)
        c.rrect(30, 60, 482, 490, 70, fill=met, out=shade(met, 0.55), w=10)
        for x, y in ((60, 90), (452, 90), (60, 460), (452, 460)):
            c.ell(x, y, 10, fill=shade(met, 0.6))
        led = rng.choice([(70, 230, 255), (80, 255, 120), (255, 70, 70), (255, 220, 60)])
        shape = rng.choice(["sq", "round", "visor"])
        if shape == "visor":
            c.rrect(70, 140, 442, 250, 40, fill=(20, 25, 35), out=INK, w=5)
            c.rrect(100, 170, 410, 220, 20, fill=led)
        else:
            for x in (140, 372):
                if shape == "sq":
                    c.rrect(x - 55, 150, x + 55, 260, 14, fill=(20, 25, 35), out=INK, w=5); c.rrect(x - 38, 168, x + 38, 242, 8, fill=led)
                else:
                    c.ell(x, 205, 58, fill=(20, 25, 35), out=INK, w=5); c.ell(x, 205, 38, fill=led)
        c.rrect(110, 330, 402, 440, 20, fill=(30, 34, 44), out=INK, w=6)
        for i in range(1, 8):
            c.line([(110 + i * 36.5, 335), (110 + i * 36.5, 435)], met, 8)
    else:  # alien
        col = rng.choice([(130, 220, 90), (150, 230, 160), (170, 200, 255), (220, 170, 255)])
        edge = shade(col, 0.6)
        c.ell(256, 215, 205, 215, fill=col, out=edge, w=9)
        c.poly(bez((70, 300), (150, 520), (256, 500), 14) + bez((256, 500), (362, 520), (442, 300), 14), fill=col, out=None)
        for sx in (-1, 1):
            pts = [(256 + sx * 30, 235), (256 + sx * 175, 170 + rng.randint(-10, 10)), (256 + sx * 150, 300), (256 + sx * 50, 285)]
            c.poly(pts, fill=(15, 15, 25), out=None)
            c.ell(256 + sx * 120, 215, 14, 8, fill=(255, 255, 255))
        c.ell(238, 345, 5, fill=edge); c.ell(274, 345, 5, fill=edge)
        c.line(bez((220, 400), (256, 420), (292, 400)), edge, 6)
    return Item(c.done(), "face", name="monster")


# ------------------------------------------------------------------ face: черепи, привиди, зомбі
def g_undead(rng):
    c = C(512, 512)
    kind = rng.choice(["skull", "skull", "skull", "ghost", "ghost", "zombie"])
    if kind == "skull":
        bone = rng.choice([(240, 238, 228), (240, 238, 228), (190, 255, 190), (255, 225, 140), (200, 220, 255)])
        edge = shade(bone, 0.4)
        c.ell(256, 195, 190, 185, fill=bone, out=edge, w=8)
        c.rrect(130, 310, 382, 495, 45, fill=bone, out=edge, w=8)
        c.ell(256, 330, 150, 60, fill=bone)
        st = rng.choice(["round", "angry", "x", "heart", "tall"])
        for sx in (-1, 1):
            x = 256 + sx * 82
            if st == "round": c.ell(x, 235, 55, 50, fill=(25, 25, 30))
            elif st == "tall": c.ell(x, 230, 42, 62, fill=(25, 25, 30))
            elif st == "angry": c.poly([(x - sx * 50, 190), (x + sx * 55, 230), (x + sx * 35, 290), (x - sx * 45, 285)], fill=(25, 25, 30))
            elif st == "heart": c.poly(heart(x, 235, 120), fill=(25, 25, 30))
            else:
                for a, b in (((-35, -35), (35, 35)), ((-35, 35), (35, -35))):
                    c.line([(x + a[0], 235 + a[1]), (x + b[0], 235 + b[1])], (25, 25, 30), 22)
            if rng.random() < 0.25:
                c.ell(x, 235, 12, fill=rng.choice([(255, 60, 60), (80, 255, 120)]))
        nz = rng.choice(["tri", "heart", "slit"])
        if nz == "tri": c.poly([(256, 285), (232, 340), (280, 340)], fill=(25, 25, 30))
        elif nz == "heart": c.poly(heart(256, 320, 55), fill=(25, 25, 30))
        else:
            c.ell(238, 325, 8, 14, fill=(25, 25, 30)); c.ell(274, 325, 8, 14, fill=(25, 25, 30))
        c.line([(165, 425), (347, 425)], edge, 6)
        for i in range(7):
            c.line([(180 + i * 25.5, 400), (180 + i * 25.5, 470)], edge, 6)
        if rng.random() < 0.5:
            c.line([(300, 40), (320, 80), (300, 110), (330, 150)], edge, 5)
    elif kind == "ghost":
        col = rng.choice([(250, 250, 255), (210, 235, 255), (255, 215, 235), (215, 255, 230)])
        edge = shade(col, 0.6)
        top = [(256 + 215 * math.cos(math.radians(a)), 235 - 215 * math.sin(math.radians(a))) for a in range(180, -1, -6)]
        hem = []
        for i in range(0, 21):
            x = 471 - i * 21.5
            hem.append((x, 470 + (22 if i % 2 else -10)))
        c.poly(top + hem, fill=col, out=edge, w=8)
        for sx in (-1, 1):
            c.ell(256 + sx * 80, 215, 26, 38, fill=INK)
            if rng.random() < 0.4:
                c.ell(256 + sx * 80 - 8, 200, 8, fill=(255, 255, 255))
            c.ell(256 + sx * 135, 300, 34, 20, fill=(255, 150, 170))
        c.ell(256, 320, 30, rng.choice([26, 45, 60]), fill=INK)
    else:  # zombie
        col = rng.choice([(150, 200, 120), (130, 190, 140), (170, 195, 110)])
        edge = shade(col, 0.55)
        c.ell(256, 256, 240, fill=col, out=edge, w=9)
        c.ell(165, 215, 58, fill=(255, 255, 235), out=INK, w=5); c.ell(172 + rng.randint(-8, 8), 222, 16, fill=INK)
        c.ell(350, 205, 42, fill=(255, 255, 235), out=INK, w=5); c.ell(346, 210, 11, fill=INK)
        c.line([(110, 130), (230, 160)], edge, 14)
        c.rrect(150, 340, 380, 420, 20, fill=(80, 30, 35), out=INK, w=6)
        for i in range(5):
            c.rrect(165 + i * 43, 340, 195 + i * 43, 372, 5, fill=(240, 240, 215))
        for i in range(4):
            c.line([(280 + i * 22, 90), (290 + i * 22, 150)], INK, 6)
        c.line([(272, 118), (360, 108)], INK, 6)
        c.line([(150, 300), (200, 300)], (120, 60, 70), 8)
    return Item(c.done(), "face", name="undead")


# ------------------------------------------------------------------ face: тварини
def g_animal(rng):
    c = C(512, 512)
    kind = rng.choice(["cat", "dog", "pig", "bear", "frog", "bunny"])
    fur = {"cat": [(250, 170, 70), (150, 150, 155), (60, 60, 65), (245, 245, 245)],
           "dog": [(205, 150, 95), (235, 220, 190), (110, 80, 60)],
           "pig": [(255, 170, 190)], "bear": [(150, 100, 60), (240, 240, 240), (60, 60, 60)],
           "frog": [(110, 200, 80)], "bunny": [(245, 245, 245), (230, 200, 170), (170, 170, 175)]}[kind]
    col = rng.choice(fur)
    edge = shade(col, 0.55)
    light = tuple(min(255, v + 45) for v in col)
    if kind == "cat":
        for sx in (-1, 1):
            c.poly([(256 + sx * 215, 255), (256 + sx * 190, 20), (256 + sx * 70, 120)], fill=col, out=edge, w=7)
            c.poly([(256 + sx * 185, 205), (256 + sx * 170, 70), (256 + sx * 100, 130)], fill=(255, 170, 185))
    elif kind == "dog":
        for sx in (-1, 1):
            c.ell(256 + sx * 215, 215, 62, 130, fill=shade(col, 0.7), out=edge, w=6)
    elif kind == "bear":
        for sx in (-1, 1):
            c.ell(256 + sx * 170, 75, 62, fill=col, out=edge, w=7); c.ell(256 + sx * 170, 80, 32, fill=light)
    elif kind == "pig":
        for sx in (-1, 1):
            c.poly([(256 + sx * 215, 200), (256 + sx * 200, 40), (256 + sx * 90, 95)], fill=shade(col, 0.9), out=edge, w=7)
    elif kind == "bunny":
        for sx in (-1, 1):
            c.ell(256 + sx * 95, 70, 52, 130, fill=col, out=edge, w=7); c.ell(256 + sx * 95, 80, 26, 95, fill=(255, 170, 190))
    c.ell(256, 285, 225, 205, fill=col, out=edge, w=9)
    if kind == "frog":
        for sx in (-1, 1):
            c.ell(256 + sx * 120, 100, 75, fill=col, out=edge, w=8)
    if kind in ("dog", "cat", "bear"):
        c.ell(256, 370, 120, 95, fill=light)
    if kind == "dog" and rng.random() < 0.7:
        c.ell(160, 210, 55, 60, fill=shade(col, 0.6))
    ey = 100 if kind == "frog" else 230
    for sx in (-1, 1):
        x = 256 + sx * (120 if kind == "frog" else 90)
        c.ell(x, ey, 36, 42, fill=(255, 255, 255), out=INK, w=5)
        c.ell(x + rng.randint(-8, 8), ey + rng.randint(-5, 12), 17, 22, fill=INK)
        c.ell(x - 6, ey - 8, 6, fill=(255, 255, 255))
    if kind == "pig":
        c.ell(256, 350, 90, 66, fill=(255, 130, 160), out=shade((255, 130, 160), 0.6), w=6)
        c.ell(225, 350, 14, 24, fill=(150, 50, 80)); c.ell(287, 350, 14, 24, fill=(150, 50, 80))
    else:
        c.poly([(226, 320), (286, 320), (256, 355)], fill=rng.choice([(40, 25, 30), (240, 120, 140)]), out=INK, w=3)
        c.line([(256, 355), (256, 380)], INK, 6)
        c.line(bez((256, 380), (230, 410), (200, 385)), INK, 6); c.line(bez((256, 380), (282, 410), (312, 385)), INK, 6)
    if kind == "cat":
        for sx in (-1, 1):
            for dy in (-14, 6, 26):
                c.line([(256 + sx * 100, 360 + dy), (256 + sx * 215, 345 + dy * 1.6)], (240, 240, 240), 4)
    if kind in ("bunny", "frog", "bear") and rng.random() < 0.5:
        c.rrect(236, 392, 276, 430, 8, fill=(255, 255, 255), out=INK, w=4)
    if kind == "frog":
        c.line(bez((130, 360), (256, 440), (382, 360)), INK, 9)
    if rng.random() < 0.3:
        for sx in (-1, 1):
            c.ell(256 + sx * 150, 320, 34, 20, fill=(255, 130, 150))
    return Item(c.done(), "face", name=kind)


# ------------------------------------------------------------------ face: каракулі (rage-стиль)
def g_doodle(rng):
    c = C(512, 512)
    bg = rng.choice([(255, 255, 255), (255, 245, 235), (250, 235, 225)])
    pts = [(256 + (232 + rng.uniform(-5, 5)) * math.cos(a / 40 * 2 * math.pi),
            256 + (228 + rng.uniform(-5, 5)) * math.sin(a / 40 * 2 * math.pi)) for a in range(40)]
    c.poly(pts, fill=bg, out=(20, 20, 20), w=8)
    ink = (20, 20, 20)
    ex = rng.choice(["derp", "angry", "smug", "cry", "stare", "wide"])
    if ex == "derp":
        c.ell(165, 200, 45, fill=(255, 255, 255), out=ink, w=7); c.ell(180, 215, 10, fill=ink)
        c.ell(350, 190, 70, fill=(255, 255, 255), out=ink, w=7); c.ell(335, 160, 12, fill=ink)
        c.line(wob(rng, bez((140, 330), (256, 400), (380, 330)), 3), ink, 8)
        c.rrect(240, 350, 290, 410, 14, fill=(255, 150, 160), out=ink, w=6)
    elif ex == "angry":
        c.line([(120, 150), (225, 200)], ink, 14); c.line([(392, 150), (287, 200)], ink, 14)
        c.ell(175, 235, 14, fill=ink); c.ell(337, 235, 14, fill=ink)
        zz = [(130 + i * 28, 370 + (22 if i % 2 else -10)) for i in range(10)]
        c.line(wob(rng, zz, 3), ink, 9)
    elif ex == "smug":
        c.line([(120, 190), (215, 205)], ink, 10); c.line([(300, 180), (395, 160)], ink, 10)
        c.arc(170, 235, 45, 25, 0, 180, ink, 9); c.arc(342, 235, 45, 25, 0, 180, ink, 9)
        c.line(wob(rng, bez((140, 340), (260, 410), (400, 300)), 3), ink, 9)
        c.line([(400, 300), (415, 285)], ink, 9)
    elif ex == "cry":
        c.line([(130, 160), (215, 140)], ink, 10); c.line([(382, 160), (297, 140)], ink, 10)
        for sx in (-1, 1):
            c.ell(256 + sx * 85, 215, 14, fill=ink)
            c.poly([(256 + sx * 85 - 12, 235), (256 + sx * 85 + 12, 235), (256 + sx * 100, 460), (256 + sx * 70, 460)], fill=(120, 200, 255))
        c.arc(256, 400, 90, 60, 200, 340, ink, 10)
    elif ex == "stare":
        for sx in (-1, 1):
            c.ell(256 + sx * 90, 215, 55, fill=(255, 255, 255), out=ink, w=7); c.ell(256 + sx * 90, 215, 8, fill=ink)
        c.line([(180, 380), (332, 380)], ink, 9)
    else:
        for sx in (-1, 1):
            c.ell(256 + sx * 90, 205, 62, fill=(255, 255, 255), out=ink, w=7); c.ell(256 + sx * 90 + rng.randint(-12, 12), 205 + rng.randint(-12, 12), 20, fill=ink)
        c.chord(256, 330, 130, 100, 0, 180, fill=(255, 255, 255), out=ink, w=8)
        for i in range(1, 8):
            c.line([(126 + i * 32.5, 335), (126 + i * 32.5, 400)], ink, 4)
    return Item(c.done(), "face", name="doodle")


# ------------------------------------------------------------------ face: цензура/глітч
def g_censor(rng):
    c = C(512, 512)
    kind = rng.choice(["bar", "mosaic", "glitch", "label", "qmark", "noise"])
    if kind == "bar":
        col = rng.choice([(12, 12, 12), (12, 12, 12), (255, 255, 255), (255, 60, 120), (255, 220, 40)])
        c.rrect(15, 15, 497, 497, rng.choice([0, 60, 250]), fill=col)
    elif kind == "mosaic":
        n = rng.choice([6, 8, 10])
        base = rng.choice([(230, 180, 150), (190, 140, 110), (120, 120, 125)])
        cs = 480 / n
        for i in range(n):
            for j in range(n):
                f = rng.uniform(0.7, 1.15)
                c.rrect(16 + i * cs, 16 + j * cs, 16 + (i + 1) * cs, 16 + (j + 1) * cs, 0, fill=shade(base, f))
    elif kind == "glitch":
        for _ in range(rng.randint(10, 18)):
            y, h = rng.randint(10, 470), rng.randint(12, 60)
            x0 = rng.randint(0, 180); x1 = rng.randint(330, 512)
            col = rng.choice([(0, 255, 240), (255, 0, 200), (20, 20, 20), (255, 255, 255), (70, 70, 255)])
            c.rrect(x0, y, x1, y + h, 0, fill=col)
    elif kind == "label":
        c.rrect(20, 150, 492, 360, 20, fill=(15, 15, 15), out=(255, 60, 60), w=10)
        c.text(256, 255, rng.choice(["CENSORED", "ERROR", "404", "NO FACE", "REDACTED"]), 78, (255, 60, 60))
    elif kind == "qmark":
        c.rrect(30, 30, 482, 482, 70, fill=rng.choice([(40, 40, 60), (120, 40, 160), (30, 90, 160)]))
        c.text(256, 262, "?", 420, (255, 255, 255))
    else:  # шум
        for i in range(48):
            for j in range(48):
                v = rng.randint(0, 255)
                c.rrect(16 + i * 10, 16 + j * 10, 26 + i * 10, 26 + j * 10, 0, fill=(v, v, v))
    return Item(c.done(), "face", name="censor")


# ------------------------------------------------------------------ eyes: окуляри
def g_glasses(rng):
    kind = rng.choice(["pixel", "round", "heart", "star", "aviator", "d3", "shutter", "nerd"])
    if kind == "pixel":
        rows = ["################ ################",
                "################ ################",
                "################ ################",
                "################ ################",
                " ##############   ############## ",
                "  ############     ############  "]
        px = 512 // 36
        c = C(512, px * 6 + 6)
        for r, row in enumerate(rows):
            for cc, ch in enumerate(row):
                if ch == "#":
                    c.rrect(cc * px, r * px + 3, (cc + 1) * px, (r + 1) * px + 3, 0, fill=(10, 10, 10))
        for cc, r in ((2, 1), (3, 1), (2, 2), (20, 1), (21, 1), (20, 2)):
            c.rrect(cc * px, r * px + 3, (cc + 1) * px, (r + 1) * px + 3, 0, fill=(235, 235, 235))
        return Item(c.done(), "eyes", mult=1.05, name="glasses")
    c = C(512, 220)
    fr = rng.choice([(15, 15, 15), (230, 190, 40), (230, 60, 90), (60, 120, 230), (250, 250, 250)])
    lens = rng.choice([(25, 25, 35), (255, 90, 160), (255, 200, 40), (70, 200, 255), (130, 40, 200)])
    if kind == "round":
        for sx in (-1, 1):
            c.ell(256 + sx * 92, 110, 82, fill=lens, out=fr, w=14)
            c.arc(256 + sx * 92, 110, 55, 55, 200, 250, (255, 255, 255), 8)
        c.arc(256, 95, 24, 18, 200, 340, fr, 10)
        c.line([(10, 100), (22, 100)], fr, 10); c.line([(490, 100), (502, 100)], fr, 10)
    elif kind == "heart":
        for sx in (-1, 1):
            c.poly(heart(256 + sx * 92, 118, 150), fill=rng.choice([(235, 40, 80), (255, 110, 170)]), out=(120, 10, 40), w=8)
        c.line([(236, 80), (276, 80)], (120, 10, 40), 8)
    elif kind == "star":
        for sx in (-1, 1):
            c.poly(star(256 + sx * 95, 112, 100, inner=0.5), fill=lens, out=fr, w=9)
        c.line([(240, 100), (272, 100)], fr, 8)
    elif kind == "aviator":
        for sx in (-1, 1):
            x = 256 + sx * 92
            c.poly(bez((x - 80, 40), (x, 20), (x + 80, 40), 10) + bez((x + 80, 40), (x + 85, 170), (x, 200), 10) + bez((x, 200), (x - 85, 170), (x - 80, 40), 10),
                   fill=(30, 40, 35), out=(235, 195, 70), w=9)
            c.ell(x - 28, 70, 20, 12, fill=(120, 130, 125))
        c.line(bez((190, 50), (256, 20), (322, 50)), (235, 195, 70), 8)
    elif kind == "d3":
        c.rrect(15, 30, 497, 190, 16, fill=(245, 245, 245), out=(30, 30, 30), w=8)
        c.rrect(45, 55, 225, 165, 8, fill=(235, 50, 50)); c.rrect(287, 55, 467, 165, 8, fill=(40, 200, 235))
    elif kind == "shutter":
        for sx in (-1, 1):
            x = 256 + sx * 95
            for i in range(6):
                c.rrect(x - 90, 30 + i * 30, x + 90, 30 + i * 30 + 20, 4, fill=lens)
            c.rrect(x - 90, 30, x + 90, 190, 6, out=fr, w=5)
        c.line([(250, 60), (262, 60)], fr, 8)
    else:  # nerd
        for sx in (-1, 1):
            c.rrect(256 + sx * 92 - 85, 25, 256 + sx * 92 + 85, 195, 38, fill=(220, 240, 255, 110), out=(20, 20, 20), w=16)
            c.line([(256 + sx * 92 - 55, 60), (256 + sx * 92 - 30, 45)], (255, 255, 255), 7)
        c.rrect(228, 80, 284, 120, 6, fill=(235, 220, 190), out=(150, 120, 80), w=3)
    return Item(c.done(), "eyes", mult=1.05, name="glasses")


# ------------------------------------------------------------------ eyes: очі
def g_eyes(rng):
    c = C(512, 256)
    kind = rng.choice(["googly", "anime", "x", "spiral", "laser", "heart", "dollar", "tired", "star"])
    for sx in (-1, 1):
        x, y = 256 + sx * 92, 128
        if kind == "googly":
            c.ell(x, y, 82, fill=(255, 255, 255), out=(30, 30, 30), w=7)
            a = rng.uniform(0, 6.28); r = 28
            px_, py_ = x + r * math.cos(a), y + r * math.sin(a)
            c.ell(px_, py_, 36, fill=(15, 15, 15)); c.ell(px_ - 10, py_ - 14, 11, fill=(255, 255, 255))
        elif kind == "anime":
            col = hsv(rng.random(), 0.6, 0.9)
            c.ell(x, y, 66, 82, fill=(255, 255, 255), out=(30, 30, 30), w=6)
            c.ell(x, y + 4, 52, 68, fill=col); c.ell(x, y + 6, 26, 34, fill=(15, 15, 25))
            c.ell(x - 18, y - 24, 16, fill=(255, 255, 255)); c.ell(x + 20, y + 25, 8, fill=(255, 255, 255))
        elif kind == "x":
            for a, b in (((-55, -55), (55, 55)), ((-55, 55), (55, -55))):
                c.line([(x + a[0], y + a[1]), (x + b[0], y + b[1])], (235, 40, 50), 24)
        elif kind == "spiral":
            c.ell(x, y, 80, fill=(255, 255, 255), out=(30, 30, 30), w=6)
            pts = [(x + (3 + t * 1.15) * math.cos(t * 0.22 * sx), y + (3 + t * 1.15) * math.sin(t * 0.22 * sx)) for t in range(0, 60)]
            c.line(pts, (30, 30, 30), 7)
        elif kind == "laser":
            for r, a in ((95, (255, 40, 30, 70)), (70, (255, 60, 40, 120)), (48, (255, 90, 60, 200)), (26, (255, 240, 230, 255))):
                c.ell(x, y, r, fill=a)
        elif kind == "heart":
            c.poly(heart(x, y + 5, 120), fill=(235, 35, 75), out=(140, 10, 40), w=6)
            c.ell(x - 20, y - 18, 10, 7, fill=(255, 190, 200))
        elif kind == "dollar":
            c.ell(x, y, 80, fill=(70, 200, 90), out=(20, 110, 40), w=8)
            c.text(x, y, "$", 120, (255, 255, 255))
        elif kind == "tired":
            c.ell(x, y + 40, 78, 30, fill=(120, 80, 150))
            c.ell(x, y, 68, 58, fill=(255, 250, 245), out=(30, 30, 30), w=5)
            c.ell(x, y, 18, fill=(15, 15, 15))
            c.chord(x, y, 70, 60, 180, 360, fill=(235, 190, 170), out=(30, 30, 30), w=5)
            c.ell(x, y + 8, 18, fill=(15, 15, 15))
            for i in range(3):
                c.line([(x - 55 + i * 55, y - 48), (x - 55 + i * 55, y - 36)], (30, 30, 30), 5)
        else:
            c.poly(star(x, y, 85, inner=0.45), fill=(255, 225, 50), out=(190, 130, 0), w=7)
            c.ell(x, y, 18, fill=(15, 15, 15))
    return Item(c.done(), "eyes", mult=1.0, name="eyes")


# ------------------------------------------------------------------ nose: носи й вуса
def g_nose(rng):
    kind = rng.choice(["clown", "pig", "mustache", "mustache", "dog", "bandage", "carrot"])
    if kind == "clown":
        c = C(256, 256)
        col = rng.choice([(225, 30, 40), (255, 220, 40), (60, 200, 90), (60, 130, 255), (250, 120, 200)])
        c.ell(128, 128, 118, fill=col, out=shade(col, 0.6), w=7)
        c.ell(90, 85, 36, 24, fill=tuple(min(255, v + 90) for v in col))
        return Item(c.done(), "nose", mult=1.05, name="nose")
    if kind == "pig":
        c = C(256, 200)
        c.ell(128, 100, 118, 90, fill=(255, 140, 170), out=(190, 80, 110), w=7)
        c.ell(90, 100, 20, 36, fill=(150, 50, 85)); c.ell(166, 100, 20, 36, fill=(150, 50, 85))
        return Item(c.done(), "nose", mult=1.45, name="nose")
    if kind == "dog":
        c = C(256, 200)
        c.poly(bez((20, 40), (128, 0), (236, 40), 12) + bez((236, 40), (200, 150), (128, 190), 12) + bez((128, 190), (56, 150), (20, 40), 12),
               fill=(25, 25, 30), out=(5, 5, 8), w=5)
        c.ell(90, 55, 36, 14, fill=(130, 130, 140))
        return Item(c.done(), "nose", mult=1.35, name="nose")
    if kind == "carrot":
        c = C(512, 220)
        c.poly([(60, 40), (500, 110), (60, 180)], fill=(255, 150, 40), out=(190, 90, 10), w=6)
        for x in (150, 230, 310):
            c.line([(x, 70 + (x - 150) * 0.05), (x + 25, 85)], (200, 100, 20), 5)
        c.ell(60, 110, 50, 74, fill=(255, 150, 40), out=(190, 90, 10), w=6)
        return Item(c.done(), "nose", mult=2.4, dy=0.0, name="nose")
    if kind == "bandage":
        c = C(256, 160)
        c.rrect(10, 40, 246, 120, 20, fill=(240, 205, 170), out=(190, 150, 110), w=5)
        c.rrect(100, 40, 156, 120, 0, fill=(225, 190, 155))
        for x in (115, 128, 141):
            for y in (65, 80, 95):
                c.ell(x, y, 2.5, fill=(190, 150, 110))
        return Item(c.done(), "nose", mult=1.6, name="nose")
    # вуса
    c = C(512, 200)
    col = rng.choice([(40, 25, 15), (20, 20, 20), (150, 80, 30), (210, 210, 210), (200, 140, 50)])
    style = rng.choice(["handle", "chevron", "pencil"])
    if style == "handle":
        for sx in (-1, 1):
            top = bez((256, 50), (256 + sx * 120, 0), (256 + sx * 215, 60), 16)
            bot = bez((256 + sx * 215, 60), (256 + sx * 250, 20), (256 + sx * 230, -10 + 40), 12)
            curl = [(256 + sx * 215, 60), (256 + sx * 235, 25), (256 + sx * 215, 10)]
            back = bez((256 + sx * 195, 100), (256 + sx * 120, 150), (256, 100), 16)
            c.poly(top + [(256 + sx * 240, 40), (256 + sx * 232, 15), (256 + sx * 205, 20)] + [(256 + sx * 205, 70)] + back, fill=col)
    elif style == "chevron":
        c.poly([(256, 55), (440, 50), (500, 130), (400, 95), (256, 110), (112, 95), (12, 130), (72, 50)], fill=col)
    else:
        c.rrect(30, 70, 482, 115, 22, fill=col)
        c.rrect(246, 40, 266, 80, 0, fill=col)
    return Item(c.done(), "nose", mult=1.9, dy=0.10, name="mustache")


# ------------------------------------------------------------------ head: капелюхи/роги/німби
def g_hats(rng):
    kind = rng.choice(["party", "crown", "tophat", "beanie", "santa", "halo", "devil", "catears", "propeller", "cowboy", "bunny"])
    a = hsv(rng.random(), 0.75, 0.95)
    if kind == "party":
        c = C(512, 512)
        c.poly([(256, 20), (60, 495), (452, 495)], fill=a, out=shade(a, 0.6), w=7)
        for y in range(120, 480, 62):
            xl = 256 - (y - 20) * 196 / 475
            c.line([(xl + 12, y), (512 - xl - 12, y + 36)], hsv(rng.random(), 0.2, 1.0), 13)
        c.ell(256, 22, 34, fill=(255, 235, 120), out=(200, 150, 0), w=4)
        return Item(c.done(), "head", mult=0.85, name="hat")
    if kind == "crown":
        c = C(512, 300)
        g = rng.choice([(255, 200, 40), (225, 225, 235)])
        c.poly([(30, 270), (30, 60), (140, 150), (256, 20), (372, 150), (482, 60), (482, 270)], fill=g, out=shade(g, 0.6), w=8)
        for x, col in ((110, (220, 40, 60)), (256, (60, 120, 230)), (402, (40, 190, 110))):
            c.ell(x, 235, 24, fill=col, out=shade(col, 0.6), w=4)
        for p in ((30, 60), (256, 20), (482, 60)):
            c.ell(p[0], p[1], 16, fill=(255, 255, 255), out=shade(g, 0.6), w=4)
        return Item(c.done(), "head", mult=0.85, name="hat")
    if kind == "tophat":
        c = C(512, 440)
        c.rrect(110, 20, 402, 350, 14, fill=(25, 25, 30), out=(0, 0, 0), w=4)
        c.rrect(110, 270, 402, 320, 0, fill=a)
        c.ell(256, 380, 250, 52, fill=(25, 25, 30), out=(0, 0, 0), w=4)
        c.rrect(110, 350, 402, 400, 0, fill=(25, 25, 30))
        return Item(c.done(), "head", mult=1.05, name="hat")
    if kind == "beanie":
        c = C(512, 400)
        c.chord(256, 330, 230, 300, 180, 360, fill=a, out=shade(a, 0.6), w=7)
        c.rrect(26, 300, 486, 390, 30, fill=shade(a, 0.85), out=shade(a, 0.55), w=6)
        for x in range(60, 470, 36):
            c.line([(x, 306), (x, 384)], shade(a, 0.6), 5)
        c.ell(256, 40, 46, fill=(250, 250, 250), out=(190, 190, 190), w=4)
        return Item(c.done(), "head", mult=1.0, name="hat")
    if kind == "santa":
        c = C(512, 420)
        c.poly(bez((30, 340), (60, 20), (330, 0), 20) + bez((330, 0), (440, 20), (480, 190), 12) + [(486, 340)], fill=(215, 30, 40), out=(130, 10, 20), w=7)
        c.rrect(10, 320, 502, 410, 40, fill=(250, 250, 250), out=(200, 200, 200), w=5)
        c.ell(470, 195, 42, fill=(250, 250, 250), out=(200, 200, 200), w=5)
        return Item(c.done(), "head", mult=1.0, name="hat")
    if kind == "halo":
        c = C(512, 200)
        for r, al in ((1.0, 70), (0.9, 110)):
            c.ell(256, 100, 190 * r, 55 * r, fill=(255, 235, 120, al))
        c.ell(256, 100, 175, 45, fill=None, out=(255, 215, 60), w=18)
        return Item(c.done(), "head", mult=0.9, dy=-0.1, name="hat")
    if kind == "devil":
        c = C(512, 300)
        for sx in (-1, 1):
            c.poly(bez((256 + sx * 160, 290), (256 + sx * 260, 250), (256 + sx * 215, 20), 14) + bez((256 + sx * 215, 20), (256 + sx * 120, 130), (256 + sx * 60, 290), 14),
                   fill=(215, 30, 40), out=(110, 5, 15), w=7)
        return Item(c.done(), "head", mult=1.0, dy=0.04, name="hat")
    if kind == "catears":
        c = C(512, 300)
        col = rng.choice([(255, 120, 190), (30, 30, 35), (250, 250, 250)])
        for sx in (-1, 1):
            c.poly([(256 + sx * 185, 285), (256 + sx * 195, 20), (256 + sx * 60, 215)], fill=col, out=shade(col, 0.5), w=7)
            c.poly([(256 + sx * 170, 240), (256 + sx * 178, 80), (256 + sx * 95, 205)], fill=(255, 175, 195))
        c.arc(256, 400, 270, 150, 200, 340, shade(col, 0.8), 18)
        return Item(c.done(), "head", mult=1.0, dy=0.03, name="hat")
    if kind == "propeller":
        c = C(512, 330)
        c.chord(256, 300, 230, 250, 180, 360, fill=a, out=shade(a, 0.6), w=7)
        c.rrect(30, 270, 482, 310, 16, fill=shade(a, 0.8), out=shade(a, 0.5), w=5)
        c.line([(256, 55), (256, 30)], (60, 60, 60), 10)
        c.poly([(256, 28), (130, 10), (140, 40)], fill=(255, 220, 60), out=(150, 110, 0), w=4)
        c.poly([(256, 28), (382, 10), (372, 40)], fill=(255, 90, 90), out=(150, 30, 30), w=4)
        c.ell(256, 28, 12, fill=(60, 60, 60))
        return Item(c.done(), "head", mult=0.95, name="hat")
    if kind == "cowboy":
        c = C(512, 300)
        col = (150, 95, 50)
        c.poly(bez((20, 120), (140, 220), (256, 215), 12) + bez((256, 215), (370, 220), (492, 120), 12) + bez((492, 120), (480, 250), (420, 260), 8) + [(256, 280)] + bez((92, 260), (30, 250), (20, 120), 8),
               fill=col, out=shade(col, 0.5), w=6)
        c.poly(bez((130, 200), (110, 20), (256, 60), 14) + bez((256, 60), (400, 20), (382, 200), 14), fill=shade(col, 1.1), out=shade(col, 0.5), w=6)
        c.rrect(132, 150, 380, 185, 0, fill=(60, 35, 20))
        return Item(c.done(), "head", mult=1.25, dy=0.02, name="hat")
    c = C(512, 512)  # bunny
    col = rng.choice([(250, 250, 250), (240, 200, 160)])
    for sx in (-1, 1):
        c.ell(256 + sx * 90, 250, 55, 235, fill=col, out=shade(col, 0.6), w=7)
        c.ell(256 + sx * 90, 270, 28, 185, fill=(255, 175, 195))
    return Item(c.done(), "head", mult=0.9, dy=0.05, name="hat")


_GEN = {"emoji": g_emoji, "monster": g_monster, "undead": g_undead, "animal": g_animal, "doodle": g_doodle,
        "censor": g_censor, "glasses": g_glasses, "eyes": g_eyes, "nose": g_nose, "hats": g_hats}


def generate(group, rng=None):
    rng = rng or random.Random()
    it = _GEN[group](rng)
    it.name = group + ":" + it.name
    return it


def random_item(groups, rng=None):
    rng = rng or random.Random()
    return generate(rng.choice(list(groups)), rng)
