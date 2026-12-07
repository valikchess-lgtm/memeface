"""Генерує стартовий набір стікерів у папку memes/ (оригінальні малюнки).
Запуск: python make_assets.py
Префікс імені файлу задає, куди ставити мем: face_ / eyes_ / nose_ / head_
"""
import os
from PIL import Image, ImageDraw

S = 4          # супер-семплінг для гладких країв
N = 512 * S
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memes")
os.makedirs(OUT, exist_ok=True)


def save(img, name):
    img = img.resize((img.width // S, img.height // S), Image.LANCZOS)
    img.save(os.path.join(OUT, name))


def canvas(w=N, h=N):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def emoji_base(d, color=(255, 205, 40), edge=(214, 150, 10)):
    m = 12 * S
    d.ellipse([m, m, N - m, N - m], fill=color, outline=edge, width=10 * S)


# --- face_cry_laugh: "сміюсь до сліз" ---
img, d = canvas()
emoji_base(d)
for sx in (-1, 1):
    cx = N // 2 + sx * 135 * S
    d.line([(cx - sx * 70 * S, 190 * S), (cx + sx * 20 * S, 215 * S), (cx - sx * 70 * S, 250 * S)],
           fill=(70, 40, 10), width=22 * S, joint="curve")
    d.ellipse([cx - 40 * S, 255 * S, cx + 40 * S, 400 * S], fill=(90, 190, 255), outline=(40, 120, 200), width=5 * S)
d.chord([110 * S, 250 * S, 402 * S, 470 * S], 0, 180, fill=(90, 30, 20))
d.chord([150 * S, 310 * S, 362 * S, 440 * S], 0, 180, fill=(235, 90, 90))
d.rectangle([140 * S, 285 * S, 372 * S, 330 * S], fill=(255, 255, 255))
save(img, "face_cry_laugh.png")

# --- face_skull: череп 💀 ---
img, d = canvas()
d.ellipse([70 * S, 20 * S, 442 * S, 360 * S], fill=(240, 240, 235), outline=(60, 60, 60), width=8 * S)
d.rounded_rectangle([150 * S, 300 * S, 362 * S, 490 * S], radius=40 * S, fill=(240, 240, 235), outline=(60, 60, 60), width=8 * S)
for sx in (-1, 1):
    cx = N // 2 + sx * 85 * S
    d.ellipse([cx - 55 * S, 190 * S, cx + 55 * S, 300 * S], fill=(25, 25, 25))
d.polygon([(256 * S, 320 * S), (230 * S, 370 * S), (282 * S, 370 * S)], fill=(25, 25, 25))
for x in range(185, 340, 31):
    d.line([(x * S, 420 * S), (x * S, 480 * S)], fill=(60, 60, 60), width=7 * S)
d.line([(170 * S, 430 * S), (342 * S, 430 * S)], fill=(60, 60, 60), width=7 * S)
save(img, "face_skull.png")

# --- face_poker: байдуже обличчя ---
img, d = canvas()
emoji_base(d)
for sx in (-1, 1):
    cx = N // 2 + sx * 100 * S
    d.ellipse([cx - 38 * S, 190 * S, cx + 38 * S, 290 * S], fill=(60, 35, 10))
    d.line([(cx - 70 * S, 170 * S), (cx + 70 * S, 170 * S)], fill=(150, 100, 20), width=14 * S)
d.line([(170 * S, 390 * S), (342 * S, 390 * S)], fill=(60, 35, 10), width=20 * S)
save(img, "face_poker.png")

# --- face_censor: чорна цензурна плашка ---
img, d = canvas()
d.rounded_rectangle([20 * S, 20 * S, N - 20 * S, N - 20 * S], radius=60 * S, fill=(15, 15, 15))
save(img, "face_censor.png")

# --- eyes_deal_with_it: піксельні окуляри ---
W, H = N, N // 3
img, d = canvas(W, H)
px = 32 * S
rows = ["################ ################",
        "################ ################",
        "################ ################",
        "################ ################",
        " ##############   ############## ",
        "  ############     ############  "]
total = 36 * px
x0 = (W - total) // 2 if total < W else 0
px = W // 36
x0 = 0
for r, row in enumerate(rows):
    for c, ch in enumerate(row):
        if ch == "#":
            d.rectangle([x0 + c * px, r * px + 20 * S, x0 + (c + 1) * px - 1, (r + 1) * px + 20 * S - 1], fill=(10, 10, 10))
# білі відблиски
for c, r in ((2, 1), (3, 1), (2, 2), (20, 1), (21, 1), (20, 2)):
    d.rectangle([x0 + c * px, r * px + 20 * S, x0 + (c + 1) * px - 1, (r + 1) * px + 20 * S - 1], fill=(235, 235, 235))
save(img, "eyes_deal_with_it.png")

# --- eyes_googly: вирячені очі ---
W, H = N, N // 2
img, d = canvas(W, H)
for sx, pup in ((-1, (-30, 40)), (1, (25, 55))):
    cx = W // 2 + sx * 130 * S
    cy = H // 2
    d.ellipse([cx - 120 * S, cy - 120 * S, cx + 120 * S, cy + 120 * S], fill=(255, 255, 255), outline=(30, 30, 30), width=8 * S)
    px_, py_ = cx + pup[0] * S, cy + pup[1] * S
    d.ellipse([px_ - 50 * S, py_ - 50 * S, px_ + 50 * S, py_ + 50 * S], fill=(15, 15, 15))
    d.ellipse([px_ - 25 * S, py_ - 35 * S, px_ - 5 * S, py_ - 15 * S], fill=(255, 255, 255))
save(img, "eyes_googly.png")

# --- eyes_censor: чорна смужка на очі ---
W, H = N, N // 4
img, d = canvas(W, H)
d.rectangle([0, 0, W, H], fill=(10, 10, 10))
save(img, "eyes_censor.png")

# --- eyes_laser: червоні лазерні очі ---
W, H = N, N // 2
img, d = canvas(W, H)
for sx in (-1, 1):
    cx = W // 2 + sx * 130 * S
    cy = H // 2
    for r, a in ((110, 60), (80, 110), (55, 190), (30, 255)):
        col = (255, 40, 30, a) if r > 30 else (255, 235, 220, 255)
        d.ellipse([cx - r * S, cy - r * S, cx + r * S, cy + r * S], fill=col)
save(img, "eyes_laser.png")

# --- nose_clown: клоунський ніс ---
img, d = canvas()
d.ellipse([20 * S, 20 * S, N - 20 * S, N - 20 * S], fill=(225, 30, 40), outline=(150, 10, 20), width=10 * S)
d.ellipse([120 * S, 100 * S, 230 * S, 190 * S], fill=(255, 150, 150))
save(img, "nose_clown.png")

# --- head_party_hat: святковий ковпак ---
W, H = N, N
img, d = canvas(W, H)
d.polygon([(256 * S, 20 * S), (60 * S, 490 * S), (452 * S, 490 * S)], fill=(60, 120, 230), outline=(30, 60, 150))
for i, y in enumerate(range(130, 480, 70)):
    xl = 256 - (y - 20) * 196 / 470
    d.line([(xl * S + 10 * S, y * S), ((512 - xl) * S - 10 * S, (y + 40) * S)], fill=(255, 220, 60), width=14 * S)
d.ellipse([226 * S, 0, 286 * S, 55 * S], fill=(255, 90, 140))
save(img, "head_party_hat.png")

# --- head_crown: корона ---
img, d = canvas(N, N // 2)
pts = [(30, 230), (30, 60), (140, 140), (256, 20), (372, 140), (482, 60), (482, 230)]
d.polygon([(x * S, y * S) for x, y in pts], fill=(255, 200, 40), outline=(170, 115, 0))
d.rectangle([30 * S, 200 * S, 482 * S, 250 * S], fill=(255, 200, 40), outline=(170, 115, 0), width=6 * S)
for x, c in ((120, (220, 40, 60)), (256, (60, 120, 230)), (392, (40, 190, 110))):
    d.ellipse([(x - 22) * S, 205 * S, (x + 22) * S, 245 * S], fill=c)
save(img, "head_crown.png")
print("Готово:", OUT, sorted(os.listdir(OUT)))
