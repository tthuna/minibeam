"""Dessine les textures du décor (publicités, tribunes, façades) et assemble l'atlas d'arbres.
Usage : uv run --with numpy,pillow,scipy python tools/build_textures.py dossier_des_arbres"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

OUT = Path(__file__).parent.parent / "assets/textures"
rng = np.random.default_rng(58)
font = lambda n: ImageFont.truetype("C:/Windows/Fonts/ariblk.ttf", n)

# Arbres : la couleur déborde dans le transparent pour éviter les halos
atlas = Image.new("RGBA", (2048, 512))
for k, t in enumerate(("tree_small_02", "jacaranda_tree", "island_tree_02", "fir_tree_01")):
    a = np.array(Image.open(Path(sys.argv[1]) / f"{t}.png").convert("RGBA"))
    i = distance_transform_edt(a[..., 3] < 200, return_distances=False, return_indices=True)
    a[..., :3] = a[..., :3][tuple(i)]
    atlas.paste(Image.fromarray(a), (k * 512, 0))
atlas.save(OUT / "trees.png", optimize=True)

# Publicités : 8 bandes, deux moitiés par bande ; marques fictives
ads = Image.new("RGB", (2048, 1024))
d = ImageDraw.Draw(ads)
for k, (text, bg, fg) in enumerate((
    ("MAGNY-COURS  ·  NEVERS", "#10204a", "white"), ("MINIBEAM RACING", "#e8590c", "white"),
    ("CIRCUIT DE NEVERS", "white", "#b3121d"), ("BOXER OIL  10W-60", "#f2c200", "#111111"),
    ("NIÈVRE  58", "#0b6b3a", "white"), ("ADHÉRENCE  PNEUS", "#111111", "#f2c200"),
    ("TURBO CAFÉ", "#b3121d", "white"), ("PLEIADES  MOTORSPORT", "#1440a0", "#ffd84a"))):
    y = k * 128
    d.rectangle((0, y, 2048, y + 128), fill=bg)
    d.text((1024, y + 62), text, font=font(92), fill=fg, anchor="mm")
    d.rectangle((0, y + 122, 2048, y + 128), fill="#777777")
ads.save(OUT / "ads.jpg", quality=90)

# Tribunes : 4 rangées de spectateurs et de sièges
seats = Image.new("RGB", (2048, 512), "#1c3f8f")
d = ImageDraw.Draw(seats)
for r in range(4):
    for i in range(64):
        x, y = i * 32, r * 128
        d.rounded_rectangle((x + 3, y + 40, x + 29, y + 128), 6, fill="#2450b0" if (i // 8 + r) % 2 else "#c8ccd4")
        if rng.random() < 0.62:
            c = tuple(int(v) for v in rng.choice([[200, 30, 30], [30, 60, 170], [235, 235, 235], [25, 25, 30], [230, 190, 40], [60, 120, 70], [120, 120, 130]]))
            skin = tuple(int(v) for v in rng.choice([[226, 180, 150], [190, 135, 100], [120, 80, 55]]))
            d.rounded_rectangle((x + 5, y + 48, x + 27, y + 128), 8, fill=c)
            d.ellipse((x + 9, y + 18, x + 23, y + 46), fill=skin)
            d.pieslice((x + 8, y + 15, x + 24, y + 42), 180, 360, fill=tuple(int(v) for v in rng.integers(20, 110, 3)))
        else:
            d.rectangle((x, y, x + 32, y + 39), fill="#15171c")
seats.save(OUT / "seats.jpg", quality=88)

# Façade : une travée de 12 m, porte de garage en bas et baies vitrées en haut
f = Image.new("RGB", (1024, 1024), "#d9dbde")
d = ImageDraw.Draw(f)
for y in (330, 640):
    d.rectangle((0, y, 1024, y + 26), fill="#9aa0a8")
for x in range(0, 1024, 256):
    for y0, y1 in ((60, 320), (370, 630)):
        d.rectangle((x + 10, y0, x + 246, y1), fill="#20303f")
        d.polygon([(x + 10, y1), (x + 10, y1 - 90), (x + 190, y0), (x + 246, y0), (x + 246, y0 + 30)], fill="#3b556b")
        d.rectangle((x + 124, y0, x + 132, y1), fill="#c5c9ce")
for x in (40, 544):
    d.rectangle((x, 700, x + 440, 1024), fill="#b9bfc6")
    for y in range(700, 1024, 36):
        d.line((x, y, x + 440, y), fill="#858c95", width=4)
d.rectangle((0, 0, 1024, 40), fill="#1440a0")
a = np.array(f).astype(float) + rng.normal(0, 3, (1024, 1024, 1))
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(OUT / "facade.jpg", quality=90)
