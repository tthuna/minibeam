"""Dessine la carrosserie dépliée de chaque voiture dans assets/models/<nom>.png.
Alpha = matière : 255 peinture, 128 vitre, 64 optique brillante, 0 plastique mat.
Usage : uv run --with numpy,pillow,scipy python tools/build_car_textures.py [voiture...]"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from car_specs import load

OUT = Path(__file__).parent.parent / "assets/models"
S = 1200  # pixels par mètre, réduit de moitié à l'écriture
LEN, TALL, WIDE = 4.5, 1.5, 1.8
W, H = int(LEN * S), int((TALL * 3 + WIDE) * S)
PAINT, GLASS, LAMP, MATTE = 255, 128, 64, 0
BLACK = (14, 14, 16)


class View:
    """Projette (u, v) en mètres vers l'atlas ; doit rester d'accord avec uv() dans build_cars.py."""
    def __init__(self, d, kind):
        self.d, self.kind = d, kind

    def p(self, u, v):
        k = self.kind
        if k == "left":    # u = z, vue de gauche : l'avant est à gauche de l'image
            return (LEN / 2 - u) * S, (TALL - v) * S
        if k == "right":
            return (LEN / 2 + u) * S, (2 * TALL - v) * S
        if k == "top":     # u = z, v = x
            return (LEN / 2 - u) * S, (2 * TALL + WIDE / 2 - v) * S
        x0 = 0 if k == "front" else 2.0
        sign = 1 if k == "front" else -1  # texte lisible vu de face
        return (x0 + WIDE / 2 + u * sign) * S, (3 * TALL + WIDE - v) * S

    def poly(self, pts, rgb, mat):
        if mat == MATTE:  # joint sombre côté peinture : pas de liseré clair au filtrage
            self.line(pts, .007, (30, 30, 34), close=True)
        self.d.polygon([self.p(*q) for q in pts], fill=(*rgb, mat))

    def line(self, pts, w, rgb=(62, 62, 68), mat=PAINT, close=False):
        q = [self.p(*a) for a in pts]
        self.d.line(q + (q[:1] if close else []), fill=(*rgb, mat), width=int(w * S), joint="curve")

    def disc(self, u, v, r, rgb, mat):
        x, y = self.p(u, v)
        self.d.ellipse((x - r * S, y - r * S, x + r * S, y + r * S), fill=(*rgb, mat))

    def text(self, u, v, s, size, rgb, mat=LAMP, name="ariblk.ttf", bold=0):
        f = ImageFont.truetype("C:/Windows/Fonts/" + name, int(size * S))
        self.d.text(self.p(u, v), s, font=f, fill=(*rgb, mat), anchor="mm", stroke_width=round(bold * S))


def mirror(pts):
    return [(-x, y) for x, y in pts]


def grow(pts, k):
    c = np.mean(pts, 0)
    q = np.array(pts) - c
    return [tuple(v) for v in c + q * (1 + k / np.maximum(np.linalg.norm(q, axis=1), 1e-6))[:, None]]


def badge(v, u, y, r=0.05):
    x, yy = v.p(u, y)
    v.d.ellipse((x - r * S, yy - r * 0.58 * S, x + r * S, yy + r * 0.58 * S), fill=(205, 208, 214, LAMP))
    v.d.ellipse((x - r * .88 * S, yy - r * 0.46 * S, x + r * .88 * S, yy + r * 0.46 * S), fill=(12, 34, 110, LAMP))
    for dx, dy, s in ((-0.45, -0.08, 0.2), (0.05, -0.2, 0.11), (0.35, -0.12, 0.11), (0.0, 0.14, 0.11), (0.3, 0.2, 0.11), (0.58, 0.04, 0.11)):
        cx, cy, q = x + dx * r * S, yy + dy * r * S, s * r * S
        v.d.polygon([(cx, cy - q), (cx + q * .3, cy - q * .3), (cx + q, cy), (cx + q * .3, cy + q * .3), (cx, cy + q),
                     (cx - q * .3, cy + q * .3), (cx - q, cy), (cx - q * .3, cy - q * .3)], fill=(225, 228, 232, LAMP))


def plate(v, u, y):
    v.poly([(u - .26, y - .055), (u + .26, y - .055), (u + .26, y + .055), (u - .26, y + .055)], (236, 236, 230), LAMP)
    for a in (-1, 1):
        v.poly([(u + a * .26, y - .055), (u + a * .222, y - .055), (u + a * .222, y + .055), (u + a * .26, y + .055)], (20, 60, 160), LAMP)
    v.text(u, y, "MB-058-FR", 0.085, (15, 15, 15), LAMP, "arialbd.ttf")


def common(im, v, c):
    """Livrée, vitres et joints tirés des profils de la voiture."""
    if c["rally"]:  # livrée : flancs jaunes, étoiles, numéro 58
        Y = (255, 205, 20)
        for k in ("left", "right"):
            v[k].poly([(2.2, .30), (2.2, .42), (0.4, .58), (-2.2, .92), (-2.2, .50), (0.2, .38)], Y, LAMP)
            for a, b, r in ((-1.75, .86, .05), (-1.5, .90, .035), (-1.95, .78, .035), (1.1, .84, .045), (.85, .89, .03)):
                star = [(a + r * (1 if i % 2 == 0 else .4) * np.sin(i * np.pi / 5), b + r * (1 if i % 2 == 0 else .4) * np.cos(i * np.pi / 5)) for i in range(10)]
                v[k].poly(star, Y, LAMP)
            v[k].disc(0.18, 0.70, 0.19, (245, 245, 245), LAMP)
            v[k].text(0.18, 0.70, "58", 0.24, (15, 15, 20))
            v[k].text(-0.56, 0.845, "SUBARU", 0.10, (245, 245, 245))
        v["top"].poly([(2.2, .16), (0.9, .24), (0.9, -.24), (2.2, -.16)], Y, LAMP)
        v["top"].poly([(-.75, .50), (.25, .50), (.25, -.50), (-.75, -.50)], Y, LAMP)
        v["top"].disc(-.2, 0, .3, (245, 245, 245), LAMP)
        x, y = v["top"].p(-.2, 0)
        t = Image.new("RGBA", (int(.6 * S), int(.6 * S)), (0, 0, 0, 0))
        ImageDraw.Draw(t).text((.3 * S, .3 * S), "58", font=ImageFont.truetype("C:/Windows/Fonts/ariblk.ttf", int(.36 * S)), fill=(15, 15, 20, 255), anchor="mm")
        t = t.rotate(90)
        mask = t.split()[3]
        solid = Image.new("RGBA", t.size, (15, 15, 20, LAMP))
        im.paste(solid, (int(x - .3 * S), int(y - .3 * S)), mask)

    for k in ("left", "right"):
        s = v[k]
        for w in c["windows"]:
            s.poly(grow(w, .035), BLACK, MATTE)
        for w in c["windows"]:
            s.poly(w, (22, 28, 32), GLASS)
        for door in c["doors"]:
            s.line(door, .0035, close=True)
        if "paint" in c:
            continue
        # bas de caisse, joints de pare-chocs, baguette
        s.line([(.95, .255), (-.95, .255)], .004)
        s.line([(1.68, .56), (1.78, .58), (2.2, .59)], .004)
        s.line([(-1.67, .58), (-1.8, .62), (-2.2, .635)], .004)
        s.line([(1.62, .60), (1.85, .755)], .004)
        s.poly([(1.82, .50), (1.95, .50), (1.95, .535), (1.82, .535)], (240, 130, 20), LAMP)
        for z, y in c["handles"]:
            s.poly([(z - .085, y - .022), (z + .085, y - .022), (z + .085, y + .022), (z - .085, y + .022)], (70, 70, 74), PAINT)
        # optiques débordant sur l'aile
        s.poly([(1.90, .615), (2.15, .60), (2.15, .70), (1.93, .70)] if c["scoop"] else [(1.62, .665), (2.1, .55), (2.1, .66), (1.75, .715)], (200, 208, 215), LAMP)
        a, b = min(y for _, y in c["taillights"]), max(y for _, y in c["taillights"])
        s.poly([(-1.93, a), (-2.25, a), (-2.25, b), (-1.96, b)], (150, 8, 8), LAMP)
        if not c["rally"]:
            s.text(1.02, .80, c["names"][1].split()[0], .035, (200, 202, 208))
    if "paint" not in c:
        v["right"].line([(-1.42, .80), (-1.60, .80), (-1.60, .93), (-1.42, .93)], .0035, close=True)  # trappe à essence

    t = v["top"]
    for a, x in ((c["windshield"], 1), (c["rear_glass"], 1)):
        (z0, w0), (z1, w1) = a
        g = [(z0, w0), (z1, w1), (z1, -w1), (z0, -w0)]
        t.poly(grow(g, .03), BLACK, MATTE)
        t.poly(g, (22, 28, 32), GLASS)
    (z0, w0), (z1, w1) = c["rear_glass"]
    for q in np.linspace(.12, .88, 9):  # dégivrage
        t.line([(z0 + (z1 - z0) * q, (w0 + (w1 - w0) * q) * a * .95) for a in (-1, 1)], .002, (60, 45, 35), GLASS)
    (z0, w0), (z1, w1) = c["hood"]
    t.line([(z0, w0), (z1, w1)], .004)
    t.line([(z0, -w0), (z1, -w1)], .004)
    t.line([(z0, w0), (z0 + .03, 0), (z0, -w0)], .004)
    t.poly([(z1 - .02, w1), (z1 - .09, w1), (z1 - .09, -w1), (z1 - .02, -w1)], BLACK, MATTE)  # grille d'auvent
    for a in (1, -1):
        t.line([(z0 - .1, a * w0 * .62), (z1 + .1, a * w1 * .55)], .004, (190, 190, 190))
    (z0, w0), (z1, w1) = c["trunk"]
    t.line([(z1 - .2, w1), (z0, w0), (z0, -w0), (z1 - .2, -w1)], .004)
    for a in (1, -1):
        (za, wa), (zb, wb) = c["windshield"][1], c["rear_glass"][1]
        t.line([(za, a * (wa + .03)), (zb, a * (wb + .04))], .008, (60, 60, 64))


def draw(name, c):
    im = Image.new("RGBA", (W, H), (255, 255, 255, PAINT))
    d = ImageDraw.Draw(im)
    v = {k: View(d, k) for k in ("left", "right", "top", "front", "rear")}
    if "under" in c:
        c["under"](sys.modules[__name__], v, c)

    if "shape" not in c:
        common(im, v, c)
    c.get("paint", subaru_ends)(sys.modules[__name__], v, c)

    a = np.array(im.resize((W // 2, H // 2), Image.LANCZOS)).astype(float)
    # Léger voile sale en bas de caisse et dans les joints
    dirt = gaussian_filter((a[..., :3].mean(2) < 90) * 1.0, 5)
    a[..., :3] *= (1 - .08 * dirt)[..., None]
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(OUT / f"{name}.png", optimize=True)


def subaru_ends(_, v, c):
    """Faces avant et arrière des Subaru."""
    f = v["front"]
    for m in (lambda q: q, mirror):
        f.poly(m(grow(c["headlights"], .012)), BLACK, MATTE)
        f.poly(m(c["headlights"]), (198, 206, 212), LAMP)
        xs = [q[0] for q in c["headlights"]]
        ys = [q[1] for q in c["headlights"]]
        sg = 1 if m(c["headlights"])[0][0] > 0 else -1
        for k, r in ((.30, .042), (.68, .036)):
            cx, cy = sg * (min(xs) + (max(xs) - min(xs)) * k), np.mean(ys) + (0 if c["scoop"] else .0)
            f.disc(cx, cy, r, (110, 118, 125), LAMP)
            f.disc(cx, cy, r * .78, (238, 242, 246), LAMP)
            f.disc(cx, cy, r * .3, (150, 160, 170), LAMP)
        f.poly(m(c["indicators"]), (238, 135, 25), LAMP)
        f.poly(m(c["intake"]), BLACK, MATTE)
        if c["fog"]:
            x, y, r = c["fog"]
            f.disc(sg * x, y, r * 1.12, BLACK, MATTE)
            f.disc(sg * x, y, r, (235, 200, 70) if c["rally"] else (205, 212, 218), LAMP)
            f.disc(sg * x, y, r * .5, (250, 240, 190) if c["rally"] else (240, 244, 248), LAMP)
    g = c["grille"]
    full = g + mirror(g)[::-1]
    f.poly(grow(full, .01), (170, 174, 180), LAMP)
    f.poly(full, BLACK, MATTE)
    lo, hi = min(q[1] for q in g), max(q[1] for q in g)
    for y in np.arange(lo + .015, hi - .008, .021):
        edge = sorted((q[1], q[0]) for q in g if q[0] > 0)
        x = np.interp(y, *zip(*edge)) * .95
        f.line([(-x, y), (x, y)], .005, (52, 54, 58), LAMP)
    for y in np.arange(.285, .41, .022):
        if c["scoop"]:
            f.line([(-.42, y), (.42, y)], .004, (42, 43, 46), MATTE)
    badge(f, 0, (lo + hi) / 2 if c["scoop"] else .575, .06)
    f.line([(-.8, .575), (.8, .575)], .004) if c["scoop"] else None
    plate(f, 0, c["plate"][0] if c["scoop"] else .40)

    r = v["rear"]
    if c["garnish"]:
        x, a, b = c["garnish"]
        r.poly([(-x, a), (x, a), (x, b), (-x, b)], (26, 26, 29), LAMP)
        r.text(0, (a + b) / 2 + .045, "SUBARU", .05, (200, 203, 208))
    for m in (lambda q: q, mirror):
        q = m(c["taillights"])
        r.poly(grow(q, .01), BLACK, MATTE)
        r.poly(q, (165, 10, 12), LAMP)
        xs = [abs(a[0]) for a in q]
        sg = 1 if q[0][0] > 0 else -1
        a, b = min(a[1] for a in q), max(a[1] for a in q)
        w = max(xs) - min(xs)
        x0 = min(xs)
        if c["scoop"]:
            r.poly([(sg * (x0 + w * .08), a + .015), (sg * (x0 + w * .42), a + .015), (sg * (x0 + w * .42), a + .06), (sg * (x0 + w * .08), a + .06)], (225, 225, 225), LAMP)
            r.poly([(sg * (x0 + w * .50), a + .015), (sg * (x0 + w * .95), a + .015), (sg * (x0 + w * .95), a + .06), (sg * (x0 + w * .50), a + .06)], (235, 120, 20), LAMP)
            r.line([(sg * x0, a + .07), (sg * max(xs), a + .07)], .004, (60, 5, 5), LAMP)
        else:
            r.disc(sg * (x0 + w * .52), (a + b) / 2, .045, (230, 30, 30), LAMP)
            r.disc(sg * (x0 + w * .52), (a + b) / 2, .025, (120, 5, 5), LAMP)
        r.poly([(sg * .55, .40), (sg * .72, .40), (sg * .72, .43), (sg * .55, .43)], (150, 10, 10), LAMP)
    plate(r, 0, c["plate"][1])
    r.line([(-.8, .63), (.8, .63)], .004)
    r.poly([(-.55, .2), (.55, .2), (.50, .36), (-.50, .36)], BLACK, MATTE)
    if c["garnish"]:
        r.text(-.58, .945, c["names"][0], .035, (205, 208, 212))
        r.text(.58, .945, c["names"][1], .035, (205, 40, 70))
    else:
        badge(r, 0, .85, .05)
        r.text(.45, .68, c["names"][0], .04, (205, 208, 212))


for n, spec in load(sys.argv[1:]).items():
    draw(n, spec)
    print(n)
