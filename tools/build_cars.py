"""Modélise les voitures et les jantes dans Blender, puis exporte vers assets/models.
Usage : blender -b --factory-startup --python tools/build_cars.py [-- dossier_apercus [voiture...]]
Repère du modèle = repère du jeu (x gauche, y haut, z avant) ; Blender reçoit (x, -z, y)."""
import math
import os
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rims  # noqa: E402
from car_specs import load  # noqa: E402
from meshfile import Mesh  # noqa: E402

OUT = HERE.parent / "assets/models"
RIDE = 0.352  # hauteur du plancher physique (nœuds y = 0) au repos
WHEEL_Z, WHEEL_X, WHEEL_R = 1.3, 0.73, 0.33
LEN, TALL, WIDE = 4.5, 1.5, 1.8
CARTEX, CLEAR, PLAIN = 100, 101, 2  # groupes : carrosserie, pièces transparentes, reste
# Matières du shader : voir le fragment shader de render.rs
BODY, METAL, RUBBER, GLOW, GLASS, CHROME, PLASTIC, PAINT, BRAKE = 1, 2, 3, 4, 6, 9, 10, 11, 8
# Pièces mobiles de l'habitacle, chacune dans son groupe, dessinées à leur place du moment (Moving dans render.rs)
MOVING = {"volant": 110, "vitesse": 111, "regime": 112, "turbo": 113, "retro": 114}
# Transparentes : vitre teintée, verre de phare ou de feu. Opaques : tissu et garnitures de l'habitacle, plastique coloré brillant.
VITRE, VERRE, HABITACLE, OPTIQUE, CADRAN = 13, 14, 15, 16, 17
# Par pièce mobile : pivot (y depuis le sol), axe vers le conducteur, début et fin d'échelle, course en radians
MOBILES = {}

to_bl = lambda p: (p[0], -p[2], p[1])
from_bl = lambda p: (p[0], p[2], -p[1])


def curve(keys):
    """Interpolation lissée d'une liste triée (z, valeur)."""
    k = np.array(sorted(keys), float)
    z = np.linspace(k[0, 0], k[-1, 0], 800)
    v = np.interp(z, k[:, 0], k[:, 1])
    w = np.hanning(61)
    pad = np.pad(v, 30, mode="reflect", reflect_type="odd")
    v = np.convolve(pad, w / w.sum(), "valid")
    return lambda q: np.interp(q, z, v)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def to_object(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([to_bl(v) for v in verts], [], faces)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob["mat"], ob["color"], ob["tex"] = mat, (1.0, 1.0, 1.0), PLAIN
    return ob


def apply(ob, *mods):
    bpy.context.view_layer.objects.active = ob
    for setup in mods:
        m = ob.modifiers.new("m", setup.pop("type"))
        for k, v in setup.items():
            setattr(m, k, v)
        bpy.ops.object.modifier_apply(modifier=m.name)


def shade(ob, angle=35):
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.set_sharp_from_angle(angle=math.radians(angle))


def outward(ob):
    """Remet les faces à l'endroit : une caisse très basse peut ressortir retournée, et les découpes s'ajouteraient."""
    side = sum(p.area * p.normal.dot(p.center) for p in ob.data.polygons)
    if side < 0:
        ob.data.flip_normals()
        ob.data.update()


def lower_body(c):
    top, belt, width, bottom = (curve(c[k]) for k in ("top", "belt", "width", "bottom"))
    nose, tail = (lambda y, k=np.array(c[n]): np.interp(y, k[:, 0], k[:, 1]) for n in ("nose", "tail"))
    z0, z1 = c["top"][0][0], c["top"][-1][0]
    stations = np.linspace(z0, z1, 170)
    NS, NC, NT = 34, 7, 12  # points de flanc, d'arrondi, de capot
    verts, faces = [], []

    def place(x, y, z):
        """Bombé des extrémités, en plan et de profil, puis élargisseurs d'ailes."""
        f, r = smooth(1.45, z1, z), smooth(-1.5, z0, z)
        w = max(float(width(z)), .1)
        z = z + f * (nose(y) - c["bow"][0] * abs(x / w) ** 2.4) - r * (tail(y) - c["bow"][1] * abs(x / w) ** 2.6)
        for wz in (WHEEL_Z, -WHEEL_Z):
            d = math.hypot(z - wz, y - WHEEL_R)
            if y > .12 and abs(x) > .6:
                x += math.copysign(c["flare"] * float(smooth(.56, .39, d)) * float(smooth(.6, .8, abs(x))), x)
        return (x, y - RIDE, z)

    def half_ring(z):
        yb, ys, yt, w = (float(f(z)) for f in (bottom, belt, top, width))
        xs = np.linspace(0, 1, NT)
        pts = [(x * w * .90, yb) for x in xs[:-1]]
        for t in np.linspace(0, 1, NS):  # flanc : galbe doux et pli de caisse
            y = yb + (ys - .045 - yb) * t
            k = .90 + .10 * smooth(0, .16, t) - .012 * smooth(.45, .60, t) - .030 * smooth(.62, 1, t) ** 1.5
            pts.append((w * k, y))
        xc, yc = pts[-1]
        for a in np.linspace(0, 1, NC)[1:]:
            q = a * math.pi / 2
            pts.append((xc - .055 * (1 - math.cos(q)), yc + .045 * math.sin(q)))
        xe = pts[-1][0]
        for x in xs[::-1][1:]:
            pts.append((x * xe, ys + (yt - ys) * (1 - x ** 2.4)))
        return pts

    rings = []
    for z in stations:
        half = half_ring(z)
        ring = half + [(-x, y) for x, y in half[-2:0:-1]]
        rings.append(len(verts))
        verts += [place(x, y, z) for x, y in ring]
    n = len(ring)
    for a, b in zip(rings, rings[1:]):
        faces += [(a + i, a + (i + 1) % n, b + (i + 1) % n, b + i) for i in range(n)]
    for z in (stations[0], stations[-1]):  # bouts fermés par une grille, soudée à l'anneau
        half = half_ring(z)
        side = half[NT - 1: NT - 1 + NS + NC - 1]
        cols = np.concatenate([-np.linspace(0, 1, NT)[:0:-1], np.linspace(0, 1, NT)])
        base = len(verts)
        for j, (x, y) in enumerate(side):
            last = j == len(side) - 1
            for k in cols:
                yy = y + (float(top(z)) - y) * (1 - abs(k) ** 2.4) if last else y
                verts.append(place(x * k, yy, z))
        m = len(cols)
        faces += [(base + j * m + i, base + j * m + i + 1, base + (j + 1) * m + i + 1, base + (j + 1) * m + i)
                  for j in range(len(side) - 1) for i in range(m - 1)]
    ob = to_object("caisse", verts, faces, BODY)
    ob["tex"] = CARTEX
    outward(ob)
    for wz in (WHEEL_Z, -WHEEL_Z):  # passages de roue
        for s in (1, -1):
            bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=.385, depth=.42, location=to_bl((s * .80, WHEEL_R - RIDE + .015, wz)),
                                                rotation=(0, math.pi / 2, 0))
            cut = bpy.context.object
            apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
            bpy.data.objects.remove(cut)
            outward(ob)
    shade(ob, 32)
    return ob


def cabin(c):
    height, base, belt = curve(c["roof"]), curve(c["cabin_base"]), curve(c["belt"])
    ymax = max(y for _, y in c["roof"])
    z0, z1 = c["roof"][0][0], c["roof"][-1][0]
    verts, faces, rings = [], [], []
    NS, NC, NT = 18, 8, 12
    for z in np.linspace(z0, z1, 130):
        yb, yt, wb = float(belt(z)) - .06, float(height(z)), float(base(z))
        yt = max(yt, yb + .004)
        lean = (wb - c["cabin_roof"]) / (ymax - .93)
        r = min(.075, (yt - yb) * .45)
        half = []
        for t in np.linspace(0, 1, NS):
            y = yb + (yt - r - yb) * t
            half.append((wb - lean * max(y - .93, 0) ** 1.0 - .012 * ((y - yb) / .45) ** 2, y))
        xc, yc = half[-1]
        for a in np.linspace(0, 1, NC)[1:]:
            q = a * math.pi / 2
            half.append((xc - r * 1.15 * (1 - math.cos(q)), yc + r * .8 * math.sin(q)))
        xe, ye = half[-1]
        for x in np.linspace(1, 0, NT)[1:]:
            half.append((xe * x, ye + r * .2 * (1 - x * x) + .012 * (1 - x * x)))
        ring = half + [(-x, y) for x, y in half[-2::-1]]
        rings.append(len(verts))
        verts += [(x, y - RIDE, z) for x, y in ring]
    n = len(ring)
    for a, b in zip(rings, rings[1:]):
        faces += [(a + i, a + i + 1, b + i + 1, b + i) for i in range(n - 1)]
    ob = to_object("habitacle", verts, faces, BODY)
    ob["tex"] = CARTEX
    shade(ob, 40)
    return ob


def rbox(name, center, size, mat, color, bevel=.01, taper=None, rot=None):
    """Boîte arrondie. taper(x, y, z) déforme les points, en coordonnées locales de -1 à 1."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2)
    me = bpy.data.meshes.new(name)
    if taper:
        bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=6, use_grid_fill=True)
    cx, sx = np.array(center, float), np.array(size, float) / 2
    for v in bm.verts:
        p = np.array(from_bl(v.co))
        q = np.array(taper(*p)) if taper else p
        q = q * sx
        if rot:
            ca, sa = math.cos(rot), math.sin(rot)  # autour de x : > 0 pique vers l'avant
            q = np.array([q[0], q[1] * ca - q[2] * sa, q[1] * sa + q[2] * ca])
        v.co = to_bl(q + cx - [0, RIDE, 0])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["mat"], ob["color"], ob["tex"] = mat, color, PLAIN
    if bevel:
        apply(ob, dict(type="BEVEL", width=bevel, segments=3, limit_method="ANGLE", angle_limit=math.radians(50)))
    shade(ob, 40)
    return ob


def lathe(name, profile, center, axis, mat, color, steps=40, angle=30):
    """Révolution de (rayon, hauteur) autour de l'axe 'x', 'y' ou 'z'."""
    verts, faces, m = [], [], len(profile)
    for i in range(steps):
        a = i * math.tau / steps
        for r, h in profile:
            p = (h, r * math.cos(a), r * math.sin(a))
            p = {"x": p, "y": (p[1], p[0], p[2]), "z": (p[1], p[2], p[0])}[axis]
            verts.append(np.add(p, center) - [0, RIDE, 0])
    for i in range(steps):
        for j in range(m - 1):
            a, b = i * m + j, (i + 1) % steps * m + j
            faces.append((a, b, b + 1, a + 1))
    ob = to_object(name, verts, faces, mat)
    ob["color"] = color
    shade(ob, angle)
    return ob


DARK, GREY = (.035, .035, .04), (.55, .56, .58)


def details(c):
    roof, belt, top, width = (curve(c[k]) for k in ("roof", "belt", "top", "width"))
    if c["scoop"]:
        y = float(top(1.18))
        rbox("prise_air", (0, y + .030, 1.17), (.56, .105, .46), PAINT, (1, 1, 1), 0,
             lambda x, y, z: (x * (.84 + .16 * z) * (1 - .10 * max(y, 0)), y * (1 if y < 0 else (.45 + .55 * smooth(-1, .9, z)) * (1 - .18 * x * x)), z))
        rbox("prise_air_bouche", (0, y + .030, 1.396), (.47, .050, .02), PLASTIC, (.01, .01, .012), .006)
    for s in (1, -1):  # rétroviseurs
        yb, zb = float(belt(.62)) + .085, .56
        rbox("retro", (s * .865, yb, zb), (.17, .115, .10), PAINT, (1, 1, 1), .035, lambda x, y, z: (x, y * (1 - .12 * max(z, 0)), z))
        rbox("retro_glace", (s * .865, yb, zb - .050), (.14, .085, .006), CHROME, (.7, .75, .8), .0)
        rbox("retro_pied", (s * .77, yb - .045, zb), (.12, .035, .06), PLASTIC, DARK, .01)
        rbox("jupe", (s * (.785 if c["scoop"] else .79), .19, 0), (.06, .07, 1.74), PLASTIC if c["rally"] else PAINT, DARK if c["rally"] else (1, 1, 1), .015)
        for z, y in c["handles"]:
            x = float(width(z)) * .978
            rbox("poignee", (s * (x + .010), y + .004, z), (.028, .026, .145), PAINT, (1, 1, 1), .010)
        rbox("essuie_glace", (s * .30 - .06, float(roof(.90)) + .022, .88), (.50, .010, .014), PLASTIC, DARK, 0, rot=-.5)
    ex = -.52
    for dx in ((0,) if c["scoop"] else (0, -2 * ex)):
        lathe("echappement", [(.028, .12), (.050, .12), (.050, -.10), (.043, -.10), (.040, .10), (0, .10)], (ex + dx, .275, -2.12), "z", CHROME, (.75, .75, .77), 28)
    rbox("lame", (0, .155 if c["scoop"] else .135, 1.98), (1.40, .022, .22), PLASTIC, DARK, .006, lambda x, y, z: (x, y, z - .55 * abs(x) ** 2.5))
    rbox("diffuseur", (0, .27, -2.10), (1.0, .10, .10), PLASTIC, DARK, .01)
    rbox("antenne", (-.35, float(roof(-.55)) + .13, -.62), (.006, .30, .006), PLASTIC, DARK, 0, rot=-.5)

    deck = float(top(-1.85))
    if c["wing"] == "sti":
        wy = deck + .235
        rbox("aileron", (0, wy, -1.80), (1.46, .032, .25), PAINT, (1, 1, 1), .012, lambda x, y, z: (x, y * (.45 + .55 * smooth(-1, .6, z)), z), rot=.06)
        rbox("becquet", (0, wy + .012, -1.915), (1.44, .030, .020), PAINT, (1, 1, 1), .006)
        for s in (1, -1):
            rbox("aileron_pied", (s * .70, deck + .110, -1.78), (.040, .25, .20), PAINT, (1, 1, 1), .014, lambda x, y, z: (x, y, z + .18 * y * -1))
        rbox("feu_stop", (0, deck + .025, -2.03), (.28, .022, .02), BRAKE, (.5, .02, .02), .004)
    else:
        rbox("becquet", (0, deck + .022, -2.0), (1.30, .045, .13), PAINT, (1, 1, 1), .014, lambda x, y, z: (x, y + .5 * smooth(0, -1, z), z + .35 * abs(x) ** 3))
        rbox("feu_stop", (0, deck + .020, -2.07), (.28, .016, .02), BRAKE, (.5, .02, .02), .004)

    if c["rally"]:
        rbox("prise_toit", (0, 1.435, .02), (.34, .075, .34), PAINT, (1, 1, 1), 0, lambda x, y, z: (x * (.8 + .2 * z), y * (1 if y < 0 else .3 + .7 * smooth(-1, 1, z)), z))
        rbox("prise_toit_bouche", (0, 1.437, .186), (.28, .040, .02), PLASTIC, (.01, .01, .012), .005)
        rbox("rampe", (0, .66, 2.07), (1.04, .10, .05), PLASTIC, (.05, .05, .055), .02)
        for x in (-.41, -.14, .14, .41):
            lathe("phare_long", [(0, -.05), (.06, -.04), (.098, .05), (.104, .07), (.098, .075)], (x, .70, 2.12), "z", PLASTIC, DARK, 36)
            lathe("phare_long_verre", [(0, .080), (.05, .078), (.098, .068)], (x, .70, 2.12), "z", GLOW, (1, .97, .86), 36, 60)
        for s in (1, -1):
            for z in (-1.72, .86):
                rbox("bavette", (s * .735, .19, z), (.24, .25, .010), RUBBER, (.75, .05, .05) if z < 0 else (.75, .05, .05), .003)
    # Planche de bord et sièges seraient invisibles derrière les vitres teintées : non modélisés.


def wheel(kind):
    """Roue centrée en (0, 0, 0), face extérieure vers +x."""
    R, W = WHEEL_R, .105
    rim = .228
    c0 = (0, RIDE, 0)
    if kind in rims.RIMS:  # jantes d'origine, avec leur pneu et leur disque, dessinées dans rims.py
        b = sys.modules[__name__]
        rims.tyre(b, R, W, rim, c0)
        rims.disc(b, W, c0)
        lathe("fond", [(0, -W * .55), (rim - .01, -W * .55)], c0, "x", PLASTIC, (.02, .02, .022), 40)
        return rims.RIMS[kind](b, W, rim, c0)
    lathe("pneu", [(rim - .004, -W * .85), (rim + .012, -W * .98), (R - .045, -W * 1.0), (R - .014, -W * .88), (R, -W * .72), (R, -W * .40),
                   (R - .007, -W * .38), (R - .007, -W * .33), (R, -W * .31), (R, -W * .03), (R - .007, -W * .01), (R - .007, W * .04), (R, W * .06),
                   (R, W * .33), (R - .007, W * .35), (R - .007, W * .40), (R, W * .42), (R, W * .72), (R - .014, W * .88),
                   (R - .045, W), (rim + .012, W * .98), (rim - .004, W * .85)], c0, "x", RUBBER, (.045, .045, .048), 72, 40)
    paint = {"or": (.72, .50, .16), "argent": (.66, .68, .71), "blanc": (.90, .90, .90), "gtr": (.64, .65, .67), "noir": (.060, .062, .066)}[kind]
    lathe("jante", [(rim, W * .88), (rim - .006, W * .93), (rim - .016, W * .88), (rim - .022, W * .45), (rim - .03, -W * .2), (rim - .02, -W * .85), (rim, -W * .88)],
          c0, "x", METAL, paint, 72, 45)
    lathe("disque", [(.06, W * .02), (.155, W * .02), (.155, -W * .18), (.06, -W * .18)], c0, "x", METAL, (.50, .50, .52), 48)
    lathe("fond", [(0, -W * .55), (rim - .01, -W * .55)], c0, "x", PLASTIC, (.02, .02, .022), 40)
    lathe("moyeu", [(0, W * .62), (.030, W * .60), (.036, W * .50), (.062, W * .46), (.070, W * .30), (.070, -W * .2)], c0, "x", METAL, paint, 40, 35)
    n = {"or": 5, "argent": 10, "blanc": 7, "gtr": 5, "noir": 8}[kind]
    for i in range(n):
        a = i * math.tau / n
        verts, faces = [], []
        wide0, wide1 = {"or": (.036, .030), "argent": (.016, .013), "blanc": (.026, .020), "gtr": (.036, .034), "noir": (.011, .008)}[kind]
        prof = []
        for t in np.linspace(0, 1, 7):  # branche du moyeu au rebord
            r = .050 + (rim - .016 - .050) * t
            w = wide0 + (wide1 - wide0) * math.sin(t * math.pi) if kind == "or" else wide0 + (wide1 - wide0) * t
            w += .014 * smooth(.8, 1, t) * (kind != "noir")
            if kind == "gtr":  # branche pincée au milieu, évasée au rebord
                w = .022 + .040 * (t - .45) ** 2 + .020 * smooth(.74, 1, t)
            prof.append((r, w, W * (.46 + .34 * t ** 1.6)))
        for r, w, h in prof:
            for dw, dh in ((-1, -.030), (-1, -.006), (-.78, 0), (.78, 0), (1, -.006), (1, -.030)):
                y, z = r, dw * w
                verts.append((h + dh, y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a)))
        for k in range(len(prof) - 1):
            for j in range(5):
                p = k * 6 + j
                faces.append((p, p + 1, p + 7, p + 6))
        ob = to_object("branche", verts, faces, METAL)
        ob["color"] = paint
        shade(ob, 30)
    if kind == "gtr":
        lathe("cache_moyeu", [(0, W * .635), (.020, W * .63), (.023, W * .60)], c0, "x", PLASTIC, DARK, 30)
    if kind == "noir":  # moyeu large, gorge du rebord et cabochon doré
        lathe("voile", [(.030, W * .50), (.098, W * .46), (.106, W * .38), (.106, 0)], c0, "x", METAL, (.10, .10, .105), 48, 35)
        lathe("gorge", [(rim - .014, W * .86), (rim - .030, W * .70), (rim - .034, W * .30)], c0, "x", METAL, (.13, .13, .135), 72, 45)
        lathe("cabochon", [(0, W * .86), (.012, W * .84), (.018, W * .78), (.020, W * .60), (.020, W * .45)], c0, "x", CHROME, (.80, .56, .14), 30)
    for i in range(5):
        a = (i + .5) * math.tau / 5
        lathe("ecrou", [(0, W * .52), (.007, W * .52), (.008, W * .40)], (0, RIDE + .050 * math.cos(a), .050 * math.sin(a)), "x", CHROME, (.35, .35, .37), 8)


def body_uv(p, n):
    """Choisit la vue d'après la normale ; mêmes repères que View.p dans build_car_textures.py."""
    x, y, z = p[0], p[1] + RIDE, p[2]
    total = TALL * 3 + WIDE
    if abs(n[0]) * 1.15 > max(abs(n[1]), abs(n[2])):
        return lambda x, y, z: ((LEN / 2 - z) / LEN, (TALL - y) / total) if n[0] > 0 else ((LEN / 2 + z) / LEN, (2 * TALL - y) / total)
    if abs(n[2]) > abs(n[1]) and abs(z) > 1.75:
        return lambda x, y, z: ((WIDE / 2 + x) / LEN, (3 * TALL + WIDE - y) / total) if n[2] > 0 else ((2 + WIDE / 2 - x) / LEN, (3 * TALL + WIDE - y) / total)
    return lambda x, y, z: ((LEN / 2 - z) / LEN, (2 * TALL + WIDE / 2 - x) / total)


def creases(p, n, lift):
    """Ombre des creux en chaque point : part du ciel cachée à moins de 45 cm par les pièces opaques.
    lift : hauteur de départ au-dessus de la surface, pour ignorer les reliefs plus petits."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    verts, faces = [], []
    for ob in bpy.context.scene.objects:
        if ob.type == "MESH" and ob["mat"] not in (VITRE, VERRE):
            base = len(verts)
            verts += [v.co.copy() for v in ob.data.vertices]
            faces += [[base + v for v in t.vertices] for t in ob.data.loop_triangles]
    tree, far = BVHTree.FromPolygons(verts, faces), .45
    k = np.arange(28) + .5  # directions réparties selon le cosinus
    r, a = np.sqrt(k / len(k)), k * math.pi * (3 - math.sqrt(5))
    local = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)
    side = np.cross(n, np.where(abs(n[:, :1]) < .7, [[1., 0, 0]], [[0, 1., 0]]))
    side /= np.linalg.norm(side, axis=1)[:, None] + 1e-12
    frame = np.stack([side, np.cross(n, side), n], 1)
    out = np.zeros(len(p))
    for i, (o, rays) in enumerate(zip((p + n * lift[:, None]).tolist(), np.einsum("kj,ijl->ikl", local, frame).tolist())):
        o = Vector(o)
        hits = (tree.ray_cast(o, Vector(d), far)[3] for d in rays)
        out[i] = sum(1 - (h / far) ** 1.5 for h in hits if h is not None)
    return np.clip(out / len(k), 0, 1)


def part_of(ob):
    """Pièce mobile à laquelle appartient un objet, ou None."""
    part = ob.get("mobile") or ("volant" if ob.name.startswith("volant") else "retro" if ob.name.startswith("retro_int_glace") else None)
    return part if part in MOBILES else None


def export(name, shaded=False):
    """shaded : calcule aussi l'ombre des creux, pour les voitures refaites et leurs jantes."""
    out, rows = Mesh(), []
    for ob in bpy.context.scene.objects:
        if ob.name.startswith("retro_int_glace"):
            MOBILES["retro"] = [0, RIDE, 0, 0, 0, 1, 0, 0, 0]
    for part, (x, y, z, *axis, low, high, sweep) in MOBILES.items():
        # Premier triangle du groupe, plat donc invisible : pivot et échelle, puis axe et course
        c = np.array([x, y - RIDE, z])
        tip = c + np.array(axis) * .1
        out.tri(MOVING[part], (c, tip, tip), [(0, 0, 1)] * 3, [(low, high), (sweep, 0), (sweep, 0)], (0, 0, 0), PLASTIC)
    for ob in bpy.context.scene.objects:
        if ob.type != "MESH":
            continue
        me = ob.data
        me.calc_loop_triangles()
        normals = me.corner_normals
        part = part_of(ob)
        if part == "retro":  # image du rétroviseur, retournée comme dans une glace et sans l'étirer
            q = np.array([from_bl(v.co) for v in me.vertices])
            mid, half = (q.min(0) + q.max(0)) / 2, (q.max(0) - q.min(0)) / 2
            tall = max(half[1], half[0] * 324 / 1290)
        for t in me.loop_triangles:
            p = [from_bl(me.vertices[v].co) for v in t.vertices]
            n = [from_bl(normals[l].vector) for l in t.loops]
            fn = from_bl(t.normal)
            mat, color = ob["mat"], tuple(ob["color"])
            uv = [(0, 0)] * 3
            if ob["tex"] == CARTEX:
                c = np.mean(p, 0)
                hidden = c[1] + RIDE < .16 and fn[1] < -.5
                well = math.hypot(abs(c[2]) - WHEEL_Z, c[1] + RIDE - WHEEL_R - .015) < .387 and abs(fn[0]) < .5 or abs(c[0]) < .6 and abs(fn[0]) > .9 and c[1] + RIDE < .75 and abs(c[2]) < 1.69
                if "patch" in ob:  # couleur unie, prise à un endroit libre du dessin
                    uv = [(ob["patch"][0], ob["patch"][1])] * 3
                elif hidden or well:
                    mat, color = PLASTIC, (.03, .03, .033)
                else:
                    f = body_uv(c, fn)
                    uv = [f(q[0], q[1] + RIDE, q[2]) for q in p]
            if part == "retro":
                uv = [(.5 + (a[0] - mid[0]) / half[0] * .499, .5 - (a[1] - mid[1]) / tall * .499) for a in p]
            rows.append((MOVING[part] if part else CARTEX if mat == BODY else CLEAR if mat in (VITRE, VERRE) else PLAIN, p, n, uv, color, mat))
    dark = np.zeros((len(rows), 3))
    if shaded:
        # Tôle : départ plus haut et lissage, sinon chaque baguette ou jonc sème des dents sombres sur ses voisins
        q = np.array([[*to_bl(a), *to_bl(b), r[0] == CARTEX] for r in rows for a, b in zip(r[1], r[2])], float)
        u, back = np.unique(np.round(q, 4), axis=0, return_inverse=True)
        back, skin = back.reshape(-1), u[:, 6] > 0
        d = creases(u[:, :3], u[:, 3:6], np.where(skin, .012, .0025))
        t = back.reshape(-1, 3)
        a, b = t[:, [0, 1, 2, 1, 2, 0]].ravel(), t[:, [1, 2, 0, 0, 1, 2]].ravel()
        count = np.maximum(np.bincount(a, minlength=len(u)), 1)
        for _ in range(3):
            d = np.where(skin, .4 * d + .6 * np.bincount(a, d[b], len(u)) / count, d)
        dark = d[back].reshape(-1, 3)
    for r, d in zip(rows, dark):
        out.tri(*r, d)
    out.write(OUT / f"{name}.mesh")


def preview(name, folder):
    s = bpy.context.scene
    img = bpy.data.images.load(str(OUT / f"{name}.png")) if (OUT / f"{name}.png").exists() else None
    for ob in [o for o in s.objects if o.type == "MESH"]:
        m = bpy.data.materials.new(ob.name)
        m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        col = tuple(ob["color"])
        if ob["mat"] in (PAINT, BODY):
            col = (.02, .07, .35)
        b.inputs["Base Color"].default_value = (*col, 1)
        b.inputs["Roughness"].default_value = .8 if ob["mat"] in (RUBBER, PLASTIC) else .25
        b.inputs["Metallic"].default_value = 1 if ob["mat"] in (METAL, CHROME) else 0
        if ob["tex"] == CARTEX and img:
            me = ob.data
            while me.uv_layers:  # la découpe au cylindre apporte sa propre couche
                me.uv_layers.remove(me.uv_layers[0])
            layer = me.uv_layers.new(name="uv")
            for poly in me.polygons:
                f = body_uv(np.array(from_bl(poly.center)), from_bl(poly.normal))
                for l in poly.loop_indices:
                    q = from_bl(me.vertices[me.loops[l].vertex_index].co)
                    u, v = f(q[0], q[1] + RIDE, q[2])
                    layer.data[l].uv = (u, 1 - v)
            nt = m.node_tree
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = img
            ramp = nt.nodes.new("ShaderNodeMath")
            ramp.operation = "GREATER_THAN"
            ramp.inputs[1].default_value = .8
            mix = nt.nodes.new("ShaderNodeMixRGB")
            mul = nt.nodes.new("ShaderNodeMixRGB")
            mul.blend_type = "MULTIPLY"
            mul.inputs[0].default_value = 1
            mul.inputs[2].default_value = (*col, 1)
            nt.links.new(t.outputs["Alpha"], ramp.inputs[0])
            nt.links.new(ramp.outputs[0], mix.inputs[0])
            nt.links.new(t.outputs["Color"], mix.inputs[1])
            nt.links.new(t.outputs["Color"], mul.inputs[1])
            nt.links.new(mul.outputs[0], mix.inputs[2])
            nt.links.new(mix.outputs[0], b.inputs["Base Color"])
        ob.data.materials.clear()
        ob.data.materials.append(m)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.lens = 60
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    nt = w.node_tree
    sky = nt.nodes.new("ShaderNodeTexEnvironment")
    sky.image = bpy.data.images.load(str(HERE / "data/sky_1k.hdr"))
    nt.links.new(sky.outputs[0], next(n for n in nt.nodes if n.type == "BACKGROUND").inputs[0])
    s.world = w
    s.render.engine = "CYCLES"
    s.cycles.samples = 24
    s.cycles.use_denoising = True
    s.render.resolution_x, s.render.resolution_y = 900, 560
    from mathutils import Vector
    size = .55 if name.startswith("jante") else 1
    views = {"avant": (3.8, 1.35, 5.6), "cote": (7.6, .5, 0), "arriere": (-3.8, 1.6, -5.6)}
    if size < 1:
        views = {"avant": (1.6, .3, .7)}
    for k, p in views.items():
        cam.location = to_bl(p)
        cam.rotation_euler = (Vector(to_bl((0, .25 if size == 1 else 0, 0))) - cam.location).to_track_quat("-Z", "Y").to_euler()
        s.render.filepath = f"{folder}/{name}_{k}.png"
        bpy.ops.render.render(write_still=True)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
folder, only = (args[0] if args else None), args[1:]
cars = [a for a in only if not a.startswith("jante_")]
for name, spec in (load(cars) if cars or not only else {}).items():
    reset()
    MOBILES.clear()
    if "shape" in spec:  # voiture modélisée par son propre module
        spec["shape"](sys.modules[__name__])
    else:
        lower_body(spec)
        cabin(spec)
    spec.get("details", lambda b, c: details(c))(sys.modules[__name__], spec)
    export(name, "SANS_OMBRES" not in os.environ and spec.get("realiste", False))
    if folder:
        preview(name, folder)
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / f"data/{name}.blend"))
MOBILES.clear()
for kind in [a[6:] for a in only if a.startswith("jante_")] if only else ("or", "argent", "blanc", "gtr", "noir", *rims.RIMS):
    reset()
    wheel(kind)
    export(f"jante_{kind}", "SANS_OMBRES" not in os.environ and kind in rims.RIMS)
    if folder:
        preview(f"jante_{kind}", folder)
