"""Pièces d'habitacle communes aux voitures à vitres transparentes : cuve creusée dans la caisse, sièges, volant, ciel de toit.
Repère des modules de tools/cars : x gauche, y au-dessus du sol, z vers l'avant."""
import math

import numpy as np

from car_shape import lift, pchip, skin, sweep


def tub(b, levels, color, thick=.004):
    """Creuse la caisse par le haut et la garnit. levels : [(demi-contour [(x, z)] de l'avant vers l'arrière, côté gauche, hauteur du fond)].

    Le contour passe juste à l'intérieur des vitres ; il évite les passages de roue (|z| > 0,91 et x > 0,58 sous y = 0,75)."""
    ob = b.bpy.data.objects["caisse"]
    for half, floor in levels:
        ring = [*half, *((-x, z) for x, z in half[::-1])]
        n = len(ring)
        verts = [(x, y - b.RIDE, z) for y in (floor, 1.6) for x, z in ring]
        cut = b.to_object("coupe", verts, [tuple(range(n)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], b.PLASTIC)
        before = len(ob.data.vertices)
        b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
        b.bpy.data.objects.remove(cut)
        if len(ob.data.vertices) < .4 * before:
            raise RuntimeError("cuve impossible à creuser")
    # Garniture : parois et fond, tirés à l'intérieur de la cuve et arrêtés au ras de la tôle
    for half, floor in levels:
        ring = np.array([*half, *((-x, z) for x, z in half[::-1])], float)
        ring = np.concatenate([np.linspace(p, q, max(2, int(np.hypot(*(q - p)) / .04)), endpoint=False) for p, q in zip(ring, np.roll(ring, -1, 0))])
        mid = ring.mean(0)
        inner = mid + (ring - mid) * (1 - thick / np.linalg.norm(ring - mid, axis=1))[:, None]
        high = np.array([edge(b, x, z, floor) for x, z in ring])
        loop = lambda g: np.r_[g, g[:1]]
        wall = [loop(np.c_[inner[:, 0], floor + thick + (high - floor - thick) * t, inner[:, 1]]) for t in np.linspace(1, 0, 8)]
        bottom = [loop(np.c_[mid[0] + (inner[:, 0] - mid[0]) * k, np.full(len(inner), floor + thick), mid[1] + (inner[:, 1] - mid[1]) * k]) for k in (1, .66, .33, 0)]
        skin(b, "garniture", [np.array(wall)], b.HABITACLE, color, 40, False)
        skin(b, "moquette", [np.array(bottom)], b.HABITACLE, tuple(c * .6 for c in color), 40, False)


def edge(b, x, z, floor):
    """Hauteur du bord de la cuve en (x, z) : tôle la plus haute à 1 cm au-delà ; le fond s'il n'y a pas de tôle (autre niveau)."""
    ob, r = b.bpy.data.objects["caisse"], math.hypot(x, z) + 1e-9
    best = floor
    for dx, dz in ((.010, 0), (-.010, 0), (0, .010), (0, -.010)):
        ok, at, _, _ = ob.ray_cast(b.to_bl((x + dx, 1.5, z + dz)), (0, 0, -1))
        if ok:
            best = max(best, at[2] + b.RIDE)
    return best - .003


def headliner(b, grids, color, gap=.018):
    """Ciel de toit et dos des montants : les grilles du toit (celles de l'habitacle), décalées vers l'intérieur."""
    skin(b, "ciel", [lift(g, -gap) for g in grids], b.HABITACLE, color, 50)


def cushion(b, name, rows, color, mat=None, n=36, power=3.2):
    """Coussin tendu le long de `rows` : (milieu (x, y, z), direction de l'épaisseur (y, z), demi-largeur, demi-épaisseur, creux au milieu)."""
    keys = np.array([[*c, *d, w, h, hollow] for c, d, w, h, hollow in rows], float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(keys[:, :3], axis=0), axis=1))]
    fine = pchip(t, keys)(np.linspace(0, t[-1], 26))
    rings = []
    for k, (x, y, z, dy, dz, w, h, hollow) in enumerate(fine):
        end = min(k, len(fine) - 1 - k)  # bouts arrondis
        s = [.55, .80, .93, .985][end] if end < 4 else 1.0
        ring = []
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            u = math.copysign(abs(math.cos(a)) ** (2 / power), math.cos(a)) * w * (.5 + .5 * s)
            v = math.copysign(abs(math.sin(a)) ** (2 / power), math.sin(a)) * h * s
            if v > 0:  # face avant : assise creusée, bourrelets sur les bords
                v -= hollow * (1 - (u / w) ** 2) ** 2
            ring.append((x + u, y + v * dy, z + v * dz))
        rings.append(ring)
    return sweep(b, name, rings, mat or b.HABITACLE, color, 50)


def seat(b, x, y, z, color, center=None, recline=.42, wide=.24, high=.60, bolster=.045, headrest="separe", bucket=False):
    """Siège avant tourné vers +z. (x, y, z) : milieu de l'assise, à la charnière du dossier ; center : couleur du milieu.
    headrest : "separe", "integre" ou None ; bucket : baquet, aux renforts d'épaules marqués."""
    center = center or color
    up = np.array([0, math.cos(recline), -math.sin(recline)])  # le long du dossier
    out = (math.sin(recline), math.cos(recline))  # vers l'avant du dossier
    foot = np.array([x, y, z])
    cushion(b, "assise", [((x, y - .02, z + .02), (1, 0), wide, .070, .020), ((x, y + .005, z + .25), (1, 0), wide, .075, .022), ((x, y + .030, z + .48), (.97, .24), wide * .96, .065, .008)], color)
    shoulder = 1.06 if bucket else .92
    back = [(.00, .92, .055, .018), (.30 * high, 1.0, .065, .030), (.68 * high, shoulder, .060, .024), (high, .74 if headrest != "integre" else .60, .045, .008)]
    if headrest == "integre":
        back.append((high + .17, .46, .040, .004))
    cushion(b, "dossier", [(tuple(foot + up * t), out, wide * w, h, c) for t, w, h, c in back], color)
    # Bourrelets latéraux et bande du milieu
    for s in (1, -1):
        cushion(b, "bourrelet", [(tuple(foot + up * t + [s * wide * w, out[0] * .045, out[1] * .045]), out, .042, bolster, 0) for t, w in ((.05, .84), (.30 * high, .90), (.78 * high, .82))], color, n=20, power=2.4)
        cushion(b, "bourrelet_assise", [((x + s * wide * .86, y + .045 + dy, z + dz), (1, 0), .040, bolster * .8, 0) for dy, dz in ((0, .06), (.008, .26), (.018, .43))], color, n=20, power=2.4)
    cushion(b, "milieu", [(tuple(foot + up * t + [0, out[0] * .028, out[1] * .028]), out, wide * .52, .020, 0) for t in (.08, .35 * high, .86 * high)], center, n=28)
    cushion(b, "milieu_assise", [((x, y + .046 + dy, z + dz), (1, 0), wide * .54, .018, 0) for dy, dz in ((0, .08), (.004, .25), (.022, .42))], center, n=28)
    if headrest == "separe":
        top = foot + up * (high + .03)
        cushion(b, "appuie_tete", [(tuple(top + up * t + [0, out[0] * .01, out[1] * .01]), out, w, h, .006) for t, w, h in ((.02, .115, .040), (.08, .130, .048), (.155, .110, .038))], color)
        for s in (1, -1):
            rod(b, "tige", foot + up * (high - .05) + [s * .055, 0, 0], top + up * .05 + [s * .055, 0, 0], .006, b.CHROME, (.5, .5, .52))
    b.rbox("socle", (x, y - .11, z + .24), (wide * 1.6, .10, .40), b.PLASTIC, (.02, .02, .022), .01)


def rod(b, name, p, q, r, mat, color, n=12):
    """Cylindre plein entre deux points."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    u = np.cross(d, (1, 0, 0) if abs(d[0]) < .8 else (0, 1, 0))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return sweep(b, name, [[tuple(e + r * (math.cos(t) * u + math.sin(t) * v)) for t in a] for e in (p, q)], mat, color, 40)


def steering(b, x, y, z, color=(.022, .022, .024), radius=.185, tilt=.42, grip=.0145, spokes=((0, .055), (math.pi, .055), (-math.pi / 2, .045)), hub=.062, trim=None):
    """Volant face au conducteur. tilt : inclinaison depuis la verticale ; spokes : (angle vu du conducteur, demi-largeur au moyeu)."""
    u, v = np.array([-1., 0, 0]), np.array([0, math.cos(tilt), math.sin(tilt)])
    w = np.array([0, math.sin(tilt), -math.cos(tilt)])  # vers le conducteur
    c = np.array([x, y, z])
    b.MOBILES["volant"] = [*c, *w, 0, 0, 0]
    at = lambda r, a, h=0.: c + r * (math.cos(a) * u + math.sin(a) * v) + h * w
    ring = np.array([[at(radius + grip * math.cos(k), a, grip * math.sin(k)) for k in np.linspace(0, 2 * np.pi, 15)] for a in np.linspace(0, 2 * np.pi, 73)])
    skin(b, "volant", [ring], b.HABITACLE, color, 60, False)
    for a, half in spokes:
        rings = []
        for t in np.linspace(0, 1, 9):
            r = hub * .6 + (radius - hub * .6) * t
            wide = half * (1 - .62 * t) + .010 * t ** 6
            side = -math.sin(a) * u + math.cos(a) * v
            base = at(r, a, -.022 * (1 - t))
            rings.append([tuple(base + side * wide * p + w * .008 * q) for p, q in ((-1, -.6), (-1, .4), (-.85, 1), (.85, 1), (1, .4), (1, -.6))])
        sweep(b, "volant_branche", rings, b.HABITACLE if trim is None else b.METAL, trim or color, 40)
    disc = [[tuple(at(r, a, h)) for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)] for r, h in ((hub * .9, -.045), (hub, -.030), (hub, -.004), (hub * .92, .006), (hub * .55, .012), (.004, .013))]
    sweep(b, "volant_moyeu", disc, b.HABITACLE, color, 40)
    rod(b, "colonne", c - w * .05, c - w * .26, .035, b.PLASTIC, (.018, .018, .02), 24)


# Cadrans du jeu : début, fin, graduation chiffrée, divisions entre deux chiffres, zone rouge, diviseur des chiffres, légende
ECHELLES = {
    "vitesse": (0, 320, 40, 4, None, 1, "km/h"),
    "vitesse_240": (0, 240, 40, 4, None, 1, "km/h"),
    "regime": (0, 8000, 1000, 2, 7000, 1000, "x1000"),
    "turbo": (-1, 1.5, .5, 5, None, 1, "bar"),
    "temp": (0, 4, 2, 2, 3.8, 1, "TEMP"),
}
BLANC, ROUGE_VIF = (.86, .86, .83), (.85, .05, .03)


def label(b, text, size, place, color):
    """Texte plat ; place(u, v) : point à u vers la droite du lecteur et v vers le haut."""
    bpy = b.bpy
    cu = bpy.data.curves.new("texte", "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y, cu.resolution_u = text, size / .72, "CENTER", "CENTER", 3
    cu.font = bpy.data.fonts.load("C:/Windows/Fonts/arialbd.ttf", check_existing=True)
    tmp = bpy.data.objects.new("texte", cu)
    bpy.context.scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    mid = [(min(v.co[k] for v in me.vertices) + max(v.co[k] for v in me.vertices)) / 2 for k in (0, 1)]
    verts, faces = [tuple(place(v.co.x - mid[0], v.co.y - mid[1])) for v in me.vertices], [tuple(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(tmp)
    sheet(b, "cadran_chiffres", verts, faces, color)


def sheet(b, name, verts, faces, color, mat=None):
    ob = b.to_object(name, [(x, y - b.RIDE, z) for x, y, z in verts], faces, mat or b.CADRAN)
    ob["color"] = color
    return ob


def gauge(b, x, y, z, r, tilt, kind, needle=(.95, .22, .03), rim=(.40, .40, .42), face=(.010, .010, .011)):
    """Cadran gradué tourné vers le conducteur, aux échelles du jeu. Son aiguille, posée sur la première graduation, est une pièce mobile."""
    lo, hi, step, parts, red, unit, legend = ECHELLES[kind]
    u, v = np.array([-1., 0, 0]), np.array([0, math.cos(tilt), math.sin(tilt)])
    w, c = np.array([0, math.sin(tilt), -math.cos(tilt)]), np.array([x, y, z], float)
    sweep_ = math.radians(270 if kind != "temp" else 100)
    first = math.radians(225 if kind != "temp" else 140)
    turn = lambda value: first - sweep_ * (value - lo) / (hi - lo)
    at = lambda q, a, h: c + q * (math.cos(a) * u + math.sin(a) * v) + h * w
    ring = np.linspace(0, 2 * np.pi, 49)
    skin(b, "cadran_cercle", [np.array([[at(q, a, h) for a in ring] for q, h in ((r * 1.06, -.004), (r * 1.06, .005), (r * 1.02, .006), (r * .99, .001))])], b.CHROME, rim, 40, False)
    sheet(b, "cadran", [at(r, a, .0005) for a in ring[:-1]], [tuple(range(48))], face)
    bar = lambda q0, q1, a, wide, h: [at(q0, a, h) - wide * e for e in (_across(a, u, v),)] + [at(q0, a, h) + wide * _across(a, u, v), at(q1, a, h) + wide * _across(a, u, v), at(q1, a, h) - wide * _across(a, u, v)]
    small, count = r < .035, round((hi - lo) / step)
    size = r * (.30 if small else .215 if unit > 1 else .175)
    for hot in (False, True):
        quads = []
        for k in range(count * parts + 1):
            value = lo + step * k / parts
            if (red is not None and value >= red - 1e-6) == hot:
                main = k % parts == 0
                quads += bar(r * (.80 if main else .87), r * .955, turn(value), r * (.026 if main else .012), .0012)
        if hot and red is not None:
            line = [turn(red + (hi - red) * t) for t in np.linspace(0, 1, 9)]
            quads += [p for a, e in zip(line, line[1:]) for p in (at(r * .925, a, .0010), at(r * .955, a, .0010), at(r * .955, e, .0010), at(r * .925, e, .0010))]
        if quads:
            sheet(b, "cadran_graduations", quads, [tuple(range(k, k + 4)) for k in range(0, len(quads), 4)], ROUGE_VIF if hot else BLANC)
    if kind == "temp":
        texts = [("C", lo), ("H", hi)]
    else:
        texts = [(f"{lo + step * k:g}" if unit == 1 else f"{(lo + step * k) / unit:g}", lo + step * k) for k in range(count + 1)]
    for text, value in texts:
        if small and value % 1:
            continue
        q = c + r * (.58 if small else .64) * (math.cos(turn(value)) * u + math.sin(turn(value)) * v) + .0012 * w
        label(b, text, size * (.86 if len(text) > 2 else 1), lambda i, j: q + i * u + j * v, ROUGE_VIF if red is not None and value >= red and kind == "regime" else BLANC)
    q = c - r * (.50 if kind != "temp" else .45) * v + .0012 * w
    label(b, legend, r * (.19 if small else .115), lambda i, j: q + i * u + j * v, (.60, .60, .58))
    # Aiguille et moyeu
    a = turn(lo if kind != "temp" else 1.8)
    e, d = _across(a, u, v), math.cos(a) * u + math.sin(a) * v
    base, tip, tail = r * .046, r * .86, r * .20
    pts = [c - d * tail - e * base, c - d * tail + e * base, c + d * tip + e * base * .28, c + d * tip - e * base * .28]
    hand = [sheet(b, "aiguille", [p + .0042 * w for p in pts], [(0, 1, 2, 3)], needle)]
    hub = [[tuple(at(q, k, h)) for k in np.linspace(0, 2 * np.pi, 24, endpoint=False)] for q, h in ((r * .115, .0010), (r * .110, .0052), (r * .085, .0062), (.0002, .0064))]
    hand.append(sweep(b, "aiguille_moyeu", hub, b.PLASTIC, (.014, .014, .015), 30))
    if kind != "temp":
        name = kind.split("_")[0]
        b.MOBILES[name] = [*c, *w, lo, hi, sweep_]
        for ob in hand:
            ob["mobile"] = name


def _across(a, u, v):
    return -math.sin(a) * u + math.cos(a) * v


def frame(grid, pane):
    """Tour d'un vitrage : les bandes qui restent entre une grille (pare-brise, lunette) et son verre en retrait, de même taille."""
    return [np.stack([grid[0], pane[0]]), np.stack([grid[-1], pane[-1]]), np.stack([grid[:, -1], pane[:, -1]])]
