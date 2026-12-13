"""Pièces communes aux voitures de tools/cars : dessin des faces et accessoires en relief."""
import numpy as np

AMBER, RED, CLEAR, WHITE = (240, 125, 18), (165, 10, 12), (176, 184, 190), (238, 242, 246)
REVERSE, LETTER, TRIM, INK, SMOKE = (226, 228, 230), (205, 208, 212), (46, 46, 50), (16, 16, 18), (26, 26, 29)
KEYS = dict(scoop=False, wing="", rally=False)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def face(c, y, x, front=True):
    """z de la tôle au bout de la caisse, comme place() de build_cars."""
    z, k, bow, e = (c["top"][-1][0], c["nose"], c["bow"][0], 2.4) if front else (c["top"][0][0], c["tail"], c["bow"][1], 2.6)
    w = c["width"][-1 if front else 0][1]
    d = np.interp(y, *zip(*k)) - bow * abs(x / w) ** e
    return float(z + d if front else z - d)


# --- dessin
def pair(t, v, pts, rgb, rim=.010, mat=None):
    """Optique et son symétrique, cernées de noir."""
    for q in (pts, t.mirror(pts)):
        if rim:
            v.poly(t.grow(q, rim), t.BLACK, t.MATTE)
        v.poly(q, rgb, t.LAMP if mat is None else mat)


def black(t, v, pts, rgb=None):
    v.poly(pts, rgb or t.BLACK, t.MATTE)


def slats(t, v, x0, x1, ys, w=.005, rgb=(56, 58, 62), upright=False):
    for q in ys:
        v.line([(q, x0), (q, x1)] if upright else [(x0, q), (x1, q)], w, rgb, t.LAMP)


def headlamp(t, v, pts, bulbs):
    """Phare sous verre : fond gris et un ou plusieurs réflecteurs (x, y, rayon)."""
    pair(t, v, pts, CLEAR)
    for s in (1, -1):
        for x, y, r in bulbs:
            v.disc(s * x, y, r, (128, 136, 144), t.LAMP)
            v.disc(s * x, y, r * .80, WHITE, t.LAMP)
            v.disc(s * x, y, r * .30, (165, 174, 182), t.LAMP)


def cells(t, v, boxes, rim=.008):
    """Feux arrière en cases : (x0, y0, x1, y1, couleur)."""
    for x0, y0, x1, y1, rgb in boxes:
        pair(t, v, rect(x0, y0, x1, y1), rgb, rim)


def sides(v):
    return v["left"], v["right"]


def grips(t, v, c, flush=False):
    for s in sides(v):
        for z, y in c["handles"]:
            s.poly(rect(z - .09, y - .026, z + .09, y + .026), (20, 20, 22) if flush else (70, 70, 74), t.PAINT)


def fuel(v, z, y, side="right", r=.075):
    v[side].line(rect(z - r, y - r, z + r, y + r), .0035, close=True)


def bumpers(t, v, front, rear, rgb=TRIM, mat=None, cut=1.76, shelf=(2.06, -2.12), bow=(.09, .06)):
    """Pare-chocs d'une autre matière que la caisse : bandes (bas, haut) et leur dessus."""
    mat = t.MATTE if mat is None else mat
    for k, (a, b), sg in (("front", front, 1), ("rear", rear, -1)):
        v[k].poly(rect(-.95, a, .95, b), rgb, mat)
        for s in sides(v):
            s.poly(rect(sg * cut, a, sg * 2.25, b), rgb, mat)
            s.line([(sg * cut, a), (sg * cut, b)], .005, (8, 8, 9), t.MATTE)
        z, w = shelf[0 if sg > 0 else 1], bow[0 if sg > 0 else 1]
        edge = [(z - sg * w * abs(x / .8) ** 2.4, x) for x in np.linspace(-.9, .9, 25)]
        v["top"].poly(edge + [(sg * 2.25, .9), (sg * 2.25, -.9)], rgb, mat)


def arches(t, v, r=.43, rgb=TRIM):
    """Élargisseurs d'ailes noirs autour des roues."""
    for s in sides(v):
        for z in (1.3, -1.3):
            s.disc(z, .345, r + .008, (30, 30, 34), t.PAINT)
            s.disc(z, .345, r, rgb, t.MATTE)


def sill(t, v, y, rgb=TRIM, mat=None):
    for s in sides(v):
        s.poly(rect(-.95, 0, .95, y), rgb, t.MATTE if mat is None else mat)


def strip(t, v, y, w=.045, rgb=TRIM, span=(-2.25, 2.25), line=None):
    """Baguette de protection latérale, avec filet de couleur éventuel."""
    for s in sides(v):
        s.poly(rect(span[0], y - w / 2, span[1], y + w / 2), rgb, t.MATTE)
        if line:
            s.line([(span[0], y), (span[1], y)], .010, line, t.LAMP)


def seams(v, f=.56, r=.60):
    """Joints de pare-chocs peints."""
    for s in sides(v):
        s.line([(1.68, f), (1.78, f + .02), (2.25, f + .02)], .004)
        s.line([(-1.68, r), (-1.78, r + .02), (-2.25, r + .02)], .004)


def popups(v, z0, z1, x0, x1):
    """Contour des phares escamotables fermés."""
    for s in (1, -1):
        v["top"].line([(z0, s * x0), (z1, s * x0), (z1, s * x1), (z0, s * x1)], .006, (34, 34, 38), close=True)


def hatch(t, v, y0, w0, y1, w1):
    """Lunette presque verticale, vue de l'arrière."""
    q = [(-w0, y0), (w0, y0), (w1, y1), (-w1, y1)]
    v["rear"].poly(t.grow(q, .03), t.BLACK, t.MATTE)
    v["rear"].poly(q, (22, 28, 32), t.GLASS)


# --- relief
def colour(b, kind):
    return dict(mat=b.PLASTIC, color=b.DARK) if kind == "black" else dict(mat=b.PAINT, color=(1, 1, 1))


def recess(b, c, boxes):
    """Ouvertures creusées dans la face avant : (x0, y0, x1, y1, profondeur)."""
    body = b.bpy.data.objects["caisse"]
    for x0, y0, x1, y1, depth in boxes:
        y = (y0 + y1) / 2
        whole = body.data.copy()
        volume = lambda: sum(q.area * q.normal.dot(q.center) for q in body.data.polygons)
        before = volume()
        for nudge in (0, .0013, -.0017, .0031, -.0043):  # la découpe exacte échoue parfois : on décale à peine
            cut = b.rbox("creux", ((x0 + x1) / 2 + nudge, y + nudge, face(c, y, 0) - depth + .2 + nudge), (x1 - x0, y1 - y0, .4), b.PLASTIC, b.DARK, 0)
            b.apply(body, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
            b.bpy.data.objects.remove(cut)
            if .9 * before < volume() < before:
                break
            body.data = whole.copy()
        else:
            raise RuntimeError("ouverture impossible à creuser")
    b.shade(body, 32)


def fit(b, c, mirror="body", mz=.55, mx=.83, my=.08, msize=(.17, .11, .10), skirt="body", handle="body",
        pipes=((-.5, .036),), pipe_y=.265, chin="body", chin_y=.15, antenna=None, wipers=.80):
    roof, belt, width = (b.curve(c[k]) for k in ("roof", "belt", "width"))
    end = c["top"][-1][0]
    for s in (1, -1):
        y = float(belt(mz)) + my
        b.rbox("retro", (s * mx, y, mz), msize, bevel=.022, taper=lambda x, y, z: (x, y * (1 - .15 * max(z, 0)), z), **colour(b, mirror))
        b.rbox("retro_glace", (s * mx, y, mz - msize[2] / 2 - .001), (msize[0] * .82, msize[1] * .76, .006), b.CHROME, (.7, .75, .8), 0)
        b.rbox("retro_pied", (s * (mx - .09), y - .045, mz), (.12, .035, .06), b.PLASTIC, b.DARK, .01)
        if skirt:
            b.rbox("jupe", (s * .785, .19, 0), (.07, .08, 1.78), bevel=.015, **colour(b, skirt))
        if handle:
            for z, h in c["handles"]:
                b.rbox("poignee", (s * (float(width(z)) * .975 + .005), h, z), (.024, .030, .15), bevel=.008, **colour(b, handle))
        if wipers:
            b.rbox("essuie_glace", (s * .28 - .06, float(roof(wipers)) + .020, wipers), (.48, .010, .014), b.PLASTIC, b.DARK, 0, rot=-.5)
    for x, r in pipes:
        z = face(c, pipe_y, x, False)
        b.lathe("echappement", [(r * .78, .18), (r, .16), (r, -.08), (r * .86, -.08), (r * .8, .06), (0, .06)], (x, pipe_y, z + .01), "z", b.CHROME, (.75, .75, .77), 28)
    if chin:
        b.rbox("lame", (0, chin_y, end - .01), (1.44, .030, .20), bevel=.007, taper=lambda x, y, z: (x, y, z - c["bow"][0] * abs(x * .9) ** 2.4 / .10), **colour(b, chin))
    if antenna:
        x, z, h = antenna
        b.rbox("antenne", (x, h + .17, z), (.006, .36, .006), b.PLASTIC, b.DARK, 0, rot=-.3)


def lip(b, c, z, span=1.34, h=.05, chord=.13, kind="body", lift=.0):
    """Petit becquet posé sur la malle ou le hayon."""
    y = float(b.curve(c["top"])(z)) + lift
    b.rbox("becquet", (0, y + h * .35, z), (span, h, chord), bevel=.010,
           taper=lambda x, y, z: (x, y + .5 * b.smooth(.8, -1, z), z + .45 * abs(x) ** 3), **colour(b, kind))
    b.rbox("feu_stop", (0, y + h * .5, z - chord / 2 - .003), (.26, .016, .012), b.BRAKE, (.5, .02, .02), .003)


def wing(b, c, z, up, span=1.42, chord=.24, foot=.62, kind="body", rot=.05, thick=.034, foot_chord=.16):
    """Aileron sur deux montants."""
    deck = float(b.curve(c["top"])(z))
    b.rbox("aileron", (0, deck + up, z), (span, thick, chord), bevel=.008,
           taper=lambda x, y, q: (x, y * (.45 + .55 * b.smooth(1, -.2, q)), q + .10 * abs(x) ** 4), rot=rot, **colour(b, kind))
    for s in (1, -1):
        b.rbox("aileron_pied", (s * foot, deck + up / 2 - .02, z + .01), (.040, up + .04, foot_chord), bevel=.010, **colour(b, kind))


def round_lamp(b, c, x, y, r, front=True, ring=None, glow=(1, .97, .86), out=.0):
    """Phare rond en relief : cerclage et verre bombé."""
    z, s = face(c, y, x, front) + (out if front else -out), 1 if front else -1
    ring = ring or (b.CHROME, (.75, .76, .78))
    b.lathe("phare_bague", [(r + .012, -.06 * s), (r + .012, .006 * s), (r + .002, .014 * s), (r - .006, .004 * s)], (x, y, z), "z", *ring, 36)
    b.lathe("phare_verre", [(r - .004, .004 * s), (r * .6, .016 * s), (0, .022 * s)], (x, y, z), "z", b.GLOW if front else b.BRAKE, glow, 36, 60)
