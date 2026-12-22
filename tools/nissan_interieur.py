"""Outils communs aux Nissan de tools/cars : pièces posées sur la tôle, vitrages, optiques creusées, habitacle, dessous.

Repère des modules : x gauche, y au-dessus du sol, z vers l'avant ; `b` est le module build_cars."""
import numpy as np

import interior
from car_shape import above, along, inside, lift, skin, sweep

NOIR, TISSU, FONTE = (.012, .012, .014), (.030, .031, .034), (.045, .045, .048)


def hit(b, p, d):
    """Premier point de la caisse rencontré depuis `p` dans la direction `d`."""
    ok, at, _, _ = b.bpy.data.objects["caisse"].ray_cast(b.to_bl((p[0], p[1] - b.RIDE, p[2])), b.to_bl(d))
    if not ok:
        raise RuntimeError(f"aucune tôle en {p}")
    return np.array(b.from_bl(at)) + [0, b.RIDE, 0]


def front(b, pts, side=1):
    """Points (x, y) reportés sur la face avant (side = 1) ou arrière (-1)."""
    return np.array([hit(b, (x, y, 3 * side), (0, 0, -side)) for x, y in pts])


def snap(b, pts, out=.002):
    """Points de l'espace ramenés sur la tôle la plus proche, écartés de `out` ; rend aussi les normales."""
    p, n = [], []
    for q in pts:
        best = None
        for name in ("caisse", "habitacle"):
            ok, at, nor, _ = b.bpy.data.objects[name].closest_point_on_mesh(b.to_bl((q[0], q[1] - b.RIDE, q[2])))
            at, nor = np.array(b.from_bl(at)) + [0, b.RIDE, 0], np.array(b.from_bl(nor))
            far = np.linalg.norm(at - q)
            if ok and (best is None or far < best[0]):
                if name == "habitacle" and nor[1] + .5 * abs(nor[0]) < 0:  # peau ouverte : normale de sens quelconque
                    nor = -nor
                best = far, at, nor
        p.append(best[1] + best[2] * out)
        n.append(best[2])
    return np.array(p), np.array(n)


def path(pts, step=.014, soft=True):
    """Ligne rééchantillonnée ; soft = False garde les angles."""
    pts = np.array(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    n = max(int(d[-1] / step), 2) + 1
    if soft and len(pts) > 2:
        return along(pts, n)
    at = np.union1d(np.linspace(0, d[-1], n), d)
    return np.stack([np.interp(at, d, pts[:, k]) for k in range(3)], 1)


def lens(b, name, contour, mat, color=(1, 1, 1), out=.003, bulge=0., both=True, rings=6, patch=None):
    """Verre ou cache qui épouse la tôle à l'intérieur d'un contour fermé [(x, y, z)]."""
    c = np.array(contour, float)
    c = np.r_[c, c[:1]]
    mid = c[:-1].mean(0)
    grid = []
    for t in np.linspace(1, 0, rings):
        p, n = snap(b, mid + (c - mid) * t, out)
        grid.append(p + n * bulge * (1 - t * t))
    ob = skin(b, name, [np.array(grid)], mat, color, 60, both)
    if patch:
        ob["tex"], ob["patch"] = b.CARTEX, patch
    return ob


def disc(b, p, r, n=36, start=0., stop=2 * np.pi):
    """Cercle, ou arc, tracé dans le plan tangent à la tôle au point `p`."""
    q, nor = snap(b, [p], 0)
    u = np.cross([0, 1, 0], nor[0])
    u /= np.linalg.norm(u)
    v = np.cross(nor[0], u)
    a = np.linspace(start, stop, n, endpoint=stop - start < 6.28)[:, None]
    return q[0] + r * (np.cos(a) * u + np.sin(a) * v)


def carve(b, contour, z0, z1):
    """Découpe dans la caisse un prisme de contour (x, y) entre z0 et z1."""
    ob, n = b.bpy.data.objects["caisse"], len(contour)
    verts = [(x, y - b.RIDE, z) for z in (z0, z1) for x, y in contour]
    cut = b.to_object("coupe", verts, [tuple(range(n)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], b.PLASTIC)
    before = len(ob.data.vertices)
    b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
    b.bpy.data.objects.remove(cut)
    if not .5 * before < len(ob.data.vertices) < 3 * before:
        raise RuntimeError("ouverture impossible à creuser")


def well(b, contour, inner, deep, side=1):
    """Prise d'air : parois peintes qui se resserrent vers un fond noir ; contour, inner : bords [(x, y)] de même taille.
    Rend la profondeur, juste devant le fond, en fonction de x."""
    edge = front(b, contour, side)
    z, n = edge[:, 2], len(contour)
    carve(b, contour, side * (min(side * z) - deep - .03), side * 2.7)
    back = np.c_[inner, z - side * deep]
    lip = edge + np.c_[(np.mean(contour, 0) - np.array(contour)) * .02, np.full(n, -side * .006)]
    loop = lambda r: np.r_[r, r[:1]]
    skin(b, "puits", [np.array([loop(r) for r in (edge, lip, lip * .5 + back * .5, back)])], b.PAINT, (1, 1, 1), 40, False)
    far = np.repeat([[*np.mean(inner, 0), back[:, 2].min() if side > 0 else back[:, 2].max()]], n, 0)
    skin(b, "puits_fond", [np.array([loop(back), loop(far)])], b.PLASTIC, (.012, .012, .014), 60, False)
    fit = np.polyfit(back[:, 0], back[:, 2], 2)
    return lambda x: np.polyval(fit, x) + side * .006


def adouci(pts, times=2, close=True, k=.22):
    """Contour (x, y) aux angles arrondis, chaque coin rogné `times` fois de la part `k` de ses côtés."""
    q = np.array(pts, float)
    for _ in range(times):
        nxt = np.roll(q, -1, 0) if close else q[1:]
        cur = q if close else q[:-1]
        cut = np.stack([(1 - k) * cur + k * nxt, k * cur + (1 - k) * nxt], 1).reshape(-1, 2)
        q = cut if close else np.r_[q[:1], cut[1:-1], q[-1:]]
    return [tuple(p) for p in q]


def ring(half, n=44):
    """Contour fermé symétrique, d'après sa moitié gauche tracée du bas de l'axe vers le haut."""
    half = adouci(half, close=False)
    h = path(np.c_[half, np.zeros(len(half))], 1e-3, False)[:, :2]
    h = h[np.linspace(0, len(h) - 1, n).astype(int)]
    return [tuple(p) for p in h] + [(-x, y) for x, y in h[-2:0:-1]]


def grillage(b, name, half, depth, pitch, angles, r, color):
    """Barreaux espacés de `pitch`, coupés au contour symétrique `half` ; depth(x) : profondeur z."""
    c = np.array(ring(half))
    c = np.r_[c, c[:1]]
    for a in angles:
        d, m = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        u, v = c @ d, c @ m
        for h in np.arange(v.min() + pitch * .6, v.max() - pitch * .3, pitch):
            cut = sorted(u0 + (u1 - u0) * (h - v0) / (v1 - v0) for u0, u1, v0, v1 in zip(u, u[1:], v, v[1:]) if (v0 > h) != (v1 > h))
            for k0, k1 in zip(cut[::2], cut[1::2]):
                line = [d * k + m * h for k in np.linspace(k0, k1, 9 if abs(d[0]) > .7 else 2)]
                tube(b, name, [(x, y, depth(x)) for x, y in line], r, b.PLASTIC, color, 6, .06)


def rounds(x0, y0, x1, y1, r, n=6):
    """Rectangle aux coins arrondis, en (x, y)."""
    a = np.linspace(0, np.pi / 2, n)
    return [(cx + r * np.cos(q + t), cy + r * np.sin(q + t)) for cx, cy, t in
            ((x1 - r, y1 - r, 0), (x0 + r, y1 - r, np.pi / 2), (x0 + r, y0 + r, np.pi), (x1 - r, y0 + r, 1.5 * np.pi)) for q in a]


def joint(b, pts, w=.0045, color=NOIR, both=True, soft=True, mat=None, out=.0016):
    """Joint de tôle : fond sombre entre deux lèvres de peinture légèrement relevées."""
    p, n = snap(b, path(pts, soft=soft), 0)
    s = np.cross(np.gradient(p, axis=0), n)
    s /= np.linalg.norm(s, axis=1)[:, None] + 1e-9
    at = lambda u, h: p + s * u + n * h
    skin(b, "joint", [np.stack([at(-w / 2, out), at(w / 2, out)])], mat or b.PLASTIC, color, 60, both)
    if mat is None:
        rims = [np.stack([at(k * u, h) for u, h in ((w * .5, out - .0008), (w * .62, out + .0009), (w * 1.1, out + .0006), (w * 2.0, -.0004))]) for k in (1, -1)]
        skin(b, "joint_levre", rims, b.PAINT, (1, 1, 1), 60, both)


def tube(b, name, pts, r, mat, color, n=14, step=.03):
    """Tuyau de rayon r le long d'une ligne."""
    p = path(pts, step)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    u = np.cross(d[0], (0, 1, 0) if abs(d[0][1]) < .9 else (1, 0, 0))
    rings = []
    for q, t in zip(p, d):
        u = u - t * (u @ t)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        rings.append([tuple(q + r * (np.cos(a) * u + np.sin(a) * v)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)])
    sweep(b, name, rings, mat, color, 50)


def lettres(b, text, x, y, size, side, mat, color, depth=.004, name="ariblk.ttf", z=None):
    """Inscription en relief sur la face avant (side = 1) ou arrière (-1), centrée en (x, y) ; z : plan, si elle ne suit pas la tôle."""
    c = b.bpy.data.curves.new("lettres", "FONT")
    c.body, c.size, c.extrude, c.align_x, c.align_y = text, size, depth / 2, "CENTER", "CENTER"
    c.font = b.bpy.data.fonts.load("C:/Windows/Fonts/" + name, check_existing=True)
    c.resolution_u = 4
    ob = b.bpy.data.objects.new("lettres", c)
    b.bpy.context.scene.collection.objects.link(ob)
    b.bpy.context.view_layer.update()
    me = b.bpy.data.meshes.new_from_object(ob.evaluated_get(b.bpy.context.evaluated_depsgraph_get()))
    verts = [(x + side * v.co.x, y + v.co.y, v.co.z) for v in me.vertices]
    z = front(b, [v[:2] for v in verts], side)[:, 2] if z is None else np.full(len(verts), z)
    faces = [tuple(p.vertices) for p in me.polygons]
    b.bpy.data.objects.remove(ob)
    ob = b.to_object("inscription", [(u, v - b.RIDE, q + side * (w + depth / 2)) for (u, v, w), q in zip(verts, z)], faces, mat)
    ob["color"] = color
    b.shade(ob, 30)


# --- optiques creusées
def nappe(b, contour, side=1, nx=40, ny=8):
    """Grille de points de la tôle couvrant un contour fermé (x, y) sans creux vertical ; à relever avant de découper."""
    c = np.array(contour, float)
    c = np.r_[c, c[:1]]
    grid = []
    for x in np.linspace(c[:, 0].min() + 1e-4, c[:, 0].max() - 1e-4, nx):
        cut = [y0 + (y1 - y0) * (x - x0) / (x1 - x0) for (x0, y0), (x1, y1) in zip(c, c[1:]) if (x0 > x) != (x1 > x)]
        grid.append(front(b, [(x, y) for y in np.linspace(min(cut), max(cut), ny)], side))
    return np.array(grid)


def serre(contour, k):
    """Contour (x, y) rétréci de k mètres environ vers son milieu."""
    c = np.array(contour, float)
    m = (c.max(0) + c.min(0)) / 2
    half = (c.max(0) - c.min(0)) / 2
    return [tuple(q) for q in m + (c - m) * (1 - k / half)]


def pose(b, name, grid, mat, color, side=1, out=0., ribs=0., pitch=.008, across=False, both=False, angle=40):
    """Glace ou plastique d'optique : nappe décalée de `out` vers l'extérieur, avec stries de hauteur `ribs`."""
    a, c = grid.shape[:2]
    wave = np.abs(((grid[..., 1 if across else 0] / pitch) % 1) * 2 - 1) - .5
    g = grid.copy()
    g[..., 2] += side * (out + ribs * wave)
    skin(b, name, [g], mat, color, 20 if ribs else angle, both)


def alveole(b, contour, deep, side=1, wall=NOIR, back=NOIR, mat=None, shrink=.94, both=True, limit=None):
    """Boîtier d'optique : creuse la tôle le long du contour (x, y), pose les parois et le fond ; rend le bord sur la tôle."""
    pts = path(np.c_[list(contour) + [contour[0]], np.zeros(len(contour) + 1)], .010, False)[:-1, :2]
    edge = front(b, pts, side)
    inner = edge.mean(0) + (edge - edge.mean(0)) * [shrink, shrink, 1] - [0, 0, side * deep]
    if limit is not None:
        inner[:, 2] = side * np.maximum(side * inner[:, 2], limit)
    loop = lambda r: np.r_[r, r[:1]]
    far = min(side * inner[:, 2]) - .010
    for s in (1, -1) if both else (1,):
        carve(b, [(s * x, y) for x, y in pts], side * far, side * 2.7)
    lip = edge + np.c_[(edge.mean(0) - edge)[:, :2] * .015, np.full(len(edge), -side * .004)]
    skin(b, "boitier", [np.array([loop(edge), loop(lip), loop(inner)])], mat or b.PLASTIC, wall, 40, both)
    skin(b, "boitier_fond", [np.array([loop(inner), np.repeat([inner.mean(0)], len(inner) + 1, 0)])], b.PLASTIC, back, 40, both)
    return edge


def rond(b, p, r, side=1, rows=9, cols=61):
    """Grille polaire de points de la tôle autour de p (x, y), du milieu au bord ; à relever avant de découper."""
    a = np.linspace(0, 2 * np.pi, cols)
    return np.array([front(b, np.c_[p[0] + q * np.cos(a), p[1] + q * np.sin(a)], side) for q in np.linspace(1e-3, r, rows)])


def essuie(b, pivot, p, q, w=.011):
    """Essuie-glace : pivot, bras coudé, étrier et balai de p à q, en (x, z), posés sur la vitre."""
    at = lambda x, z, h: np.array([x, above(b, x, z) + h, z])
    p, q, o = (np.array(e, float) for e in (p, q, pivot))
    blade = [at(*(p + (q - p) * t), .0085) for t in np.linspace(0, 1, 12)]
    for name, line, wide, tall in (("balai", blade, w * .55, .012), ("etrier", [e + [0, .009, 0] for e in blade[2:-2]], w, .006)):
        rings = []
        for e in line:
            rings.append([tuple(e + [0, u * tall / 2, v * wide / 2]) for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        sweep(b, name, rings, b.PLASTIC, NOIR)
    mid = (p + q) / 2
    arm = [at(*(o + (mid - o) * t), .010 + .012 * min(1, 6 * t)) for t in (0, .12, .5, 1)]
    tube(b, "bras", arm, .0052, b.PLASTIC, (.018, .018, .02), 8, .05)
    b.lathe("pivot", [(.016, -.02), (.016, .008), (.010, .014), (0, .015)], tuple(at(*o, .004)), "y", b.PLASTIC, (.02, .02, .022), 20)


def levre(b, x, r, high):
    """Lèvre des ailes : bourrelet de rayon r et de saillie `high` autour des passages de roue, fondu à ses bouts."""
    for z in (1.3, -1.3):
        a = np.linspace(-.18, np.pi + .18, 60)
        away = np.stack([np.zeros(60), np.sin(a), np.cos(a)], 1)
        line, nor = snap(b, np.array([x, .338, z]) + away * r, 0)
        fade = np.minimum(1, np.minimum(a + .18, np.pi + .18 - a) / .30)[:, None] ** .7
        skin(b, "levre", [np.stack([line + away * d + nor * h * (fade if h > 0 else 1) for d, h in ((-.0075, -.004), (-.0070, .7 * high), (-.002, high), (.006, .7 * high), (.015, -.0004))], 1)], b.PAINT, angle=60)


def reflecteur(b, p, r, deep, side=1, bulb=.17, steps=26, color=(.82, .84, .87), glow=(1, .97, .86), both=True):
    """Parabole chromée à facettes, ampoule et son capuchon ; p : milieu du bord."""
    for s in (1, -1) if both else (1,):
        c = (s * p[0], p[1], p[2])
        h = lambda q: tuple((k * r, side * d * deep) for k, d in q)
        b.lathe("reflecteur", h([(1.06, -.05), (1.05, .06), (.98, .04), (.95, -.10), (.82, -.38), (.64, -.66), (.42, -.88), (.22, -1)]), c, "z", b.CHROME, color, steps, 12)
        b.lathe("reflecteur_culot", h([(.24, -.98), (.20, -.80), (0, -.80)]), c, "z", b.PLASTIC, (.05, .05, .055), 20)
        b.lathe("ampoule", h([(bulb, -.82), (bulb, -.50), (bulb * .75, -.40), (0, -.36)]), c, "z", b.GLOW, glow, 18, 60)


# --- vitrages
def verriere(top, belt, pillar, gap, sill, rows=16, cols=40):
    """Vitres latérales au galbe de window : verres de porte et de custode, et leur tour noir d'un seul tenant.

    top, belt : lignes 3D du haut et du bas ; pillar : bords avant et arrière du montant, ((z, y) haut, (z, y) bas)."""
    line = lambda q, k, z: np.interp(z, q[:, 2], q[:, k])
    t = top[np.argsort(top[:, 2])]
    l = belt[np.argsort(belt[:, 2])]

    def at(z, y):
        z, y = np.asarray(z, float), np.asarray(y, float)
        ty, by = line(t, 1, z), line(l, 1, z)
        k = np.clip((ty - y) / np.maximum(ty - by, 1e-6), 0, 1)
        return np.stack([line(t, 0, z) * (1 - k) + line(l, 0, z) * k + .012 * ((ty - by) / .37) ** 2 * 4 * k * (1 - k), y, z], -1)

    zs = np.linspace(l[0, 2], l[-1, 2], 900)
    roof = line(t, 1, zs)
    high, low = roof - gap * np.sqrt(1 + np.gradient(roof, zs) ** 2), line(l, 1, zs) + sill
    ok = zs[high - low > .018]
    panes = []
    for ends in ((ok[-1], pillar[0]), (pillar[1], ok[0])):
        grid = []
        for v in np.linspace(0, 1, rows):
            z = []
            for e in ends:
                if np.isscalar(e):
                    z.append(e)
                    continue
                y = np.linspace(e[1][1] - .06, e[0][1] + .04, 90)
                q = np.interp(y, [e[1][1], e[0][1]], [e[1][0], e[0][0]]) + (y - np.clip(y, e[1][1], e[0][1])) * (e[0][0] - e[1][0]) / (e[0][1] - e[1][1])
                f = (np.interp(q, zs, high) - y) / (np.interp(q, zs, high) - np.interp(q, zs, low))
                z.append(np.interp(v, *zip(*sorted(zip(f, q)))))
            z = np.linspace(*z, cols)
            grid.append(at(z, np.interp(z, zs, high) * (1 - v) + np.interp(z, zs, low) * v))
        panes.append(np.array(grid))
    full = lambda z: at(np.full(rows + 2, z), np.linspace(line(t, 1, z), line(l, 1, z), rows + 2))
    grown = lambda c: np.r_[at(c[:1, 2], line(t, 1, c[:1, 2])), c, at(c[-1:, 2], line(l, 1, c[-1:, 2]))]
    door, rear = panes
    trim = [np.stack([grown(door[:, -1]), grown(rear[:, 0])]), np.stack([*(full(z) for z in np.linspace(l[-1, 2], ok[-1], 7)), grown(door[:, 0])]),
            np.stack([grown(rear[:, -1]), *(full(z) for z in np.linspace(ok[0], l[0, 2], 7))])]
    for p in panes:
        foot = at(p[-1, :, 2], line(l, 1, p[-1, :, 2]))
        trim += [np.stack([at(p[0, :, 2], line(t, 1, p[0, :, 2])), p[0]]), np.stack([p[-1], foot, foot - [.004, .035, 0]])]
    return panes, trim


def vitrage(b, tinted, trim, roofs, liner):
    """Vitres transparentes, leur tour noir et la garniture du toit et des montants."""
    skin(b, "vitre_tour", trim, b.PLASTIC, NOIR, 50)
    skin(b, "vitre", tinted, b.VITRE, (.018, .026, .026), 50)
    interior.headliner(b, roofs, liner)
    roof = roofs[0]
    under = lift(roof, -.018)
    skin(b, "ciel_bord", [np.stack([roof[0], under[0]]), np.stack([roof[-1], under[-1]])], b.HABITACLE, NOIR, 50)


# --- habitacle
def retrait(line, d):
    """Demi-contour (x, z), de l'axe avant à l'axe arrière, rentré de d mètres."""
    q = np.array(line, float)
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    out = q + np.c_[t[:, 1], -t[:, 0]] * d
    out[[0, -1], 0] = 0
    return out


def cuve(b, levels, color):
    """Creuse la caisse, niveau par niveau, et détache les parois mises à nu pour les garnir. levels : [(demi-contour (x, z), fond)]."""
    ob = b.bpy.data.objects["caisse"]
    rings = []
    for half, floor in levels:
        ring = [tuple(q) for q in half] + [(-x, z) for x, z in list(half)[-2:0:-1]]
        n = len(ring)
        cut = b.to_object("coupe", [(x, y - b.RIDE, z) for y in (floor, 1.7) for x, z in ring],
                          [tuple(range(n)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], b.PLASTIC)
        before = len(ob.data.vertices)
        b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
        b.bpy.data.objects.remove(cut)
        if len(ob.data.vertices) < .4 * before:
            raise RuntimeError("cuve impossible à creuser")
        m = np.mean(ring, 0)
        rings.append(([tuple(m + (np.array(q) - m) * 1.004) for q in ring], floor))
    bare = [p.index for p in ob.data.polygons if any(p.center[2] + b.RIDE > f - .002 and inside((p.center[0], -p.center[1]), r) for r, f in rings)]
    co = [b.from_bl(v.co) for v in ob.data.vertices]
    me = b.bpy.data.meshes.new("garniture")
    faces = [tuple(ob.data.polygons[i].vertices) for i in bare]
    used = {v: k for k, v in enumerate(sorted({v for f in faces for v in f}))}
    me.from_pydata([b.to_bl(co[v]) for v in used], [], [tuple(used[v] for v in f) for f in faces])
    trim = b.bpy.data.objects.new("garniture", me)
    b.bpy.context.scene.collection.objects.link(trim)
    trim["mat"], trim["color"], trim["tex"] = b.HABITACLE, color, b.PLAIN
    bm = b.bmesh.new()
    bm.from_mesh(ob.data)
    bm.faces.ensure_lookup_table()
    b.bmesh.ops.delete(bm, geom=[bm.faces[i] for i in bare], context="FACES")
    bm.to_mesh(ob.data)
    bm.free()


def tablier(b, base, deep=.055):
    """Bande noire entre le pied des vitres et le bord de la cuve, posée sur la tôle avant de la creuser."""
    q = path(base, .03)
    rows = [np.c_[r[:, 0], np.zeros(len(r)), r[:, 1]] for r in (retrait(q[:, [0, 2]], d) for d in (-.006, deep * .5, deep))]
    for r in rows:
        for p in r:
            ok, at, _, _ = b.bpy.data.objects["caisse"].ray_cast(b.to_bl((p[0], 1.6, p[2])), (0, 0, -1))
            p[1] = at[2] + b.RIDE + .003
    skin(b, "tablier", [np.array(rows)], b.HABITACLE, NOIR, 50)


def cadran(b, x, y, z, r, tilt=.30, needle=2.2, red=True):
    """Cadran tourné vers le conducteur : cercle, fond noir, graduations et aiguille."""
    u, v = np.array([-1., 0, 0]), np.array([0, np.cos(tilt), np.sin(tilt)])
    w = np.array([0, np.sin(tilt), -np.cos(tilt)])
    c = np.array([x, y, z])
    at = lambda q, a, h: c + q * (np.cos(a) * u + np.sin(a) * v) + h * w
    turn = np.linspace(0, 2 * np.pi, 37)
    skin(b, "cadran_cercle", [np.array([[at(q, a, h) for a in turn] for q, h in ((r, 0), (r * 1.02, .006), (r * .95, .006), (r * .93, .001))])], b.CHROME, (.30, .30, .32), 40, False)
    skin(b, "cadran", [np.array([[at(q, a, .001) for a in turn] for q in (r * .95, 0)])], b.PLASTIC, (.008, .008, .009), 40, False)
    marks = []
    for k, a in enumerate(np.linspace(-.75, np.pi + .75, 13)):
        q0, da = (.70 if k % 2 == 0 else .80), .022
        marks.append(np.array([[at(r * q0, a - da, .0025), at(r * q0, a + da, .0025)], [at(r * .90, a - da, .0025), at(r * .90, a + da, .0025)]]))
    skin(b, "cadran_marques", marks, b.OPTIQUE, (.80, .80, .78), 40, False)
    skin(b, "aiguille", [np.array([[at(0, 0, .004) + (u + v) * .001, at(0, 0, .004) - (u + v) * .001], [at(r * .82, needle, .004), at(r * .82, needle, .004) + v * .0006]])], b.OPTIQUE,
         (.75, .10, .03) if red else (.8, .8, .8), 40, False)


def planche(b, cowl, driver, k):
    """Planche de bord au pied du pare-brise `cowl`, d'un montant à l'autre, casquette devant le conducteur, combiné, bouches d'air et console. k : cotes propres à la voiture."""
    foot = lambda x: tuple(np.interp(abs(x), *np.array(cowl)[:, [0, i]].T) for i in (1, 2))
    drop, wide = k.get("drop", .012), k["wide"]
    rings = []
    for x in np.linspace(-wide, wide, 57):
        y, z = foot(x)
        y -= drop
        hood = k["hood"] * np.exp(-(abs(x - driver) / .185) ** 6) + k.get("mid", 0) * np.exp(-(abs(x) / .13) ** 6)
        end = .035 * (abs(x) / wide) ** 8
        lip = k["lip"] + end - .035 * (hood > .02)
        rings.append([(x, y - .035, z - .025), (x, y - .006, z - .045), (x, y + .004 + hood * .35, z - .20), (x, y + .004 + hood * .85, lip + .10), (x, y + hood, lip + .035), (x, y - .006 + hood, lip + .008),
                      (x, y - .022 + hood * .8, lip), (x, y - .040 + hood * .5, lip + .012), (x, y - .055, lip + .055 + .05 * (hood > .02)), (x, y - .150, lip + .050 + .04 * (hood > .02)), (x, y - .170, lip + .015),
                      (x, y - .260, lip + .020), (x, y - .330, lip + .070), (x, y - .380, lip + .180), (x, y - .30, z - .06)])
    sweep(b, "planche", rings, b.HABITACLE, k["color"], 50)
    y, _ = foot(driver)
    y -= drop
    # Combiné : trois grands cadrans et deux petits, derrière la casquette
    zc = k["lip"] + .066
    b.rbox("combine", (driver, y - .085, zc), (.330, .120, .012), b.PLASTIC, (.012, .012, .013), .004, rot=.30)
    for dx, r, n in k["dials"]:
        cadran(b, driver + dx, y - .080 - (.012 if r < .03 else 0), zc - .014, r, needle=n)
    # Bouches d'air : cadre et lamelles
    for x in k["vents"]:
        vy, vz = y - .092, k["lip"] + .046
        b.rbox("aerateur", (x, vy, vz), (.112, .066, .016), b.PLASTIC, NOIR, .004)
        for q in np.linspace(-.022, .022, 5):
            b.rbox("aerateur_lame", (x, vy + q, vz - .009), (.098, .0035, .012), b.PLASTIC, FONTE, 0, rot=.35)
        b.rbox("aerateur_molette", (x, vy, vz - .016), (.012, .014, .006), b.PLASTIC, FONTE, .002)
    # Boîte à gants côté passager
    b.rbox("boite_gants", (-driver, y - .235, k["lip"] + .012), (.370, .120, .012), b.HABITACLE, tuple(c * 1.25 for c in k["color"]), .006)
    b.rbox("boite_gants_poignee", (-driver, y - .195, k["lip"] + .004), (.075, .016, .008), b.PLASTIC, FONTE, .003)
    # Façade centrale
    b.rbox("facade", (0, y - .262, k["lip"] + .004), (.225, .260, .050), b.HABITACLE, tuple(c * .8 for c in k["color"]), .012, rot=-.16)
    low = lambda h: k["lip"] - .024 - (h - .235) * .16  # la façade recule vers le haut
    for h in (.165, .225):
        b.rbox("autoradio", (0, y - h, low(h)), (.180, .050, .012), b.PLASTIC, (.016, .016, .018), .003, rot=-.16)
        b.rbox("autoradio_ecran", (-.015, y - h + .006, low(h) - .007), (.090, .018, .003), b.OPTIQUE, k.get("screen", (.05, .20, .12)), 0, rot=-.16)
        for x in np.linspace(-.075, .075, 6):
            b.rbox("autoradio_touche", (x, y - h - .015, low(h) - .008), (.018, .007, .004), b.PLASTIC, (.10, .10, .105), .001, rot=-.16)
    for x in (-.062, 0, .062):
        b.lathe("bouton", [(.019, 0), (.018, -.016), (.012, -.019), (0, -.019)], (x, y - .300, low(.300)), "z", b.PLASTIC, FONTE, 24)
        b.rbox("bouton_trait", (x, y - .291, low(.300) - .020), (.003, .014, .002), b.OPTIQUE, (.8, .8, .8), 0)


def console(b, y, lip, k):
    """Console centrale : soufflet et levier de vitesses, frein à main, coffret."""
    rings = []
    for z, h, w in ((lip + .06, y + .10, .110), (lip - .06, y + .045, .105), (.18, y + .020, .098), (-.05, y + .010, .092), (-.22, y + .015, .092), (-.40, y + .060, .088), (-.60, y + .055, .085), (-.66, y + .02, .080)):
        rings.append([(-w, .28, z), (-w, h - .030, z), (-w * .93, h - .008, z), (-w * .80, h, z), (w * .80, h, z), (w * .93, h - .008, z), (w, h - .030, z), (w, .28, z)])
    sweep(b, "console", rings, b.HABITACLE, k["color"], 40)
    zl = .17
    b.lathe("soufflet_cadre", [(.062, -.004), (.062, .008), (.054, .012), (.050, .006)], (0, y + .018, zl), "y", b.CHROME, (.35, .35, .37), 28)
    b.lathe("soufflet", [(.052, .004), (.046, .020), (.048, .026), (.036, .040), (.038, .046), (.024, .062), (.012, .078)], (0, y + .018, zl), "y", b.HABITACLE, (.018, .018, .02), 24, 60)
    top = np.array([0, y + .185, zl - .020])
    interior.rod(b, "levier", (0, y + .080, zl), top, .006, b.CHROME, (.6, .6, .62))
    b.lathe("levier_pommeau", [(.010, -.026), (.019, -.012), (.0235, .006), (.021, .022), (.012, .031), (0, .033)], tuple(top), "y", b.CHROME if k.get("knob") else b.PLASTIC, k.get("knob") or (.02, .02, .022), 28, 60)
    x = .042
    interior.rod(b, "frein_main", (x, y + .030, -.16), (x, y + .085, .02), .011, b.PLASTIC, FONTE)
    interior.rod(b, "frein_main_poignee", (x, y + .070, -.03), (x, y + .100, .075), .016, b.HABITACLE, (.018, .018, .02))
    b.rbox("frein_main_bouton", (x, y + .104, .088), (.014, .014, .020), b.CHROME, (.6, .6, .62), .003, rot=-.25)


def porte(b, s, x, z0, z1, low, belt, k):
    """Contre-porte : panneau galbé, accoudoir, poignée de tirage, serrure, haut-parleur."""
    zs, ys = np.linspace(z0, z1, 34), np.linspace(0, 1, 26)
    grid = []
    for z in zs:
        top = np.interp(z, belt[:, 2], belt[:, 1]) - .004
        edge = np.interp(z, belt[:, 2], belt[:, 0]) - .020
        row = []
        for t in ys:
            y = low + (top - low) * t
            arm = np.exp(-((y - k["arm"]) / .038) ** 4) * b.smooth(z0 + .05, z0 + .16, z) * (1 - b.smooth(z1 - .30, z1 - .16, z))
            pocket = np.exp(-((y - low - .09) / .055) ** 4) * b.smooth(z0 + .10, z0 + .20, z) * (1 - b.smooth(z1 - .35, z1 - .28, z))
            base = x - .010 + (edge - x + .010) * b.smooth(.80, 1, t)
            row.append((s * (base - .055 * arm - .022 * pocket), y, z))
        grid.append(row)
    skin(b, "contre_porte", [np.array(grid)], b.HABITACLE, k["color"], 50, False)
    mid = np.interp(.0, belt[:, 2], belt[:, 1])
    b.rbox("contre_porte_tissu", (s * (x - .014), (k["arm"] + mid) / 2 + .012, (z0 + z1) / 2 - .04), (.010, (mid - k["arm"]) * .46, (z1 - z0) * .60), b.HABITACLE, k["cloth"], .004)
    b.rbox("porte_poignee", (s * (x - .022), k["arm"] + .115, z1 - .30), (.012, .030, .110), b.CHROME, (.40, .40, .42), .004)
    b.rbox("porte_poignee_fond", (s * (x - .013), k["arm"] + .115, z1 - .30), (.010, .046, .135), b.PLASTIC, NOIR, .006)
    b.rbox("porte_commandes", (s * (x - .058), k["arm"] + .034, z1 - .42), (.046, .010, .120), b.PLASTIC, (.02, .02, .022), .003)
    for q in (-.03, .015):
        b.rbox("porte_bouton", (s * (x - .058), k["arm"] + .041, z1 - .42 + q), (.018, .007, .026), b.PLASTIC, FONTE, .002)
    b.lathe("haut_parleur", [(.076, 0), (.076, -.012 * s), (.070, -.016 * s), (.066, -.010 * s), (0, -.013 * s)], (s * (x - .012), low + .11, z1 - .16), "x", b.PLASTIC, (.022, .022, .024), 36)


def ceinture(b, s, high, low, y, z):
    """Ceinture de sécurité : sangle du montant à l'enrouleur, brin vers l'assise et boucle."""
    for name, p, q in (("sangle", high, low), ("sangle", high + np.array([-.008, -.01, .012]), np.array([.555, y + .02, z + .06]))):
        p, q = np.array(p, float), np.array(q, float)
        skin(b, name, [np.array([[(s * e[0], e[1], e[2] + d) for d in (-.023, .023)] for e in (p + (q - p) * t for t in np.linspace(0, 1, 8))])], b.HABITACLE, (.022, .022, .024), 50, False)
    b.rbox("sangle_renvoi", (s * high[0], high[1], high[2]), (.016, .034, .062), b.PLASTIC, (.03, .03, .032), .005)
    b.rbox("boucle", (s * .125, y + .055, z + .10), (.020, .075, .034), b.PLASTIC, (.03, .03, .032), .005, rot=-.3)
    b.rbox("boucle_bouton", (s * .125, y + .093, z + .112), (.014, .006, .022), b.OPTIQUE, (.55, .03, .03), .001, rot=-.3)


def habitacle(b, cowl, belt, k):
    """Aménagement complet, volant à droite. cowl : pied du pare-brise ; belt : pied des vitres latérales ; k : cotes et couleurs."""
    d, (sy, sz) = -.36, k["seat"]
    planche(b, cowl, d, k)
    console(b, k["tunnel"], k["lip"], k)
    interior.steering(b, d, *k["wheel"], tilt=k.get("tilt", .42), radius=.182, spokes=k["spokes"], hub=k.get("hub", .062))
    for x, z in ((d - .10, .30), (d + .10, .30)):  # comodos
        interior.rod(b, "comodo", (d, k["wheel"][0] - .035, z), (x + (x - d) * .35, k["wheel"][0] - .010, z - .02), .006, b.PLASTIC, (.02, .02, .022))
    belt = np.array(belt)[::-1]
    for s in (1, -1):
        interior.seat(b, s * .355, sy, sz, k["leather"], k["cloth"], wide=k.get("seat_wide", .235), high=k.get("back", .60), bolster=k.get("bolster", .045), bucket=k.get("bucket", False))
        porte(b, s, k["side"], -.60, .56, .30, belt, k)
        ceinture(b, s, np.array(k["anchor"]), np.array([k["side"] - .02, .36, k["anchor"][2] - .02]), sy, sz)
        # Banquette : deux places creusées
        q, r = k["bench"]
        interior.cushion(b, "banquette", [((s * .265, q, r + .30), (1, 0), .245, .060, .018), ((s * .265, q - .005, r + .12), (1, 0), .245, .065, .026), ((s * .265, q - .02, r), (1, 0), .240, .055, .010)], k["leather"])
        up = k["bench_top"]
        interior.cushion(b, "banquette_dossier", [((s * .265, q + .02, r + .02), (.30, .95), .245, .055, .012), ((s * .265, (q + up) / 2, r - .05), (.30, .95), .245, .060, .026),
                                                  ((s * .265, up - .05, r - .11), (.35, .93), .225, .052, .012), ((s * .265, up, r - .125), (.5, .85), .170, .040, .004)], k["leather"])
        interior.cushion(b, "banquette_milieu", [((s * .265, q + .10, r + .035), (.30, .95), .130, .022, 0), ((s * .265, up - .10, r - .052), (.32, .94), .130, .020, 0)], k["cloth"], n=28)
        b.rbox("tapis", (s * .35, .284, .16), (.42, .012, .56), b.HABITACLE, (.016, .016, .018), .004)
        # Pare-soleil
        x, yv, zv = k["visor"]
        interior.cushion(b, "pare_soleil", [((s * x, yv, zv), (1, -.25), .165, .009, 0), ((s * x, yv + .030, zv - .13), (1, -.25), .165, .009, 0)], k["liner"], n=24)
    # Rétroviseur intérieur
    xr, yr, zr = k["mirror"]
    b.rbox("retro_int", (xr, yr, zr), (.235, .062, .026), b.PLASTIC, (.02, .02, .022), .012, rot=.10)
    b.rbox("retro_int_glace", (xr, yr, zr - .0135), (.215, .046, .003), b.CHROME, (.62, .66, .70), .001, rot=.10)
    interior.rod(b, "retro_int_pied", (xr, yr + .012, zr + .008), (xr, yr + .058, zr + .022), .007, b.PLASTIC, (.02, .02, .022))
    b.rbox("plafonnier", (0, yr + .070, zr - .16), (.11, .016, .07), b.PLASTIC, tuple(c * .8 for c in k["liner"]), .004)


# --- dessous
def dessous(b, k):
    """Fond noir au ras de la tôle, longerons, mécanique, échappement et trains roulants."""
    ob = b.bpy.data.objects["caisse"]

    def low(x, z):
        ok, at, _, _ = ob.ray_cast(b.to_bl((x, -1 - b.RIDE, z)), (0, 0, 1))
        return at[2] + b.RIDE if ok and at[2] + b.RIDE < .42 else np.nan

    for z0, z1, w in k["floor"]:
        zs, xs = np.linspace(z0, z1, max(int((z1 - z0) / .05), 3)), np.linspace(0, 1, 15)
        grid = np.array([[(x * w(z), 0, z) for x in xs] for z in zs])
        h = np.array([[low(x, z) for x, _, z in row] for row in grid])
        mid = np.nanmedian(h, 1)[:, None]
        h = np.fmin(np.where(np.isnan(h), mid, h), mid + .025)  # sans remonter dans les prises d'air
        grid[..., 1] = h - .004
        skin(b, "fond_caisse", [grid], b.PLASTIC, (.018, .018, .02), 40)
    f = k["ground"]  # hauteur du plancher
    dark = dict(mat=b.PLASTIC, color=(.028, .028, .031))
    iron = dict(mat=b.METAL, color=(.20, .20, .21))
    for s in (1, -1):
        b.rbox("longeron", (s * .40, f - .012, .10), (.075, .044, 1.90), bevel=.008, **dark)
        b.rbox("bas_caisse_pli", (s * .70, f - .006, 0), (.030, .034, 1.66), bevel=.004, **dark)
        b.rbox("longeron_av", (s * .40, f - .008, 1.52), (.070, .040, .85), bevel=.008, **dark)
    for z in np.linspace(-.75, .85, 5):
        b.rbox("traverse", (0, f - .006, z), (1.36, .026, .055), bevel=.006, **dark)
    b.rbox("tunnel", (0, f - .004, .05), (.250, .020, 1.70), b.PLASTIC, (.010, .010, .012), .004)
    # Moteur, boîte, arbre et pont
    b.rbox("carter", (0, f - .020, 1.42), (.300, .090, .46), b.METAL, (.24, .24, .25), .025, lambda x, y, z: (x * (.86 + .14 * y), y * (.75 + .25 * (z > -.2)), z))
    for q in np.linspace(-.17, .17, 6):
        b.rbox("carter_nervure", (0, f - .066, 1.42 + q), (.230, .010, .008), b.METAL, (.26, .26, .27), .002)
    b.lathe("carter_bouchon", [(.014, .006), (.014, -.008), (0, -.008)], (.06, f - .066, 1.26), "y", b.METAL, (.4, .4, .42), 6)
    b.rbox("boite", (0, f + .005, .92), (.210, .100, .60), b.METAL, (.27, .27, .28), .03, lambda x, y, z: (x * (.72 + .28 * z), y * (.70 + .30 * z), z))
    interior.rod(b, "arbre", (0, f - .002, .62), (0, f + .006, -1.12), .034, b.METAL, (.18, .18, .19), 20)
    for z in (.60, -.28, -1.08):
        interior.rod(b, "arbre_joint", (0, f, z - .03), (0, f, z + .03), .046, b.METAL, (.24, .24, .25), 20)
    b.lathe("pont", [(0, .14), (.060, .13), (.105, .07), (.120, 0), (.105, -.07), (.060, -.11), (0, -.12)], (0, f + .055, -1.27), "x", b.METAL, (.22, .22, .23), 32)
    b.rbox("reservoir", (-.02, f + .058, -1.62), (.90, .110, .32), b.PLASTIC, (.035, .035, .038), .035)
    for x in (-.25, .22):
        b.rbox("reservoir_sangle", (x, f + .057, -1.62), (.035, .118, .33), b.METAL, (.16, .16, .17), .034)
    # Échappement : du collecteur aux sorties
    for r, pts in k["pipes"]:
        tube(b, "tuyau", pts, r, b.METAL, (.30, .29, .28), 16)
    for p, size, r in k["mufflers"]:
        b.rbox("silencieux", p, size, b.METAL, (.36, .36, .37), r)
    # Pare-boue et trains : tout reste en deçà de x = 0,59 pour laisser tourner les roues
    for wz in (1.3, -1.3):
        for s in (1, -1):
            hub = (s * .592, .335, wz)
            b.lathe("moyeu", [(0, 0), (.070, 0), (.078, -.020 * s), (.060, -.050 * s), (0, -.055 * s)], hub, "x", iron["mat"], iron["color"], 28)
            for dz in (.13, -.13):
                tube(b, "triangle_bas", [(s * .30, f + .020, wz + dz), (s * .45, f + .022, wz + dz * .62), (s * .588, .262, wz)], .017, b.METAL, (.16, .16, .17), 10)
                tube(b, "triangle_haut", [(s * .37, .520, wz + dz * .8), (s * .588, .505, wz)], .011, b.METAL, (.16, .16, .17), 10)
            interior.rod(b, "biellette", (s * .30, f + .030, wz - .15), (s * .588, .300, wz - .10), .010, b.METAL, (.22, .22, .23))
            top, foot = np.array([s * .470, .612, wz]), np.array([s * .520, .270, wz])
            interior.rod(b, "amortisseur", foot, foot + (top - foot) * .55, .026, b.METAL, k["damper"], 20)
            interior.rod(b, "amortisseur_tige", foot + (top - foot) * .5, top, .010, b.CHROME, (.7, .7, .72), 12)
            t = np.linspace(0, 1, 6 * 14)
            axis = foot + (top - foot) * (.30 + .66 * t)[:, None]
            coil = axis + .052 * np.c_[np.cos(t * 12 * np.pi), np.zeros(len(t)), np.sin(t * 12 * np.pi)]
            tube(b, "ressort", coil, .0062, b.METAL, k["spring"], 7, .024)
        b.rbox("berceau", (0, f - .006, wz - .02), (.62, .046, .10), bevel=.012, **dark)
        interior.rod(b, "barre_stabilisatrice", (-.52, f + .012, wz + .20 * np.sign(wz)), (.52, f + .012, wz + .20 * np.sign(wz)), .012, b.METAL, (.16, .16, .17))


def logements(b):
    """Dégage la suspension : une poche derrière chaque roue, et une autre en dessous."""
    for wz in (1.3, -1.3):
        for s in (1, -1):
            cut = b.rbox("creux", (s * .4805, .42, wz + .0007), (.241, .40, .34), b.PLASTIC, b.DARK, 0)
            b.apply(b.bpy.data.objects["caisse"], dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
            b.bpy.data.objects.remove(cut)
