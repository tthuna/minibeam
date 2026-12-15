"""Carrosseries modélisées sur mesure, d'après des sections relevées sur la voiture.

Une section est une suite de points (x, y) du bas de caisse à l'axe du toit ; `b` est le module build_cars."""
import numpy as np


def pchip(t, v):
    """Interpolation monotone par morceaux, sans dépassement."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    h = np.diff(t)
    d = np.diff(v, axis=0) / h.reshape(-1, *[1] * (v.ndim - 1))
    m = np.zeros_like(v)
    m[0], m[-1] = d[0], d[-1]
    if len(t) > 2:
        a, b = d[:-1], d[1:]
        w1, w2 = (2 * h[1:] + h[:-1]).reshape(-1, *[1] * (v.ndim - 1)), (h[1:] + 2 * h[:-1]).reshape(-1, *[1] * (v.ndim - 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            m[1:-1] = np.where(a * b > 0, (w1 + w2) / (w1 / a + w2 / b), 0)

    def f(q):
        q = np.asarray(q, float)
        i = np.clip(np.searchsorted(t, q, "right") - 1, 0, len(h) - 1)
        k = [1] * (v.ndim - 1)
        s, g = ((q - t[i]) / h[i]).reshape(-1, *k), h[i].reshape(-1, *k)
        r = (2 * s**3 - 3 * s**2 + 1) * v[i] + (s**3 - 2 * s**2 + s) * g * m[i] + (3 * s**2 - 2 * s**3) * v[i + 1] + (s**3 - s**2) * g * m[i + 1]
        return r if q.ndim else r[0]
    return f


class Shell:
    """Caisse tendue entre des sections, nez et poupe arrondis en plan.

    keel : [(z, section)], de l'avant vers l'arrière ; creases : rangs des arêtes vives ; counts : points par intervalle.
    nose, tail : z de la tôle dans l'axe selon la hauteur, valables dans les bornes `clip`.
    plan(x, front) : recul du bout en s'éloignant de l'axe ; reach : z où commencent le relief puis l'arrondi, devant et derrière."""

    def __init__(self, keel, creases, counts, nose, tail, clip, plan, reach, arch=.372, corners=None):
        """corners : ((rayon, demi-largeur) devant, idem derrière) pour arrondir les coins, la caisse se resserrant sans
        que ses points se tassent ; plan ne donne alors que le galbe de la face. Le rayon peut dépendre de la hauteur."""
        self.keel, self.creases, self.counts, self.clip, self.plan, self.reach, self.arch = keel, creases, counts, clip, plan, reach, arch
        self.corners = corners
        self.net = pchip([-z for z, _ in keel], [p for _, p in keel])
        self.nose, self.tail = (pchip(*zip(*k)) for k in (nose, tail))
        self.z1, self.z0 = keel[0][0], keel[-1][0]

    # Coin en super-ellipse : sa courbure part de zéro, sans marche dans les reflets
    POWER = 2.6

    def corner(self, front, y):
        r, w = self.corners[0 if front else 1]
        return (r(y) if callable(r) else r), w

    def drop(self, x, front, y=.5):
        """Recul du coin arrondi à la distance x de l'axe."""
        if not self.corners:
            return 0.0
        r, w = self.corner(front, y)
        d = min(max(abs(x) - (w - r), 0), r) / r
        return r * (1 - (1 - d ** self.POWER) ** (1 / self.POWER))

    def narrow(self, z, y):
        """Rétrécissement d'un point de section près d'un bout, pour l'arrondi du coin."""
        if not self.corners:
            return 1.0
        (r, w), end = (self.corner(True, y), self.z1) if z > 0 else (self.corner(False, y), self.z0)
        d = min(max(r - abs(end - z), 0), r) / r
        return (w - r + r * (1 - d ** self.POWER) ** (1 / self.POWER)) / w

    def front_z(self, x, y):
        return float(self.nose(np.clip(y, *self.clip[0]))) - self.plan(x, True) - self.drop(x, True, y)

    def rear_z(self, x, y):
        return float(self.tail(np.clip(y, *self.clip[1]))) + self.plan(x, False) + self.drop(x, False, y)

    def bend(self, b, x, y, z):
        """Place un point de section sur la vraie forme du nez et de la poupe."""
        (n0, n1), (t0, t1) = self.reach
        if z > 0:  # l'arrondi en plan part de loin, le relief du pare-chocs reste au bout
            return z + float(b.smooth(n0, self.z1, z)) * (float(self.nose(np.clip(y, *self.clip[0]))) - self.z1) - float(b.smooth(n1, self.z1, z)) * self.plan(x, True)
        return z + float(b.smooth(t0, self.z0, z)) * (float(self.tail(np.clip(y, *self.clip[1]))) - self.z0) + float(b.smooth(t1, self.z0, z)) * self.plan(x, False)

    def section(self, z):
        """Demi-section lissée entre les arêtes vives, en partant de l'axe du plancher."""
        p = self.net(-z)
        # Points resserrés vers le bord : les coins arrondis du nez et de la poupe se jouent sur quelques centimètres
        out = [(x, p[0][1]) for x in p[0][0] * np.sin(np.linspace(0, np.pi / 2, 14))[:-1]]
        cuts = [0, *self.creases, len(p) - 1]
        for a, b_ in zip(cuts, cuts[1:]):
            q = p[a:b_ + 1]
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            f = pchip(t, q)
            if b_ == len(p) - 1:  # capot et malle : bombé régulier jusqu'à l'axe
                for k in np.sin(np.linspace(np.pi / 2, 0, 14)):
                    out.append((q[0][0] * k, q[1][1] + (q[0][1] - q[1][1]) * k ** 2.2))
                continue
            for i in range(b_ - a):
                for s in np.linspace(t[i], t[i + 1], self.counts[a + i + 1] + 1)[:-1]:
                    out.append(tuple(f(s)))
        return np.array(out)

    def body(self, b):
        """Caisse : sections tendues entre les arêtes, bouts fermés par un carreau de Coons."""
        zs = np.r_[np.linspace(self.z0, -1.75, 26), np.linspace(-1.75, 1.75, 100)[1:-1], np.linspace(1.75, self.z1, 26)]
        halves = [np.array([(x * self.narrow(z, y), y) for x, y in self.section(z)]) for z in zs]
        n = len(halves[0])
        verts, faces = [], []
        put = lambda x, y, z: verts.append((x, y - b.RIDE, self.bend(b, x, y, z)))
        for z, h in zip(zs, halves):
            for x, y in h:
                put(x, y, z)
            for x, y in h[-2:0:-1]:
                put(-x, y, z)
        m = 2 * n - 2
        for k in range(len(zs) - 1):
            faces += [(k * m + i, k * m + (i + 1) % m, (k + 1) * m + (i + 1) % m, (k + 1) * m + i) for i in range(m)]
        for z, h in ((zs[0], halves[0]), (zs[-1], halves[-1])):
            low, side, high = h[:14], h[13:n - 13], h[n - 14:][::-1]
            low, high = (np.r_[[(-x, y) for x, y in e[:0:-1]], e] for e in (low, high))
            u = ((low[:, 0] - low[0, 0]) / (low[-1, 0] - low[0, 0]))[:, None, None]
            v = ((side[:, 1] - side[0, 1]) / (side[-1, 1] - side[0, 1]))[None, :, None]
            left = np.c_[-side[:, 0], side[:, 1]]
            grid = (1 - v) * low[:, None] + v * high[:, None] + (1 - u) * left[None] + u * side[None]
            grid -= (1 - u) * (1 - v) * low[0] + u * (1 - v) * low[-1] + (1 - u) * v * high[0] + u * v * high[-1]
            base, (a, c) = len(verts), grid.shape[:2]
            for x, y in grid.reshape(-1, 2):
                put(x, y, z)
            faces += [(base + i * c + j, base + (i + 1) * c + j, base + (i + 1) * c + j + 1, base + i * c + j + 1) for i in range(a - 1) for j in range(c - 1)]
        ob = b.to_object("caisse", verts, faces, b.BODY)
        ob["tex"] = b.CARTEX
        b.outward(ob)
        for wz in (b.WHEEL_Z, -b.WHEEL_Z):
            for s in (1, -1):
                b.bpy.ops.mesh.primitive_cylinder_add(vertices=80, radius=self.arch, depth=.42, location=b.to_bl((s * .80, b.WHEEL_R - b.RIDE + .008, wz)), rotation=(0, np.pi / 2, 0))
                cut = b.bpy.context.object
                b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
                b.bpy.data.objects.remove(cut)
                b.outward(ob)
        b.shade(ob, 24)


def greenhouse(b, roof, base, wall, crown, rail, bow):
    """Habitacle : montants inclinés, pare-brise et lunette galbés en plan.

    roof : profil (z, y) dans l'axe ; base : hauteur du bas des anneaux ; wall(y, z) : demi-largeur de la vitre latérale ;
    crown : bombé du toit ; rail : arrondi du bord ; bow(z) : avance du verre sur les côtés, à x = .66."""
    line = pchip([-z for z, _ in roof], [y for _, y in roof])
    verts, faces, rings = [], [], []
    for z in np.linspace(roof[-1][0], roof[0][0], 130):
        top = max(float(line(-z)), base + .006)
        r = min(rail, (top - base) * .45)
        dome = crown * min(1, (top - base) / .25)
        half = [(wall(y, z), y) for y in np.linspace(base, top - .86 * r - dome, 22)]
        xc, yc = half[-1]
        for a in np.linspace(0, np.pi / 2, 9)[1:]:
            half.append((xc - r * 1.25 * (1 - np.cos(a)), yc + r * .86 * np.sin(a)))
        xe, ye = half[-1]
        half += [(xe * x, ye + (top - ye) * (1 - x ** 2.2)) for x in np.linspace(1, 0, 15)[1:]]
        ring = half + [(-x, y) for x, y in half[-2::-1]]
        rings.append(len(verts))
        for x, y in ring:
            w = min(abs(x) / .66, 1.15) ** 2
            verts.append((x, y - b.RIDE, bow(z, w)))
    n = len(ring)
    for p, q in zip(rings, rings[1:]):
        faces += [(p + i, p + i + 1, q + i + 1, q + i) for i in range(n - 1)]
    ob = b.to_object("habitacle", verts, faces, b.BODY)
    ob["tex"] = b.CARTEX
    b.shade(ob, 40)


# --- habitacle tendu entre des lignes relevées en trois dimensions
def along(points, n):
    """n points régulièrement espacés sur la courbe lisse qui passe par `points`."""
    p = np.asarray(points, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    fine = np.linspace(0, t[-1], 40 * len(p))
    q = pchip(t, p)(fine)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.linspace(0, d[-1], n)
    return np.stack([np.interp(at, d, q[:, k]) for k in range(3)], 1)


def coons(start, end, axis, edge):
    """Surface tendue entre quatre courbes : deux en travers (de l'axe au bord), deux en long."""
    u, v = np.linspace(0, 1, len(start))[None, :, None], np.linspace(0, 1, len(axis))[:, None, None]
    flat = (1 - v) * ((1 - u) * start[0] + u * start[-1]) + v * ((1 - u) * end[0] + u * end[-1])
    return (1 - v) * start[None] + v * end[None] + (1 - u) * axis[:, None] + u * edge[:, None] - flat


def band(inner, outer, bulge, n):
    """Bande bombée entre deux courbes de même taille ; `bulge` : flèche au milieu, une par rang."""
    along_, across = np.gradient((inner + outer) / 2, axis=0), outer - inner
    out = np.cross(along_, across)
    out /= np.linalg.norm(out, axis=1)[:, None]
    out *= np.sign(out[:, 1] + .3 * out[:, 0])[:, None]  # vers le haut et l'extérieur
    s = np.linspace(0, 1, n)[None, :, None]
    return inner[:, None] + across[:, None] * s + out[:, None] * 4 * s * (1 - s) * np.broadcast_to(bulge, len(inner))[:, None, None]


def lift(grid, h):
    """Écarte une grille de `h` mètres, du côté de l'extérieur de la voiture gauche."""
    n = np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1))
    n /= np.linalg.norm(n, axis=2)[..., None] + 1e-12
    if (n[..., 1] + .5 * n[..., 0]).mean() < 0:
        n = -n
    return grid + n * h


def skin(b, name, grids, mat, color=(1, 1, 1), angle=30, both=True):
    """Objet fait de grilles de points et de leurs symétriques."""
    verts, faces = [], []
    for g in grids:
        for s in (1, -1) if both else (1,):
            base, (a, c) = len(verts), g.shape[:2]
            verts += [(s * x, y - b.RIDE, z) for x, y, z in g.reshape(-1, 3)]
            faces += [(base + i * c + j, base + (i + 1) * c + j, base + (i + 1) * c + j + 1, base + i * c + j + 1) for i in range(a - 1) for j in range(c - 1)]
    ob = b.to_object(name, verts, faces, mat)
    ob["color"] = color
    b.shade(ob, angle)
    return ob


# --- pièces rapportées
def hollow(b, ob, x, y, w, h, floor):
    """Creuse une ouverture rectangulaire jusqu'à z = floor ; la découpe exacte échoue parfois : on décale à peine."""
    side = 1 if floor > 0 else -1
    volume = lambda: sum(q.area * q.normal.dot(q.center) for q in ob.data.polygons)
    whole, before = ob.data.copy(), volume()
    for nudge in (0, .0011, -.0017, .0029, -.0037):
        cut = b.rbox("creux", (x + nudge, y + nudge, floor + side * .25), (2 * w, 2 * h, .5), b.PLASTIC, b.DARK, 0)
        b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
        b.bpy.data.objects.remove(cut)
        if .9 * before < volume() < before - 1e-6:
            return
        ob.data = whole.copy()
    raise RuntimeError("ouverture impossible à creuser")


def sweep(b, name, rings, mat, color, angle=35):
    """Peau tendue entre des contours fermés de même taille, bouts bouchés."""
    n = len(rings[0])
    verts = [(x, y - b.RIDE, z) for r in rings for x, y, z in r]
    faces = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rings) - 1) for i in range(n)]
    faces += [tuple(range(n)), tuple(range(len(verts) - n, len(verts)))]
    ob = b.to_object(name, verts, faces, mat)
    ob["color"] = color
    b.shade(ob, angle)
    return ob


def lining(b, face, x, y, w, h, deep):
    """Fond noir d'une ouverture : il cache les parois, qui garderaient la couleur de la caisse. face(x, y) : z de la tôle."""
    side = 1 if face(x, y) > 0 else -1
    rings = []
    for q in np.linspace(x - w - .003, x + w + .003, 13):
        z = [face(q, v) for v in (y - h, y + h)]
        back = min(z) - deep - .05 if side > 0 else max(z) + deep + .05
        rings.append([(q, y - h - .003, back), (q, y - h - .003, z[0] - side * deep), (q, y + h + .003, z[1] - side * deep), (q, y + h + .003, back)])
    sweep(b, "fond", rings, b.PLASTIC, (.012, .012, .014))


def slat(b, face, y0, y1, half, mat, color):
    """Lame de calandre qui suit l'arrondi du nez."""
    rings = []
    for x in np.linspace(-half, half, 25):
        a, c = face(x, y0), face(x, y1)
        rings.append([(x, y0, a - .034), (x, y0, a - .006), (x, y0 + .004, a), (x, y1 - .004, c), (x, y1, c - .006), (x, y1, c - .034)])
    sweep(b, "lame_calandre", rings, mat, color)


def stick(b, name, p, q, w, h):
    """Baguette de section w x h entre deux points."""
    p, q = np.array(p), np.array(q)
    d = (q - p) / np.linalg.norm(q - p)
    s = np.cross(d, [0, 1, 0])
    s = s / np.linalg.norm(s) * w / 2
    u = np.array([0, h / 2, 0])
    sweep(b, name, [[tuple(e + s + u), tuple(e - s + u), tuple(e - s - u), tuple(e + s - u)] for e in (p, q)], b.PLASTIC, b.DARK)


def rib(b, s, line, profile, rise=.14, fall=.40):
    """Nervure de capot le long de `line` [(x, z)] ; profile : (écart en x, hauteur) ; elle naît et s'efface en douceur."""
    line = np.array(line, float)
    rings = []
    for t in np.linspace(0, 1, 26):
        x, z = (np.interp(t, np.linspace(0, 1, len(line)), line[:, k]) for k in (0, 1))
        tall = float(b.smooth(0, rise, t)) * (1 - float(b.smooth(1 - fall, 1, t)))
        top = [(s * (x + d), above(b, s * (x + d), z) + (h * tall - .0012 * (1 - tall) if h > 0 else h), z) for d, h in profile]
        rings.append(top + [(q[0], q[1] - .011, z) for q in (top[-1], top[0])])
    sweep(b, "nervure", rings, b.PAINT, (1, 1, 1), 40)


def rounded(b, name, s, keys, power, mat, color):
    """Volume arrondi le long de x : (x, milieu y, milieu z, demi-hauteur, demi-profondeur) ; s : côté."""
    rings = []
    for x, cy, cz, hy, hz in keys:
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        rings.append([(s * x, cy + hy * np.sign(np.sin(q)) * abs(np.sin(q)) ** power, cz + hz * np.sign(np.cos(q)) * abs(np.cos(q)) ** power) for q in a])
    sweep(b, name, rings, mat, color, 50)


def above(b, x, z):
    """Hauteur de la tôle ou de la vitre vue du dessus."""
    hits = [b.bpy.data.objects[n].ray_cast(b.to_bl((x, 2, z)), (0, 0, -1)) for n in ("caisse", "habitacle")]
    return max(h[1][2] for h in hits if h[0]) + b.RIDE


def inside(p, poly):
    """Point dans un polygone, en comptant les bords franchis."""
    x, y = p
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit
