"""Nissan Skyline GT-R (BNR32), 1989-1994 : carrosserie modélisée sur mesure, sans les profils de build_cars."""
import numpy as np

# --- formes relevées sur la voiture : (x, y) du bas de caisse à l'axe du toit, par section z
KEEL = [  # bas, bas saillant, joint de jupe, bas de porte, pli bas, flanc, flanc haut, pli haut, épaule, arête, axe
    (2.18, [(.70, .175), (.775, .190), (.782, .262), (.782, .285), (.800, .420), (.815, .530), (.812, .600), (.795, .640), (.750, .675), (.655, .700), (0, .724)]),
    (1.90, [(.76, .180), (.800, .195), (.808, .262), (.808, .285), (.825, .420), (.845, .530), (.845, .610), (.826, .678), (.775, .722), (.660, .748), (0, .800)]),
    (1.60, [(.80, .190), (.828, .205), (.836, .270), (.842, .300), (.862, .450), (.872, .560), (.867, .645), (.842, .712), (.782, .762), (.665, .788), (0, .850)]),
    (1.30, [(.79, .215), (.815, .240), (.822, .320), (.832, .345), (.868, .480), (.880, .595), (.873, .690), (.843, .765), (.782, .812), (.670, .834), (0, .897)]),
    (0.95, [(.79, .228), (.815, .262), (.812, .320), (.800, .336), (.842, .490), (.855, .585), (.849, .700), (.822, .810), (.770, .860), (.676, .878), (0, .942)]),
    (0.65, [(.775, .242), (.805, .275), (.800, .326), (.770, .336), (.830, .492), (.842, .570), (.832, .700), (.808, .822), (.762, .890), (.690, .906), (0, .950)]),
    (0.00, [(.77, .250), (.800, .282), (.795, .334), (.760, .345), (.822, .494), (.833, .570), (.822, .700), (.800, .824), (.752, .898), (.700, .914), (0, .940)]),
    (-.50, [(.77, .252), (.800, .284), (.795, .336), (.758, .347), (.824, .495), (.836, .570), (.824, .700), (.803, .828), (.748, .905), (.695, .920), (0, .950)]),
    (-.95, [(.775, .255), (.805, .290), (.805, .342), (.795, .360), (.850, .495), (.864, .600), (.852, .720), (.816, .830), (.746, .912), (.688, .930), (0, .960)]),
    (-1.3, [(.80, .320), (.830, .335), (.840, .362), (.848, .385), (.874, .500), (.886, .620), (.873, .720), (.816, .832), (.740, .920), (.676, .942), (0, .990)]),
    (-1.65, [(.775, .345), (.825, .362), (.846, .395), (.850, .415), (.868, .500), (.877, .600), (.866, .720), (.816, .838), (.736, .925), (.655, .953), (0, 1.022)]),
    (-1.95, [(.76, .345), (.806, .362), (.834, .403), (.830, .428), (.842, .500), (.850, .590), (.842, .720), (.812, .846), (.732, .918), (.640, .945), (0, .996)]),
    (-2.18, [(.74, .345), (.770, .362), (.782, .403), (.776, .430), (.786, .480), (.792, .570), (.786, .720), (.768, .846), (.708, .905), (.625, .926), (0, .940)]),
]
CREASES = (4, 7, 9)  # arêtes vives du flanc
# Bouts de caisse : z de la tôle dans l'axe selon la hauteur, puis arrondi en plan
NOSE = [(.10, 2.085), (.175, 2.105), (.200, 2.130), (.245, 2.135), (.262, 2.120), (.285, 2.125), (.330, 2.155), (.430, 2.205), (.520, 2.228), (.560, 2.222),
        (.582, 2.200), (.592, 2.172), (.610, 2.160), (.690, 2.142), (.705, 2.135), (.745, 2.105)]
TAIL = [(.30, -2.150), (.345, -2.175), (.365, -2.205), (.400, -2.218), (.425, -2.204), (.470, -2.226), (.560, -2.247), (.620, -2.244), (.645, -2.228), (.660, -2.196),
        (.700, -2.196), (.840, -2.186), (.890, -2.160), (.925, -2.122), (.945, -2.095)]
ROOF = [(.96, .905), (.915, .938), (.58, 1.108), (.235, 1.268), (.13, 1.300), (-.02, 1.324), (-.20, 1.340), (-.42, 1.347), (-.65, 1.343), (-.85, 1.330), (-.975, 1.308),
        (-1.05, 1.280), (-1.32, 1.143), (-1.61, 1.000), (-1.67, .965)]


def plan(x, w, front):
    """Recul de la tôle du nez ou de la poupe en s'éloignant de l'axe."""
    q = min(abs(x) / w, 1) ** 8
    return (.33 * x * x + .165 * (1 - (1 - q) ** .5)) if front else (.10 * x * x + .20 * (1 - (1 - q) ** .5))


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


_net = pchip([-z for z, _ in KEEL], [p for _, p in KEEL])
_nose, _tail = (pchip(*zip(*k)) for k in (NOSE, TAIL))
_roof = pchip([-z for z, _ in ROOF], [y for _, y in ROOF])
Z0, Z1 = -2.18, 2.18


def bend(b, x, y, z):
    """Place un point de section sur la vraie forme du nez et de la poupe."""
    if z > 0:  # l'arrondi en plan part de loin, le relief du pare-chocs reste au bout
        return z + float(b.smooth(1.82, Z1, z)) * (float(_nose(np.clip(y, .10, .745))) - Z1) - float(b.smooth(1.38, Z1, z)) * plan(x, .826, True)
    return z + float(b.smooth(-1.98, Z0, z)) * (float(_tail(np.clip(y, .30, .945))) - Z0) + float(b.smooth(-1.45, Z0, z)) * plan(x, .822, False)


def section(z, counts=(6, 5, 5, 9, 8, 16, 9, 12, 8, 14)):
    """Demi-section lissée entre les arêtes vives ; counts : points par intervalle, l'axe bas en premier."""
    p = _net(-z)
    out = [(x, p[0][1]) for x in np.linspace(0, p[0][0], 14)[:-1]]
    cuts = [0, *CREASES, len(p) - 1]
    for a, b_ in zip(cuts, cuts[1:]):
        q = p[a:b_ + 1]
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        f = pchip(t, q)
        if b_ == len(p) - 1:  # capot et malle : bombé régulier jusqu'à l'axe
            for k in np.linspace(1, 0, 14):
                out.append((q[0][0] * k, q[1][1] + (q[0][1] - q[1][1]) * k ** 2.2))
            continue
        for i in range(b_ - a):
            for s in np.linspace(t[i], t[i + 1], counts[a + i + 1] + 1)[:-1]:
                out.append(tuple(f(s)))
    return np.array(out)


def body(b):
    """Caisse : sections tendues entre les arêtes, bouts fermés par un carreau de Coons."""
    zs = np.r_[np.linspace(Z0, -1.75, 26), np.linspace(-1.75, 1.75, 100)[1:-1], np.linspace(1.75, Z1, 26)]
    halves = [section(z) for z in zs]
    n = len(halves[0])
    verts, faces = [], []
    put = lambda x, y, z: verts.append((x, y - b.RIDE, bend(b, x, y, z)))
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
        u = np.linspace(0, 1, len(low))[:, None, None]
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
            b.bpy.ops.mesh.primitive_cylinder_add(vertices=80, radius=.372, depth=.42, location=b.to_bl((s * .80, b.WHEEL_R - b.RIDE + .008, wz)), rotation=(0, np.pi / 2, 0))
            cut = b.bpy.context.object
            b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
            b.bpy.data.objects.remove(cut)
            b.outward(ob)
    b.shade(ob, 24)


def greenhouse(b):
    """Habitacle : montants inclinés, pare-brise et lunette galbés en plan."""
    verts, faces, rings = [], [], []
    for z in np.linspace(ROOF[-1][0], ROOF[0][0], 130):
        top, yb = float(_roof(-z)), .885
        top = max(top, yb + .006)
        tuck = .050 * float(b.smooth(-.75, -1.45, z)) + .012 * float(b.smooth(.45, .95, z))
        wall = lambda y: .722 - .470 * (y - .905) - .10 * max(y - 1.20, 0) + .016 * np.sin(np.pi * np.clip((y - .905) / .40, 0, 1)) - tuck
        r = min(.060, (top - yb) * .45)
        crown = .040 * min(1, (top - yb) / .25)
        half = [(wall(y), y) for y in np.linspace(yb, top - .86 * r - crown, 22)]
        xc, yc = half[-1]
        for a in np.linspace(0, np.pi / 2, 9)[1:]:
            half.append((xc - r * 1.25 * (1 - np.cos(a)), yc + r * .86 * np.sin(a)))
        xe, ye = half[-1]
        half += [(xe * x, ye + (top - ye) * (1 - x ** 2.2)) for x in np.linspace(1, 0, 15)[1:]]
        ring = half + [(-x, y) for x, y in half[-2::-1]]
        rings.append(len(verts))
        for x, y in ring:
            w = min(abs(x) / .66, 1.15) ** 2
            verts.append((x, y - b.RIDE, z - .195 * w * float(b.smooth(.02, .62, z)) + .165 * w * float(b.smooth(-.85, -1.50, z))))
    n = len(ring)
    for p, q in zip(rings, rings[1:]):
        faces += [(p + i, p + i + 1, q + i + 1, q + i) for i in range(n - 1)]
    ob = b.to_object("habitacle", verts, faces, b.BODY)
    ob["tex"] = b.CARTEX
    b.shade(ob, 40)


# --- dessin : contours relevés, côté gauche, en (x, y, z)
PHARE = [(.329, .684, 2.108), (.389, .691, 2.091), (.506, .699, 2.052), (.623, .697, 2.002), (.677, .693, 1.971), (.709, .689, 1.946), (.736, .683, 1.917),
         (.758, .673, 1.898), (.774, .662, 1.874), (.787, .650, 1.861), (.799, .637, 1.846), (.806, .620, 1.839), (.812, .603, 1.831), (.799, .601, 1.860),
         (.784, .597, 1.886), (.760, .597, 1.923), (.731, .594, 1.956), (.693, .595, 1.989), (.650, .594, 2.017), (.530, .591, 2.080), (.408, .590, 2.122),
         (.309, .589, 2.149), (.311, .634, 2.121)]
AMBRE = PHARE[4:19] + [(.652, .617, 2.003), (.658, .641, 1.994), (.668, .667, 1.983)]
VITRAGE = [(.64, .894), (.612, .908), (.480, 1.002), (.311, 1.124), (.137, 1.227), (.068, 1.252), (-.074, 1.268), (-.288, 1.279), (-.501, 1.280), (-.677, 1.274),
           (-.716, 1.265), (-.749, 1.239), (-.899, 1.090), (-1.053, .936), (-1.032, .925), (-.809, .922), (-.544, .920), (.243, .901)]
VITRE = [(.562, .905), (.405, 1.008), (.268, 1.103), (.132, 1.187), (.063, 1.212), (-.078, 1.234), (-.291, 1.249), (-.433, 1.252), (-.539, .936), (.249, .914)]
CUSTODE = [(-.490, 1.250), (-.693, 1.244), (-.731, 1.216), (-.975, .964), (-.607, .942), (-.585, .974)]
PARE_BRISE = [(.965, 0), (.955, .20), (.879, .398), (.716, .706), (.403, .647), (.222, .594), (.113, .562), (.117, .525), (.200, .268), (.225, 0)]
LUNETTE = [(-1.690, 0), (-1.680, .143), (-1.594, .459), (-1.495, .618), (-1.425, .652), (-1.267, .603), (-1.030, .528), (-.969, .497), (-.963, .461), (-1.006, .268), (-1.028, 0)]
PORTE = [(.651, .887), (.673, .825), (.706, .773), (.707, .668), (.702, .493), (.690, .405), (.664, .329), (.605, .327), (.053, .335), (-.491, .340), (-.531, .389),
         (-.579, .472), (-.583, .650), (-.577, .818), (-.558, .896), (-.544, .920)]
CAPOT = [(1.960, .663), (1.825, .651), (1.687, .645), (1.394, .630), (1.101, .632), (.919, .653), (.740, .691)]
PANNEAU = [(.764, .661), (.764, .695), (.761, .725), (.751, .760), (.738, .797), (.726, .815), (.713, .834), (.665, .839), (.615, .841), (.540, .842), (.460, .841), (.421, .837),
           (.385, .832), (.360, .815), (.338, .797), (.328, .773), (.319, .750), (.325, .728), (.331, .707), (.351, .692), (.372, .677), (.432, .669), (.500, .666), (.602, .664)]
FEUX = [(.636, .753), (.417, .757)]
BOUCHE = (0, .363, .345, .0745)  # milieu x, milieu y, demi-largeur, demi-hauteur
FENTES = [(.575, .390, .098, .019), (.582, .337, .088, .019), (.510, .230, .112, .017)]
SILVER, RED, WHITE = (190, 193, 198), (205, 54, 50), (208, 210, 214)


def front_z(x, y):
    return float(_nose(np.clip(y, .10, .745))) - plan(x, .826, True)


def rear_z(x, y):
    return float(_tail(np.clip(y, .30, .945))) + plan(x, .822, False)


def hollow(b, ob, x, y, w, h, floor):
    """Creuse une ouverture rectangulaire jusqu'à z = floor ; la découpe exacte échoue parfois : on décale à peine."""
    volume = lambda: sum(q.area * q.normal.dot(q.center) for q in ob.data.polygons)
    whole, before = ob.data.copy(), volume()
    for nudge in (0, .0011, -.0017, .0029, -.0037):
        cut = b.rbox("creux", (x + nudge, y + nudge, floor + .25), (2 * w, 2 * h, .5), b.PLASTIC, b.DARK, 0)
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


def slat(b, y0, y1, half):
    """Lame de calandre qui suit l'arrondi du nez."""
    rings = []
    for x in np.linspace(-half, half, 25):
        a, c = front_z(x, y0), front_z(x, y1)
        rings.append([(x, y0, a - .034), (x, y0, a - .006), (x, y0 + .004, a), (x, y1 - .004, c), (x, y1, c - .006), (x, y1, c - .034)])
    sweep(b, "lame_calandre", rings, b.PAINT, (1, 1, 1))


def lining(b, x, y, w, h, deep):
    """Fond noir d'une ouverture : il cache les parois, qui garderaient la couleur de la caisse."""
    rings = []
    for q in np.linspace(x - w - .003, x + w + .003, 13):
        z = [front_z(q, v) for v in (y - h, y + h)]
        rings.append([(q, y - h - .003, min(z) - deep - .05), (q, y - h - .003, z[0] - deep), (q, y + h + .003, z[1] - deep), (q, y + h + .003, min(z) - deep - .05)])
    sweep(b, "fond", rings, b.PLASTIC, (.012, .012, .014))


def mirror(b, s):
    """Rétroviseur arrondi et son pied, qui prolongent la ligne de la porte."""
    def skin(name, keys, power):
        ring = []
        for x, cy, cz, hy, hz in keys:
            a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
            ring.append([(s * x, cy + hy * np.sign(np.sin(q)) * abs(np.sin(q)) ** power, cz + hz * np.sign(np.cos(q)) * abs(np.cos(q)) ** power) for q in a])
        sweep(b, name, ring, b.PAINT, (1, 1, 1), 50)
    skin("retro", [(.923, .984, .306, .022, .020), (.919, .983, .309, .036, .034), (.908, .982, .315, .046, .046), (.880, .981, .328, .051, .053), (.840, .980, .348, .053, .056),
                   (.800, .978, .368, .051, .054), (.778, .975, .380, .045, .047), (.766, .972, .387, .034, .035), (.761, .971, .390, .018, .018)], .62)
    skin("retro_pied", [(.812, .944, .378, .020, .030), (.790, .938, .400, .021, .042), (.760, .927, .440, .022, .058), (.700, .910, .490, .026, .080)], .7)
    glass = [[(s * x, .980 - h, z + .003), (s * x, .980 + h, z + .003), (s * x, .980 + h, z - .004), (s * x, .980 - h, z - .004)]
             for x, h, z in ((.790, .032, .3185), (.798, .039, .3145), (.895, .037, .2685), (.903, .030, .2645))]
    sweep(b, "retro_glace", glass, b.CHROME, (.70, .75, .80))


def stick(b, name, p, q, w, h):
    """Baguette de section w x h entre deux points."""
    p, q = np.array(p), np.array(q)
    d = (q - p) / np.linalg.norm(q - p)
    s = np.cross(d, [0, 1, 0])
    s = s / np.linalg.norm(s) * w / 2
    u = np.array([0, h / 2, 0])
    sweep(b, name, [[tuple(e + s + u), tuple(e - s + u), tuple(e - s - u), tuple(e + s - u)] for e in (p, q)], b.PLASTIC, b.DARK)


def wing(b):
    """Aileron d'une pièce : les flancs montent du coffre et se fondent dans la lame."""
    half = [(.634, .928, -1.800, -2.062), (.627, .965, -1.842, -2.082), (.616, 1.002, -1.884, -2.104), (.600, 1.034, -1.912, -2.124), (.577, 1.055, -1.928, -2.138),
            (.545, 1.066, -1.935, -2.146), (.500, 1.070, -1.938, -2.152), (.300, 1.073, -1.938, -2.162), (.0, 1.075, -1.938, -2.166)]
    half = pchip(np.arange(9), half)(np.linspace(0, 8, 49))
    path = np.r_[half, (half * [-1, 1, 1, 1])[-2::-1]]
    xy = path[:, :2]
    tan = np.gradient(xy, axis=0)
    nor = np.c_[tan[:, 1], -tan[:, 0]] / np.linalg.norm(tan, axis=1)[:, None]  # vers l'extérieur
    rings = []
    for (x, y, lead, trail), (nx, ny) in zip(path, nor):
        flat = abs(ny) ** 2
        ring = []
        for s, o in ((0, 0), (.04, .011), (.15, .018), (.45, .021), (.75, .021 + .004 * flat), (.93, .021 + .014 * flat), (1, .018 + .014 * flat),
                     (1, -.012), (.80, -.016), (.45, -.018), (.15, -.015), (.04, -.009)):
            ring.append((x + nx * o, y + ny * o, lead + (trail - lead) * s))
        rings.append(ring)
    sweep(b, "aileron", rings, b.PAINT, (1, 1, 1))
    for s in (1, -1):
        b.rbox("aileron_pied", (s * .535, .995, -2.000), (.034, .150, .130), b.PAINT, (1, 1, 1), .008, lambda x, y, z: (x, y, z - .30 * y))


def round_light(b, x, y, r=.066):
    """Feu rond : bague et verre bombé, couchés sur la tôle."""
    from mathutils import Matrix, Vector
    e = .004
    yaw = np.arctan2(rear_z(x + e, y) - rear_z(x - e, y), 2 * e)
    parts = [("feu_bague", [(r + .009, .030), (r + .009, -.003), (r + .006, -.006), (r, -.002), (r, .012)], b.METAL, (.50, .51, .53)),
             ("feu_anneau", [(r, .006), (r * .93, -.003), (r * .62, -.009), (r * .56, -.007)], b.BRAKE, (.55, .015, .02)),
             ("feu_coeur", [(r * .56, -.007), (r * .50, -.011), (r * .2, -.013), (0, -.0135)], b.BRAKE, (.30, .006, .012))]
    for name, prof, mat, color in parts:
        ob = b.lathe(name, prof, (0, b.RIDE, 0), "z", mat, color, 44, 50)
        ob.data.transform(Matrix.Translation(Vector(b.to_bl((x, y - b.RIDE, rear_z(x, y))))) @ Matrix.Rotation(-yaw, 4, "Z"))
        ob.data.update()


def details(b, c):
    skin, glass = b.bpy.data.objects["caisse"], b.bpy.data.objects["habitacle"]

    def above(x, z):
        """Hauteur de la tôle ou de la vitre vue du dessus."""
        hits = [ob.ray_cast(b.to_bl((x, 2, z)), (0, 0, -1)) for ob in (skin, glass)]
        return max(h[1][2] for h in hits if h[0]) + b.RIDE

    hollow(b, skin, *BOUCHE, 2.085)
    hollow(b, skin, 0, .6525, .300, .0455, 2.085)  # calandre
    for x, y, w, h in FENTES:
        for s in (1, -1):
            hollow(b, skin, s * x, y, w, h, 1.955)
    b.shade(skin, 24)
    lining(b, *BOUCHE, .050)
    lining(b, 0, .6525, .300, .0455, .026)
    for x, y, w, h in FENTES:
        for s in (1, -1):
            lining(b, s * x, y, w, h, .022)
    slat(b, .671, .691, .302)
    slat(b, .637, .659, .302)
    plate = b.rbox("plaque", (0, .412, 2.226), (.52, .110, .010), b.BODY, (1, 1, 1), .002)
    plate["tex"] = b.CARTEX

    for s in (1, -1):
        mirror(b, s)
        b.rbox("poignee", (s * .8055, .812, -.414), (.014, .046, .150), b.PAINT, (1, 1, 1), .006)
        b.rbox("gicleur", (s * .255, above(s * .255, 1.06) + .003, 1.06), (.022, .008, .014), b.PLASTIC, b.DARK, .002)
        b.rbox("crochet", (s * .485, .440, rear_z(.485, .44) - .012), (.012, .052, .044), b.PLASTIC, b.DARK, .004)
        for x, y in FEUX:
            round_light(b, s * x, y)
    # Essuie-glaces posés au bas du pare-brise et de la lunette
    for p, q in (((.10, .905), (.56, .770)), ((-.44, .825), (.02, .900)), ((0, -1.600), (-.470, -1.500))):
        (x0, z0), (x1, z1) = p, q
        stick(b, "essuie_glace", (x0, above(x0, z0) + .010, z0), (x1, above(x1, z1) + .012, z1), .016, .012)
    b.rbox("essuie_glace_ar", (0, above(0, -1.625) + .012, -1.625), (.040, .035, .050), b.PLASTIC, b.DARK, .008)

    b.lathe("echappement", [(.026, .16), (.036, .16), (.036, -.050), (.031, -.052), (.029, -.040), (.027, .10)], (.490, .325, -2.180), "z", b.CHROME, (.75, .75, .77), 36)
    b.lathe("echappement_fond", [(.028, .02), (0, .02)], (.490, .325, -2.180), "z", b.PLASTIC, (.01, .01, .012), 30)
    b.rbox("diffuseur", (-.08, .318, -2.020), (.98, .060, .250), b.PLASTIC, b.DARK, .010)
    wing(b)


def paint(t, v, c):
    f, r, top = v["front"], v["rear"], v["top"]
    sides = v["left"], v["right"]
    both = lambda q: (q, t.mirror(q))
    whole = lambda half: half + [(z, -x) for z, x in half[::-1]]
    JOINT, EDGE = (216, 212, 207), (30, 30, 34)  # le vernis assombrit les gris : clair ici, joint gris foncé sur la peinture

    def seam(view, pts, w=.005, close=False):
        view.line(pts, w, JOINT, close=close)

    def block(x, y, w, h, grow=.004):
        f.poly([(x - w - grow, y - h - grow), (x + w + grow, y - h - grow), (x + w + grow, y + h + grow), (x - w - grow, y + h + grow)], t.BLACK, t.MATTE)

    # Vitres
    for half in (PARE_BRISE, LUNETTE):
        q = whole(half)
        top.poly(q, t.BLACK, t.MATTE)
        mid = np.mean([z for z, _ in half])
        top.poly([(mid + (z - mid) * .90, x * .945) for z, x in q], (22, 28, 32), t.GLASS)
    for k in np.linspace(.15, .85, 9):  # dégivrage
        z = -1.655 + .60 * k
        top.line([(z + .10 * (x / .6) ** 2, x * (.60 - .13 * k) / .6) for x in np.linspace(-.6, .6, 9)], .002, (60, 45, 35), t.GLASS)
    for s in sides:
        s.poly(VITRAGE, t.BLACK, t.MATTE)
        s.poly(VITRE, (22, 28, 32), t.GLASS)
        s.poly(CUSTODE, (22, 28, 32), t.GLASS)
        # Joints de tôle
        seam(s, PORTE)
        seam(s, [(1.86, .606), (1.64, .606), (1.50, .606)])
        seam(s, [(-.583, .828), (-1.157, .831), (-1.645, .840), (-2.10, .844)], .003)
        seam(s, [(.95, .285), (.661, .322), (.053, .330), (-.511, .334), (-.95, .342)], .003)
        seam(s, [(-2.085, .669), (-2.060, .667), (-2.032, .559), (-2.012, .417), (-1.997, .335)])
        seam(s, [(2.10, .262), (1.95, .264), (1.64, .262)], .003)
        s.poly([(-.335, .785), (-.335, .838), (-.493, .838), (-.493, .785)], (120, 120, 126), t.PAINT)  # creux de la poignée
        s.poly([(.838, .548), (.872, .548), (.874, .586), (.836, .586)], SILVER, t.LAMP)  # écusson GT-R
        s.poly([(.842, .553), (.868, .553), (.869, .568), (.841, .568)], RED, t.LAMP)
    seam(v["right"], [(-1.600, .650), (-1.597, .773), (-1.764, .773), (-1.768, .650)], .003, close=True)
    for sg in (1, -1):
        seam(top, [(z, sg * x) for z, x in CAPOT])
        seam(top, [(-2.12, sg * .617), (-2.014, sg * .620), (-1.755, sg * .650), (-1.519, sg * .645)])

    # Optiques : réflecteurs à facettes, projecteur sombre, clignotant ambre qui tourne sur l'aile
    rng = np.random.default_rng(32)
    for m in both([(x, y) for x, y, _ in PHARE]):
        sg = np.sign(m[0][0])
        f.poly(m, (150, 157, 164), t.LAMP)
        for x in np.arange(.318, .668, .0115):  # facettes étroites et serrées, comme un réflecteur moulé
            for y in np.arange(.592, .696, .0125):
                g = int(np.clip(rng.normal(158 + 45 * np.sin(x * 60) * np.cos(y * 70), 26), 70, 212))
                a, e = rng.uniform(-.003, .003, 2)
                cell = [(x + a, y), (x + .012 + e, y + a), (x + .012, y + .013), (x - e, y + .012)]
                if all(inside(q, [(p[0], p[1]) for p in PHARE]) for q in cell):
                    f.poly([(sg * p, q) for p, q in cell], (g, min(g + 4, 214), min(g + 8, 215)), t.LAMP)
        f.disc(sg * .523, .648, .047, (205, 210, 214), t.LAMP)
        f.disc(sg * .523, .648, .041, (34, 37, 41), t.LAMP)
        f.disc(sg * .523, .652, .026, (70, 76, 84), t.LAMP)
        f.disc(sg * .516, .659, .009, (170, 178, 188), t.LAMP)
    amber = [(236, 146, 12), (250, 178, 22), (205, 118, 8), (255, 200, 40)]
    for sg in (1, -1):
        for view, at in ((f, lambda p: (sg * p[0], p[1])), (v["left" if sg > 0 else "right"], lambda p: (p[2], p[1]))):
            q = [at(p) for p in AMBRE]
            if view is not f:  # la vitre remonte un peu plus loin sous le bord noir
                view.poly(t.grow(q, .006), t.BLACK, t.MATTE)
            view.poly(q, amber[0], t.LAMP)
            mid = np.mean(q, 0)
            for k in range(len(q)):
                a, e = np.array(q[k]), np.array(q[(k + 1) % len(q)])
                if k % 2:
                    view.poly([tuple(mid), tuple(mid + (a - mid) * .86), tuple(mid + (e - mid) * .86)], amber[1 + k // 2 % 3], t.LAMP)
            view.line([at(p) for p in PHARE], .006, EDGE, close=True)
        f.line([(sg * .650, .594), (sg * .658, .641), (sg * .677, .693)], .005, t.BLACK, t.MATTE)

    # Calandre, prises d'air et plaque avant
    block(0, .6525, .300, .0455)
    block(*BOUCHE)
    for x, y, w, h in FENTES:
        block(x, y, w, h)
        block(-x, y, w, h)
    for y in np.arange(.300, .436, .013):  # grillage
        f.line([(-.33, y), (.33, y)], .0025, (40, 41, 45), t.MATTE)
    f.line([(-.80, .262), (.80, .262)], .004, JOINT)
    t.plate(f, 0, .412)
    f.disc(0, .722, .013, SILVER, t.LAMP)
    top.disc(2.095, 0, .013, SILVER, t.LAMP)

    # Face arrière
    for q in both(PANNEAU):
        r.line(q, .007, EDGE, close=True)
    seam(r, [(-.320, .757), (.320, .757)])
    for s in (1, -1):
        seam(r, [(s * .617, .841), (s * .616, .895), (s * .618, .935)])
        r.poly([(s * .503, .716), (s * .546, .716), (s * .546, .790), (s * .503, .790)], (120, 124, 128), t.LAMP)  # feu de recul
        for k in range(8):
            g = int(rng.choice([150, 185, 205]))
            x, y = .507 + .019 * (k % 2), .720 + .017 * (k // 2)
            r.poly([(s * x, y), (s * (x + .016), y), (s * (x + .016), y + .014), (s * x, y + .014)], (g, g, g), t.LAMP)
        r.disc(s * .485, .440, .019, t.BLACK, t.MATTE)
    r.poly([(-.266, .564), (.266, .564), (.256, .462), (.243, .449), (-.243, .449), (-.256, .462)], t.BLACK, t.MATTE)
    for s in (1, -1):
        r.poly([(s * .172, .556), (s * .256, .556), (s * .246, .466), (s * .236, .458), (s * .172, .458)], (168, 173, 178), t.LAMP)
        for k in range(6):
            g = int(rng.choice([130, 190, 212]))
            x, y = .178 + .022 * (k % 3), .470 + .040 * (k // 3)
            r.poly([(s * x, y), (s * (x + .020), y + .004), (s * (x + .018), y + .036), (s * x, y + .034)], (g, g, g), t.LAMP)
    r.poly([(-.163, .462), (.163, .462), (.163, .552), (-.163, .552)], (236, 236, 230), t.LAMP)
    for s in (1, -1):
        r.poly([(s * .163, .462), (s * .140, .462), (s * .140, .552), (s * .163, .552)], (20, 60, 160), t.LAMP)
    r.text(0, .507, "MB-058-FR", .052, (15, 15, 15), name="arialbd.ttf")
    r.poly([(.408, .30), (.572, .30), (.560, .358), (.530, .378), (.450, .378), (.420, .358)], t.BLACK, t.MATTE)  # échancrure du pot
    r.disc(0, .842, .014, (30, 30, 33), t.LAMP)
    r.disc(0, .842, .008, (200, 203, 208), t.LAMP)
    r.text(.535, .874, "NISSAN", .034, (214, 215, 215), name="arialbd.ttf")
    r.text(-.264, .812, "GT", .036, (84, 87, 93))
    r.text(-.264, .782, "R", .038, RED)


def inside(p, poly):
    """Point dans un polygone, en comptant les bords franchis."""
    x, y = p
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit


CAR = dict(shape=lambda b: (body(b), greenhouse(b)), details=details, paint=paint, rally=False)
