"""Mazda RX-7 (FD3S), 1991-2002 : carrosserie modélisée sur mesure, sans les profils de build_cars.

src/lamps.rs découpe et anime les phares escamotables (rectangle PHARE)."""
import math

import numpy as np

import interior as I
import rx7_interieur as X
from car_shape import Shell, along, band, coons, lift, pchip, skin, sweep
from cars.skyline_r32 import inset

# --- formes relevées sur la voiture : (x, y) du bas de caisse à l'axe du toit, par section z
KEEL = [  # bas, bas saillant, ressaut, bas de porte, flanc bas, flanc, plus grande largeur, arête douce, épaule, bord du capot, axe
    (2.212, [(.68, .172), (.760, .172), (.775, .190), (.785, .215), (.822, .300), (.852, .380), (.857, .450), (.846, .532), (.805, .584), (.690, .609), (0, .625)]),
    (2.05, [(.69, .172), (.775, .172), (.788, .190), (.797, .215), (.828, .300), (.855, .380), (.860, .450), (.853, .545), (.816, .613), (.690, .668), (0, .712)]),
    (1.90, [(.70, .172), (.800, .172), (.810, .190), (.818, .215), (.842, .300), (.860, .380), (.863, .450), (.858, .556), (.826, .632), (.690, .701), (0, .736)]),
    (1.70, [(.73, .172), (.846, .174), (.852, .195), (.856, .220), (.864, .300), (.868, .380), (.870, .460), (.863, .590), (.830, .676), (.695, .742), (0, .768)]),
    (1.50, [(.77, .250), (.845, .260), (.850, .300), (.856, .330), (.870, .400), (.876, .480), (.877, .560), (.868, .640), (.830, .725), (.706, .777), (0, .797)]),
    (1.30, [(.77, .250), (.850, .260), (.858, .300), (.865, .330), (.879, .400), (.886, .480), (.888, .560), (.881, .660), (.842, .748), (.720, .796), (0, .812)]),
    (1.10, [(.77, .220), (.842, .225), (.850, .260), (.855, .290), (.876, .380), (.888, .480), (.891, .570), (.882, .667), (.840, .756), (.732, .802), (0, .824)]),
    (0.88, [(.76, .180), (.850, .183), (.854, .202), (.856, .225), (.870, .340), (.882, .460), (.890, .580), (.879, .675), (.838, .762), (.738, .809), (0, .833)]),
    (0.50, [(.76, .180), (.850, .180), (.853, .200), (.854, .225), (.854, .330), (.864, .460), (.880, .595), (.868, .688), (.828, .768), (.745, .815), (0, .835)]),
    (0.00, [(.76, .178), (.850, .178), (.853, .200), (.854, .225), (.853, .330), (.860, .460), (.872, .605), (.858, .700), (.812, .782), (.742, .823), (0, .800)]),
    (-.50, [(.76, .178), (.850, .178), (.853, .200), (.854, .225), (.856, .330), (.863, .460), (.873, .605), (.859, .710), (.812, .795), (.742, .840), (0, .800)]),
    (-.90, [(.76, .180), (.850, .180), (.854, .200), (.857, .225), (.868, .335), (.876, .460), (.880, .600), (.864, .718), (.815, .806), (.738, .858), (0, .820)]),
    (-1.1, [(.77, .220), (.840, .225), (.850, .260), (.855, .290), (.874, .380), (.884, .480), (.883, .580), (.864, .705), (.812, .806), (.726, .872), (0, .842)]),
    (-1.3, [(.77, .260), (.845, .262), (.852, .285), (.858, .310), (.874, .390), (.882, .480), (.880, .580), (.858, .706), (.803, .806), (.712, .880), (0, .866)]),
    (-1.495, [(.77, .260), (.840, .262), (.848, .285), (.853, .310), (.868, .390), (.877, .470), (.875, .570), (.853, .700), (.797, .800), (.702, .879), (0, .882)]),
    (-1.658, [(.70, .185), (.775, .188), (.786, .212), (.800, .245), (.840, .330), (.857, .430), (.863, .550), (.846, .690), (.786, .798), (.688, .872), (0, .890)]),
    (-1.810, [(.66, .215), (.742, .218), (.754, .240), (.770, .268), (.816, .340), (.838, .435), (.846, .535), (.829, .680), (.772, .794), (.675, .860), (0, .886)]),
    (-1.962, [(.65, .262), (.725, .265), (.740, .283), (.757, .305), (.806, .370), (.829, .445), (.838, .525), (.824, .672), (.768, .788), (.668, .850), (0, .872)]),
    (-2.213, [(.64, .300), (.712, .303), (.728, .318), (.745, .335), (.792, .385), (.820, .445), (.830, .510), (.818, .655), (.766, .776), (.665, .832), (0, .850)]),
]
CREASES = (3, 9)
# Bouts de caisse : z de la tôle dans l'axe selon la hauteur, puis arrondi en plan
NOSE = [(.15, 2.120), (.172, 2.142), (.205, 2.152), (.245, 2.160), (.310, 2.192), (.367, 2.210), (.430, 2.208), (.490, 2.184), (.543, 2.138), (.577, 2.092), (.617, 2.030), (.657, 1.965)]
TAIL = [(.27, -2.085), (.300, -2.103), (.345, -2.148), (.400, -2.187), (.460, -2.208), (.526, -2.213), (.561, -2.208), (.588, -2.180), (.612, -2.136), (.632, -2.114),
        (.700, -2.110), (.790, -2.113), (.835, -2.120), (.850, -2.108)]

# --- habitacle : lignes du côté gauche en (x, y, z), triangulées sur neuf images
MONTANT = [(.703, .824, .478), (.682, .871, .409), (.661, .918, .342), (.640, .964, .274), (.619, 1.011, .208), (.598, 1.058, .142), (.576, 1.104, .073), (.551, 1.147, .001), (.521, 1.186, -.073)]
PORTE_HAUT = [(.722, .815, .432), (.693, .875, .336), (.667, .928, .256), (.641, .981, .178), (.615, 1.034, .100), (.590, 1.080, .022), (.571, 1.118, -.058), (.556, 1.147, -.130)]
GOUTTIERE = [(.556, 1.147, -.130), (.545, 1.173, -.215), (.539, 1.192, -.330), (.541, 1.200, -.450), (.547, 1.202, -.560), (.553, 1.199, -.680), (.553, 1.187, -.810), (.538, 1.160, -.972)]
BORD = [(.538, 1.160, -.972), (.572, 1.098, -1.030), (.605, 1.026, -1.105), (.630, .960, -1.185), (.643, .912, -1.272), (.641, .888, -1.365), (.625, .878, -1.450), (.592, .875, -1.536),
        (.540, .876, -1.607), (.464, .880, -1.673), (.370, .884, -1.735), (.250, .889, -1.785), (.120, .892, -1.810), (.010, .893, -1.816)]  # bord de la bulle, refermé dans l'axe
CEINTURE = [(.722, .815, .432), (.722, .822, .200), (.724, .828, .000), (.726, .838, -.300), (.724, .850, -.600), (.718, .862, -.900), (.702, .870, -1.150), (.672, .874, -1.300), (.660, .874, -1.420)]
RAIL = [(.521, 1.186, -.073), (.490, 1.213, -.170), (.470, 1.228, -.300), (.462, 1.235, -.450), (.464, 1.236, -.600), (.468, 1.229, -.780), (.455, 1.1966, -.955)]  # arrondi du toit
PB_BAS = [(0, .838, .790), (.150, .838, .778), (.295, .837, .752), (.430, .834, .710), (.540, .831, .652), (.640, .827, .580), (.690, .825, .515), (.703, .824, .478)]
PB_HAUT = [(0, 1.228, -.020), (.170, 1.226, -.027), (.290, 1.222, -.039), (.380, 1.216, -.052), (.460, 1.204, -.064), (.521, 1.186, -.073)]
LU_HAUT = [(0, 1.241, -.938), (.180, 1.239, -.939), (.300, 1.233, -.943), (.390, 1.2166, -.949), (.455, 1.1966, -.955)]
AXE_PB = [(0, .838, .790), (0, .925, .620), (0, 1.030, .400), (0, 1.135, .180), (0, 1.228, -.020)]
AXE_TOIT = [(0, 1.228, -.020), (0, 1.253, -.150), (0, 1.268, -.310), (0, 1.273, -.470), (0, 1.270, -.640), (0, 1.260, -.800), (0, 1.241, -.938)]
AXE_LU = [(-.938, 1.241), (-1.050, 1.212), (-1.147, 1.181), (-1.300, 1.127), (-1.495, 1.050), (-1.612, .998), (-1.706, .952), (-1.780, .914), (-1.816, .893)]
FENETRE_BAS = [(.392, .817), (.068, .823), (-.256, .834), (-.500, .844), (-.744, .861), (-.815, .874), (-.858, .895), (-.884, .926)]  # contour noir de la vitre de porte, en (z, y)
FENETRE_HAUT = [(.392, .817), (.317, .869), (.240, .922), (.163, .974), (.085, 1.027), (.004, 1.075), (-.082, 1.116), (-.172, 1.148), (-.265, 1.170), (-.359, 1.182), (-.454, 1.187), (-.548, 1.188),
                (-.643, 1.184), (-.690, 1.176), (-.731, 1.158), (-.795, 1.094), (-.843, 1.016), (-.875, .950), (-.884, .926)]

smooth = lambda a, b, q: (lambda k: k * k * (3 - 2 * k))(np.clip((q - a) / (b - a), 0, 1))


def spline(t, v):
    """Courbe à courbure continue (spline cubique naturelle) : pas de marche dans les reflets d'une section à l'autre."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    n, h, k = len(t), np.diff(t), [1] * (v.ndim - 1)
    a, r = np.eye(n), np.zeros_like(v)
    d = np.diff(v, axis=0) / h.reshape(-1, *k)
    for i in range(1, n - 1):
        a[i, i - 1:i + 2] = h[i - 1] / 6, (h[i - 1] + h[i]) / 3, h[i] / 6
        r[i] = d[i] - d[i - 1]
    m = np.linalg.solve(a, r.reshape(n, -1)).reshape(v.shape)

    def f(q):
        i = int(np.clip(np.searchsorted(t, q, "right") - 1, 0, n - 2))
        p, s = t[i + 1] - q, q - t[i]
        return (m[i] * p ** 3 + m[i + 1] * s ** 3) / (6 * h[i]) + (v[i] / h[i] - m[i] * h[i] / 6) * p + (v[i + 1] / h[i] - m[i + 1] * h[i] / 6) * s
    return f


class Caisse(Shell):
    """Caisse de la FD3S : sections reliées par une spline, flanc creusé derrière la roue avant, là où sort l'air du passage de roue."""

    def __init__(self, keel, *a, **k):
        super().__init__(keel, *a, **k)
        ts, pts = [-z for z, _ in keel], np.array([p for _, p in keel], float)
        low, high = pchip(ts, pts), spline(ts, pts)
        self.net = lambda q: np.r_[low(q)[:4], high(q)[4:]]  # bas de caisse droit, flancs et capot en spline

    def narrow(self, z, y):
        mid = .405 - .05 * smooth(.75, .05, z)
        dent = .046 * smooth(.846, .775, z) * smooth(.02, .70, z) ** .8 * (1 - smooth(.045, .115, abs(y - mid)))
        return super().narrow(z, y) - dent / .86


def plan(x, front):
    """Galbe de la face avant ou arrière en plan ; les coins viennent de CORNERS."""
    return .26 * x * x if front else .15 * x * x


CORNERS = ((.34, .86), (lambda y: float(np.interp(y, [.30, .50, .74, .85], [.36, .38, .34, .28])), .83))
SHELL = Caisse(KEEL, CREASES, (6, 5, 5, 6, 8, 8, 8, 8, 9, 9), NOSE, TAIL, ((.15, .657), (.27, .850)), plan, ((1.70, 1.38), (-1.90, -1.45)), arch=.345, corners=CORNERS)
front_z, rear_z = SHELL.front_z, SHELL.rear_z

def taut(b):
    """Retend le capot du haut de l'aile au museau : l'arrondi en plan du nez y laissait une marche."""
    ob, tole = b.bpy.data.objects["caisse"], X.Tole(b)
    top = lambda x, z: float(tole.at("dessus", z, x)[0][1])
    xs, zs, e = np.linspace(0, .85, 35), np.linspace(1.58, 2.06, 97), .02
    want = np.zeros((len(xs), len(zs)))
    for i, x in enumerate(xs):
        z0, z1 = 1.60, float(np.interp(x, [0, .30, .50, .62, .72, .80, .85], [2.04, 2.02, 2.00, 1.97, 1.93, 1.88, 1.82]))
        y0, y1 = top(x, z0), top(x, z1)
        d0, d1 = (top(x, z0 + e) - top(x, z0 - e)) / (2 * e) * (z1 - z0), (y1 - top(x, z1 - e)) / e * (z1 - z0)
        for j, z in enumerate(zs):
            t = (z - z0) / (z1 - z0)
            want[i, j] = (2 * t ** 3 - 3 * t * t + 1) * y0 + (t ** 3 - 2 * t * t + t) * d0 + (3 * t * t - 2 * t ** 3) * y1 + (t ** 3 - t * t) * d1 if 0 < t < 1 else np.nan
    for v in ob.data.vertices:
        x, y, z = b.from_bl(v.co)
        x, y = abs(x), y + b.RIDE
        if zs[0] < z < zs[-1] and x < xs[-1] and y > .45:
            goal = float(np.interp(x, xs, [np.interp(z, zs, r) for r in want]))
            if goal == goal:  # hors du capot : rien à retendre
                v.co.z += (goal - y) * (1 - smooth(.80, .85, x)) * (1 - smooth(.045, .080, goal - y))


def body(b):
    """Caisse, puis passages de roue élargis vers le bas comme sur la voiture."""
    SHELL.body(b)
    taut(b)
    ob = b.bpy.data.objects["caisse"]
    for z in (b.WHEEL_Z, -b.WHEEL_Z):
        for s in (1, -1):
            b.bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=1, depth=.42, location=b.to_bl((s * .80, .270 - b.RIDE, z)), rotation=(0, np.pi / 2, 0))
            cut = b.bpy.context.object
            cut.scale = (.408, .384, 1)
            b.bpy.context.view_layer.update()
            b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
            b.bpy.data.objects.remove(cut)
            b.outward(ob)
    b.shade(ob, 36)


TOP = np.polynomial.Polynomial.fit(*np.array(AXE_LU).T, 5)  # bulle dans l'axe : courbe tendue, sans ondulation


def bubble(cut=0, rows=64, cols=33):
    """Bulle arrière : rangs de l'axe au bord relevé, resserrés vers la pointe ; `cut` : retrait du verre."""
    edge = along(BORD, 400)
    rim = lambda z: [np.interp(-z, -edge[:, 2], edge[:, k]) for k in (0, 1)]
    d = np.gradient(edge[:, [0, 2]], axis=0)
    inner = edge[:, [0, 2]] + cut * np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    inner = inner[(inner[:, 0] > .045) & (inner[:, 1] < -.942 - cut)]
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(inner, axis=0), axis=1))]
    out = []
    for q in np.linspace(0, t[-1], rows):
        x, z = (np.interp(q, t, inner[:, k]) for k in (0, 1))
        xe, ye = rim(z)
        x = np.linspace(0, x, cols)
        ya = float(TOP(min(z, -.938)))
        out.append(np.stack([x, ye + max(ya - ye, 0) * (1 - (x / max(xe, .002)) ** (2.5 + 1.5 * smooth(-1.30, -.942, z))), np.full(cols, z)], 1))
    return np.array(out)


def cabin(b):
    """Habitacle tendu entre les lignes relevées : montants et toit en tôle, vitres transparentes et leur entourage noir."""
    M, A, T, K = 25, 27, 35, 11
    wind = coons(along(PB_BAS, M), along(PB_HAUT, M), along(AXE_PB, A), along(MONTANT, A))
    roof = coons(along(PB_HAUT, M), along(LU_HAUT, M), along(AXE_TOIT, T), along(RAIL, T))
    back = bubble()
    front = band(along(MONTANT, A), along(PORTE_HAUT, A), .006, K)
    rail = band(along(RAIL, T), along(GOUTTIERE, T), .006, K)
    edge = np.array(BORD)
    top, belt = np.r_[along(PORTE_HAUT, 27), along(GOUTTIERE, 31)[1:], along(edge[edge[:, 2] > -1.42], 28)[1:]], along(CEINTURE, 80)[::-1]
    low = np.stack([np.interp(top[:, 2], belt[:, 2], belt[:, k]) for k in (0, 1)] + [top[:, 2]], 1)
    low[:, 1] = np.minimum(low[:, 1], top[:, 1])

    sunk = lambda g, row, d: np.stack([g[row] + d, g[row]])  # bord prolongé sous la tôle
    ob = skin(b, "habitacle", [roof, front, rail, sunk(wind, 0, [0, -.05, .02]), sunk(np.swapaxes(back, 0, 1), -1, [0, -.05, 0]), np.stack([low + [-.005, -.05, 0], low])], b.BODY)
    ob["tex"] = b.CARTEX

    order = np.argsort(top[:, 2])
    at = lambda z, line, k: np.interp(z, line[order, 2], line[order, k])

    def flank_x(z, y):
        """Demi-largeur du flanc vitré."""
        yt, yb = at(z, top, 1), at(z, low, 1)
        v = (yt - y) / np.maximum(yt - yb, .02)
        return float(at(z, top, 0) * (1 - v) + at(z, low, 0) * v + .012 * ((yt - yb) / .37) ** 2 * 4 * v * (1 - v))

    outer = [(z, y) for _, y, z in top] + [(z, y) for (_, y, z), q in zip(low[::-1], top[::-1]) if q[1] - y > .003]
    hole = [q for q in X.dense(FENETRE_BAS, .016) + X.dense(FENETRE_HAUT[::-1], .016)[1:-1] if q[0] < .372]
    pane = X.shrink(hole, .018)
    X.side_panel(b, outer, [(hole, X.clip(pane, -.655))], flank_x, GARNITURE)
    # Triangle arrière noir, qui cache la poignée
    quarter = X.clip(X.shrink(hole, .014), -.672, False)
    X.sheet(b, "custode", X.fill(quarter, step=.014), lambda z, y: (flank_x(z, y) + .0035, y, z), b.PLASTIC, (.030, .030, .034))
    for s in (1, -1):
        b.rbox("poignee", (s * (flank_x(-.755, .955) + .006), .955, -.755), (.012, .100, .034), b.PLASTIC, (.018, .018, .020), .006, rot=.42)
        X.turned(b, "serrure", (s * (flank_x(-.735, .880) + .003), .880, -.735), (s, .3, 0), [(.010, 0), (.010, .003), (.008, .0045), (.0004, .0045)], b.CHROME, (.35, .35, .37), 20, (1,))

    glass = bubble(.032)
    frames = X.glazing(b, wind, inset(wind, .030, .024, .024), X.NOIR) + X.glazing(b, back, glass, X.NOIR)
    I.headliner(b, [roof, front, rail, *frames], GARNITURE)
    X.jonc(b, [MONTANT, PORTE_HAUT + GOUTTIERE[1:], [q for q in BORD if q[2] > -1.30]], GARNITURE)
    X.auvent(b, PB_BAS, NOIRE)
    lines = []  # fils dégivrants de la lunette
    for r in range(8, 54, 4):
        row = lift(glass, -.0012)[r]
        lines.append(np.stack([row + [0, 0, .0007], row - [0, 0, .0007]]))
    skin(b, "degivrage", lines, b.PLASTIC, (.10, .055, .03))


# --- contours relevés, côté gauche, en (z, y) pour le flanc et (x, y) pour les bouts
PHARE = (1.630, 1.900, .495, .730)  # couvercle escamotable : z puis x, minimum et maximum
PORTE = [(.425, .806), (.470, .765), (.497, .700), (.513, .600), (.516, .430), (.507, .280), (.480, .259), (.393, .257), (.105, .261), (-.182, .282), (-.330, .301), (-.471, .327),
         (-.615, .380), (-.731, .474), (-.805, .609), (-.843, .744), (-.856, .852)]
CAPOT = [(.500, .700), (.594, .674), (.861, .661), (1.103, .659), (1.343, .677), (1.582, .710), (1.622, .719)]  # joint capot-aile, (z, x)
JOINT_AV = [(1.832, .637), (1.795, .580), (1.774, .551), (1.745, .526), (1.694, .519), (1.640, .518)]
OUIE = [(.800, .474), (.828, .460), (.842, .430), (.838, .385), (.822, .340), (.800, .316), (.782, .316), (.786, .360), (.792, .410), (.788, .455)]  # fente de sortie d'air
VOLET = [(.700, .519), (.790, .512), (.842, .490), (.862, .440), (.852, .365), (.820, .300), (.765, .263), (.690, .259), (.600, .268)]
BANDEAU = [(.300, .834), (.450, .831), (.590, .824), (.675, .815), (.735, .799), (.770, .770), (.783, .727), (.778, .692), (.750, .674), (.556, .674), (.436, .676), (.400, .697), (.368, .737), (.330, .757), (.300, .761)]
FEUX = ((.455, .748, .041), (.558, .741, .041), (.660, .730, .034))
CLAIR = [(.466, .421), (.490, .450), (.525, .480), (.577, .506), (.650, .523), (.758, .531), (.757, .495), (.738, .458), (.712, .437), (.629, .425)]
BOUCHE = [(.335, .343), (.360, .340), (.378, .328), (.384, .310), (.381, .290), (.365, .262), (.330, .240), (.244, .222), (.120, .213)]
ENTREE = [(.500, .230), (.620, .238), (.698, .258), (.733, .296), (.744, .325), (.734, .340), (.700, .340), (.620, .334), (.522, .324), (.506, .285)]
CATADIOPTRE = [(.425, .478), (.440, .500), (.520, .507), (.648, .500), (.700, .485), (.650, .460), (.530, .448), (.436, .455)]
GABARIT = [(-1.775, .490), (-1.900, .490), (-1.905, .478), (-1.885, .464), (-1.840, .453), (-1.795, .452), (-1.780, .462)]
NOIRE, GARNITURE, TISSU = (.024, .024, .027), (.052, .052, .056), (.30, .255, .195)
rect = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
oval = lambda x, y, w, h, k=1., n=48: [(x + w * np.sign(np.cos(a)) * abs(np.cos(a)) ** k, y + h * np.sign(np.sin(a)) * abs(np.sin(a)) ** k) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]


def lip(b):
    """Lame noire sous le bouclier : elle suit son arrondi et s'avance en pointe."""
    line = pchip([0, 1, 2, 3, 4, 5, 6, 7], [(0, 2.196, .176), (.200, 2.186, .182), (.400, 2.152, .194), (.568, 2.095, .212), (.736, 1.995, .236), (.832, 1.900, .256), (.878, 1.800, .252), (.880, 1.715, .222)])(np.linspace(0, 7, 50))
    line = np.r_[line[:0:-1] * [-1, 1, 1], line]
    d = np.gradient(line[:, :2], axis=0)
    out = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    rings = []
    for (x, z, high), (u, w) in zip(line, out):
        at = lambda q, y: (x - q * u, y, z - q * w)
        rings.append([at(.085, high), at(.040, high), at(.030, high - .35 * (high - .16)), at(.014, .168), at(.002, .158), at(0, .151), at(.006, .142), at(.085, .136)])
    sweep(b, "lame_avant", rings, b.PLASTIC, (.030, .030, .032), 40)


def mirror(b, s):
    """Rétroviseur : pied fin qui monte vers l'arrière, coque en goutte."""
    path = [(.270, .772, .797, .016, .012), (.240, .779, .815, .021, .018), (.205, .788, .842, .028, .025), (.173, .799, .868, .038, .032), (.141, .812, .893, .053, .040),
            (.108, .821, .910, .065, .045), (.074, .825, .917, .071, .047), (.046, .826, .918, .071, .047), (.034, .826, .918, .066, .042)]
    q = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    oval = lambda x, y, w, h: [(s * (x + w * np.sign(np.cos(a)) * abs(np.cos(a)) ** .85), y + h * np.sign(np.sin(a)) * abs(np.sin(a)) ** .85) for a in q]
    keys = pchip(np.arange(len(path)), np.array(path))(np.linspace(0, len(path) - 1, 28))
    sweep(b, "retro", [[(x, y, z) for x, y in oval(*k)] for z, *k in keys], b.PAINT, (1, 1, 1), 50)
    sweep(b, "retro_glace", [[(x, y, z) for x, y in oval(.826, .918, .060, .037)] for z in (.036, .0315)], b.CHROME, (.70, .75, .80))


def wing(b):
    """Aileron d'origine : lame droite entre deux montants qui s'évasent vers la malle."""
    rings = []
    for x in np.linspace(-.612, .612, 25):
        y = .996 + .008 * (1 - (x / .6) ** 2)
        rings.append([(x, y - .004, -1.948), (x, y + .008, -1.956), (x, y + .015, -1.990), (x, y + .017, -2.040), (x, y + .016, -2.095), (x, y + .014, -2.121),
                      (x, y + .006, -2.121), (x, y - .010, -2.085), (x, y - .020, -2.030), (x, y - .017, -1.975)])
    sweep(b, "aileron", rings, b.PAINT, (1, 1, 1), 40)
    keys = [(1.014, .612, .650, -1.985, -2.121), (1.004, .603, .654, -1.968, -2.121), (.980, .596, .651, -1.935, -2.115), (.953, .585, .644, -1.896, -2.106), (.924, .566, .629, -1.850, -2.092),
            (.898, .538, .610, -1.808, -2.078), (.876, .490, .592, -1.788, -2.052), (.858, .420, .570, -1.800, -2.010), (.825, .390, .550, -1.830, -1.990)]
    keys = pchip(np.arange(len(keys)), np.array(keys))(np.linspace(0, len(keys) - 1, 33))
    q = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    for s in (1, -1):
        rings = [[(s * ((x0 + x1) / 2 + (x1 - x0) / 2 * np.sign(np.cos(a)) * abs(np.cos(a)) ** .7), y, (z0 + z1) / 2 + (z0 - z1) / 2 * np.sign(np.sin(a)) * abs(np.sin(a)) ** .8) for a in q] for y, x0, x1, z0, z1 in keys]
        sweep(b, "aileron_pied", rings, b.PAINT, (1, 1, 1), 45)


def emblem(b, place, w, h):
    """Écusson ovale en relief, aux ailes tendues ; place(u, v, h) comme pour les inscriptions."""
    a = np.linspace(0, 2 * np.pi, 41)
    X.tube(b, "ecusson", [place(w * math.cos(q), h * math.sin(q), .003) for q in a], .0030, b.CHROME, (.55, .55, .57), 10, 60)
    wings = [(-.92, .30), (-.62, .36), (-.34, .26), (-.12, -.10), (0, -.34), (.12, -.10), (.34, .26), (.62, .36), (.92, .30)]
    X.tube(b, "ecusson", [place(w * u, h * v, .003) for u, v in wings], [.0016, .0030, .0040, .0044, .0046, .0044, .0040, .0030, .0016], b.CHROME, (.55, .55, .57), 10, 40)


def front(b, ob, tole):
    """Face avant : bouche et son radiateur, prises d'air latérales, blocs ronds sous glace, plaque et écusson."""
    half = X.dense(BOUCHE, .008)
    m = X.Boitier(b, tole, "face", half + [(-x, y) for x, y in half[::-1]], .125, (1,), .016, 0)
    m.carve(ob)
    m.walls(b.PLASTIC, X.NOIR, -.004)
    m.floor(b.PLASTIC, (.030, .030, .033), lambda x, y: .010 * abs(math.sin(y * 420)), .010, slim=.35)
    for x in np.arange(-.36, .361, .045):
        I.rod(b, "radiateur", m.at(x, max(.225, .222 + .3 * max(abs(x) - .24, 0)), -.108), m.at(x, .335, -.108), .0022, b.PLASTIC, (.05, .05, .054), 6)
    for y in (.262, .302):
        w = .33 if y < .28 else .37
        X.tube(b, "calandre", [m.at(x, y, -.050) for x in np.linspace(-w, w, 13)], .0042, b.PLASTIC, (.030, .030, .032), 8, 24)
    for s in (1, -1):  # crochets d'arrimage au bas de la bouche
        b.rbox("crochet", m.at(.165, .234, -.016, s), (.036, .018, .020), b.PAINT, (1, 1, 1), .004, lambda x, y, z: (x * (1 - .35 * (y > 0)), y, z), rot=.5)

    n = X.Boitier(b, tole, "face", X.dense(ENTREE, .007, True, True), lambda x, y: .045 + .030 * float(smooth(.52, .66, x)), step=.012, soft=0)
    n.carve(ob)
    n.walls(b.PLASTIC, (.030, .030, .033), -.004)
    n.floor(b.PLASTIC, X.NOIR)
    for y in (.262, .287, .312):
        n.block(rect(.515, y - .0025, .700, y + .0025), b.PLASTIC, (.028, .028, .030), -.040, -.022, step=.02, name="lamelle")

    # Blocs optiques : fond gris, feu de position chromé et clignotant ambre, glace lisse
    c = X.Boitier(b, tole, "face", X.dense(CLAIR, .010, True, True), .046, step=.010, soft=0)
    c.carve(ob)
    c.walls(b.OPTIQUE, (.10, .10, .105))
    c.floor(b.OPTIQUE, (.10, .10, .105))
    face = lambda s: (s * .22, 0, 1)
    for s in (1, -1):
        X.turned(b, "optique_bol", c.at(.580, .464, -.042, s), face(s), [(.004, .002), (.012, .005), (.019, .012), (.0235, .024), (.0245, .026), (.0265, .025), (.027, 0)], b.CHROME, (.62, .63, .65), 48, (1,))
        X.turned(b, "ampoule", c.at(.580, .464, -.040, s), face(s), [(.004, 0), (.0062, .008), (.0066, .014), (.004, .019), (.0004, .0205)], b.GLOW, (1, .97, .86), 24, (1,))
        X.turned(b, "optique_cadre", c.at(.678, .482, -.050, s), face(s), [(.0330, 0), (.0325, .024), (.0305, .026), (.0295, .020)], b.CHROME, (.50, .51, .53), 48, (1,))
        X.turned(b, "clignotant", c.at(.678, .482, -.050, s), face(s), [(.0300, .016)] + [(.0295 * math.cos(q), .020 + .014 * math.sin(q) + .0006 * (k % 2)) for k, q in enumerate(np.linspace(0, 1.55, 15))], b.OPTIQUE, X.AMBRE, 48, (1,))
    c.lens(h=-.0004)

    X.plaque(b, lambda u, v, h: (u, .420 + v, front_z(u, .42) + .010 + h))
    b.rbox("support_plaque", (0, .425, front_z(0, .42) - .002), (.360, .118, .020), b.PAINT, (1, 1, 1), .006, lambda x, y, z: (x, y, z - plan(.180 * x, True) / .010))
    p, d = tole.at("dessus", 2.075, 0)
    up = np.cross((1, 0, 0), d) * -1
    up *= np.sign(up[1])
    emblem(b, lambda u, v, h: p + np.array([1., 0, 0]) * u + up * v + d * h + (0, -.0006 * (u / .03) ** 2, -.26 * u * u), .036, .027)


def rear(b, ob, tole):
    """Bandeau fumé d'une aile à l'autre : feux ronds en relief sous une glace unique, troisième feu, catadioptres et éclairage de plaque."""
    half = X.dense(BANDEAU, .012)
    k = X.Boitier(b, tole, "dos", X.dense(half + [(-x, y) for x, y in half[::-1]], .018, False, True), .016, (1,), .014, 0, True)
    k.carve(ob)
    k.walls(b.PLASTIC, X.NOIR, -.0022)
    k.floor(b.OPTIQUE, (.018, .017, .019))
    k.sides = (1, -1)
    for x, y, r in FEUX:
        red = x < .6
        dome = lambda u, v, x=x, y=y, r=r: .009 * max(0, 1 - ((u - x) ** 2 + (v - y) ** 2) / r ** 2) ** .5 + .0008 * math.sin(math.hypot(u - x, v - y) * 1100)
        k.block(oval(x, y, r, r), b.BRAKE if red else b.OPTIQUE, X.ROUGE if red else (.62, .33, .13), -.016, -.0115, dome, .0045)
        ring = [oval(x, y, r + q, r + q, n=56) for q in (.0010, .0035, .0060)]
        n = 56
        X.merge(b, "optique_jonc", [([tuple(k.at(u, v, h, s)) for loop, h in zip(ring, (-.0085, -.0065, -.0155)) for u, v in loop], [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(2) for j in range(n)]) for s in (1, -1)],
                b.CHROME, (.26, .24, .25), 50)
    k.sides = (1,)
    k.block(X.round_poly(rect(-.180, .803, .180, .822), .006), b.BRAKE, (.5, .01, .01), -.016, -.0035, lambda x, y: .0012 * abs(math.sin(x * 180)), .006)
    k.lens((.42, .40, .42), h=-.0006)

    k = X.Boitier(b, tole, "dos", X.dense(CATADIOPTRE, .010, True, True), .020, step=.010, soft=0)
    k.carve(ob)
    k.walls(b.PAINT, (1, 1, 1), 0)
    k.floor(b.PAINT, (1, 1, 1), lambda x, y: .010 * float(smooth(.56, .70, x)))
    k.block(oval(.497, .478, .046, .016, .8), b.OPTIQUE, (.55, .55, .53), -.020, -.008, lambda x, y: .0016 * abs(math.sin(x * 300) * math.sin(y * 300)) + .003 * max(0, 1 - ((x - .497) / .046) ** 2), .0045)
    k.lens(h=-.0035, outline=oval(.497, .478, .045, .015, .8))
    k = X.Boitier(b, tole, "dos", X.round_poly(rect(-.150, .483, .150, .503), .005), .022, (1,), .012, 0)
    k.carve(ob)
    k.walls(b.PAINT, (1, 1, 1), 0)
    k.floor(b.PLASTIC, (.03, .03, .032))
    for s in (1, -1):
        b.rbox("eclairage_plaque", k.at(s * .075, .498, -.012), (.045, .008, .012), b.GLOW, (1, .97, .86), .002)

    dos = lambda x0, y0: (lambda u, v, h: (x0 - u, y0 + v, rear_z(x0 - u, y0 + v) - h))
    X.plaque(b, lambda u, v, h: (-u, .424 + v, rear_z(u, .424) - .004 - h), .520, .110, .078)
    X.letters(b, "RX-7", .036, dos(.265, .708), b.CHROME, (.42, .42, .44), .003, "ariblk.ttf", .1, 1.05)
    X.letters(b, "mazda", .034, dos(-.265, .708), b.CHROME, (.42, .42, .44), .003, "ariblk.ttf", 0, 1.05)
    emblem(b, dos(0, .722), .034, .026)
    X.turned(b, "serrure", (0, .672, rear_z(0, .672)), (0, 0, -1), [(.012, -.004), (.012, .003), (.010, .0045), (.0004, .0045)], b.CHROME, (.40, .40, .42), 24, (1,))


def flanks(b, ob, tole):
    """Sortie d'air creusée derrière la roue avant, répétiteurs et feux de gabarit, puis joints des ouvrants."""
    v = X.Boitier(b, tole, "cote", X.dense(OUIE, .008, True, True), .055, step=.010, soft=0)
    v.carve(ob)
    v.walls(b.PLASTIC, (.022, .022, .024), 0)
    v.floor(b.PLASTIC, (.008, .008, .009))
    for y in (.352, .388, .424):  # petites ailettes au fond de la fente
        v.block(rect(.795, y - .002, .826, y + .002), b.PLASTIC, (.030, .030, .032), -.050, -.018, step=.02, name="lamelle")
    for outline, hz, zc, yc, hy in ((oval(.893, .654, .050, .017), .050, .893, .654, .017), (X.dense(GABARIT, .008, False, True), .065, -1.840, .472, .020)):
        r = X.Boitier(b, tole, "cote", outline, .010, step=.010, soft=0, normal=True)
        r.carve(ob)
        r.walls(b.PLASTIC, (.05, .05, .052))
        inner = X.shrink(outline, .0022)
        r.block(inner, b.OPTIQUE, X.AMBRE, -.010, .0010, lambda z, y: .004 * max(0, 1 - ((z - zc) / hz) ** 2) * max(0, 1 - ((y - yc) / hy) ** 2) + .0007 * abs(math.sin(z * 400)), .0045)
    door = [(z, y) for z, y in X.dense(PORTE, .012) if y < (.800 if z > 0 else .842)]
    nose = [(None, [("cote", *q) for q in X.dense(JOINT_AV, .012) if tole.at("cote", *q)[0][0] > PHARE[3] + .006], True, False, (1, -1))]
    hatch = [(-1.30, .668), (-1.55, .655), (-1.80, .640), (-2.02, .625)]
    X.joints(b, tole, [("cote", door, False, False, (1, -1)), ("cote", oval(-1.700, .655, .068, .076), False, True, (1,)), *nose, ("dessus", hatch, True, False, (1, -1))])
    X.joints(b, tole, [("dessus", CAPOT, True, False, (1, -1))])
    X.joints(b, tole, [("cote", VOLET, True, False, (1, -1))], .0026, .0040)


def interior(b, ob, tole):
    """Habitacle de la FD : planche galbée tournée vers le conducteur, cinq cadrans ronds, sièges foncés à milieu clair, coffre sous la bulle."""
    carpet, wall = (.026, .026, .029), NOIRE
    cabin_ = [(0, .735), (.28, .712), (.42, .672), (.53, .612), (.615, .545), (.662, .460), (.690, .380), (.692, -.80)]
    X.cuve(b, ob, tole, [(cabin_, .252, carpet, wall), ([(0, -.78), (.44, -.78), (.44, -.98), (0, -.98)], .40, carpet, wall), ([(0, -.96), (.42, -.96), (.42, -1.60), (.30, -1.66), (0, -1.68)], .60, carpet, wall),
                         ([(0, -.785), (.690, -.785), (.682, -.95), (.655, -1.10), (.618, -1.24), (.612, -1.37), (.590, -1.46), (.552, -1.55), (.495, -1.62), (.425, -1.68), (.330, -1.732), (.200, -1.772), (0, -1.788)], .770, carpet, wall)])

    def section(zf, top, cowl, zr, bulge, low, zlow, deep=0):
        """Profil (y, z) de la planche, tout en rondeurs."""
        return [(low, zf), (top - .02, zf), (top, zf - .014), ((top + cowl) / 2 + .008, (zf + zr) / 2 + .02), (cowl, zr + .055), (cowl - .006, zr + .016), (cowl - .018, zr), (cowl - .034, zr + .003), (cowl - .042 if deep else cowl - .050, zr + .026 + deep),
                (cowl - .165 if deep else cowl - .095, zr + .026 + deep if deep else zr + .050 - bulge), ((cowl + low) / 2 - .04, zlow - .012 - bulge), (low + .030, zlow - .004), (low, zlow + .012), (low - .002, zlow + .06)]
    edge, side = section(.480, .820, .826, .372, .010, .560, .395), section(.560, .822, .834, .392, .020, .560, .410)
    flat, hood = section(.655, .826, .838, .425, .030, .550, .425), section(.655, .834, .905, .330, -.050, .575, .410, .082)
    X.shaped(b, "planche", [(-.680, edge), (-.610, side), (-.520, hood), (-.345, section(.655, .836, .912, .322, -.055, .580, .410, .090)), (-.170, hood), (-.080, flat), (.120, flat), (.330, section(.650, .826, .842, .415, 0, .550, .425)), (.540, side), (.680, edge)],
             b.HABITACLE, NOIRE, 100, 50)
    tilt = .32
    b.rbox("combine", (-.345, .806, .408), (.340, .118, .020), b.PLASTIC, (.010, .010, .011), .010, rot=tilt)
    for x, y, r, kind in ((-.345, .808, .050, "regime"), (-.441, .804, .040, "vitesse"), (-.257, .803, .032, "turbo"), (-.204, .801, .017, "temp")):
        I.gauge(b, x, y, .397, r, tilt, kind)
    X.wheel(b, -.345, .752, .180, (.018, .018, .020), .180, .40, "mazda")
    # Console galbée tournée vers le conducteur : aérateurs, autoradio, trois molettes
    b.rbox("console_haute", (-.010, .680, .428), (.250, .300, .050), b.HABITACLE, (.034, .034, .037), .022, rot=-.16)
    for s in (1, -1):
        X.vent(b, (-.010 + s * .058, .782, .388), (.044, .024), .16, GARNITURE)
        turn = (s * .605, .772, .372)
        X.turned(b, "aerateur_rond", turn, (0, .15, -1), [(.0004, .001), (.034, .001), (.036, .012), (.042, .013), (.045, .004), (.045, -.02)], b.PLASTIC, (.032, .032, .035), 40, (1,))
        X.boxes(b, "aerateur_lame", [((turn[0], turn[1] + q, turn[2] - .006), (1, 0, 0), (0, .8, .6), (0, -.6, .8), (math.sqrt(.034 ** 2 - q * q), .005, .0008)) for q in (-.022, -.011, 0, .011, .022)], b.PLASTIC, (.05, .05, .053))
    b.rbox("autoradio", (-.010, .718, .395), (.182, .052, .012), b.PLASTIC, (.012, .012, .013), .002, rot=-.16)
    b.rbox("autoradio_fente", (-.010, .724, .3885), (.110, .009, .003), b.PLASTIC, (.003, .003, .003), .001, rot=-.16)
    b.rbox("autoradio_ecran", (.030, .707, .3905), (.070, .013, .003), b.OPTIQUE, (.20, .10, .02), .001, rot=-.16)
    X.knobs(b, [((-.010 + s * .076, .718, .388), .012) for s in (1, -1)], (0, .16, -1), b.PLASTIC, (.05, .05, .053))
    X.knobs(b, [((-.010 + q, .645, .403), .021) for q in (-.066, 0, .066)], (0, .16, -1), b.PLASTIC, (.045, .045, .048))
    X.boxes(b, "molette_repere", [((-.010 + q, .658, .388), (1, 0, 0), (0, 1, .16), (0, -.16, 1), (.0012, .006, .0006)) for q in (-.066, 0, .066)], b.OPTIQUE, (.8, .8, .78))
    X.slab(b, "tunnel_garni", [(.450, 0, .410, .128, .170), (.330, 0, .380, .125, .135), (.200, 0, .355, .116, .108), (-.050, 0, .348, .106, .100), (-.300, 0, .352, .102, .104), (-.560, 0, .365, .100, .116), (-.780, 0, .372, .098, .122)], b.HABITACLE, NOIRE, 50, .35)
    X.shifter(b, .125, .455, NOIRE)
    X.handbrake(b, .055, .446, -.190, NOIRE)
    X.slab(b, "accoudoir", [(-.290, 0, .462, .072, .018), (-.340, 0, .482, .080, .032), (-.500, 0, .486, .080, .034), (-.570, 0, .476, .072, .024)], b.HABITACLE, GARNITURE, 24, .5)
    b.rbox("boite_gants", (.375, .640, .424), (.330, .125, .050), b.HABITACLE, (.034, .034, .037), .014, rot=-.22)
    b.rbox("boite_gants_poignee", (.375, .682, .409), (.080, .018, .010), b.PLASTIC, (.05, .05, .053), .004)
    X.pedals(b, -.345)
    X.door_card(b, .688, -.775, .400, .290, .815, NOIRE, (.045, .045, .049), rest=.585)
    for s in (1, -1):
        X.slab(b, "contre_porte_dessus", [(.440, s * .682, .806, .014, .008), (.340, s * .686, .808, .020, .012), (-.30, s * .686, .816, .022, .013), (-.760, s * .680, .834, .020, .012)], b.HABITACLE, NOIRE, 40, .6)
        I.seat(b, s * .345, .425, -.345, NOIRE, TISSU, .38, .235, .53, .052, "integre", True)
        for z in (-.10, .10):
            I.rod(b, "glissiere", (s * .345 - .16, .268, z), (s * .345 + .16, .268, z), .010, b.METAL, (.12, .12, .13), 8)
        # Petits sièges arrière
        I.cushion(b, "banquette", [((s * .230, .415, -.660), (1, 0), .180, .050, .014), ((s * .230, .428, -.780), (1, 0), .190, .055, .018), ((s * .230, .424, -.890), (1, 0), .185, .045, .008)], NOIRE)
        I.cushion(b, "dossier_ar", [((s * .230, .470, -.915), (.26, .97), .185, .035, .008), ((s * .230, .595, -.945), (.24, .97), .190, .040, .014), ((s * .230, .735, -.980), (.22, .98), .175, .030, .006)], NOIRE)
        I.cushion(b, "banquette_milieu", [((s * .230, .461, -.700), (1, 0), .105, .012, 0), ((s * .230, .473, -.840), (1, 0), .110, .012, 0)], TISSU)
    X.belts(b, (.600, 1.040, -.880), (.655, .32, -.700), (.110, .455, -.390))
    # Coffre : dos de banquette, tapis, tablettes latérales, haut-parleurs, cache-bagages
    b.rbox("dossier_dos", (0, .690, -1.010), (.820, .160, .030), b.HABITACLE, (.036, .036, .039), .010, rot=-.20)
    b.rbox("tapis", (0, .609, -1.300), (.780, .010, .560), b.HABITACLE, (.040, .040, .043), .004)
    X.boxes(b, "tapis_filet", [((x, .615, -1.30), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.0015, .001, .27)) for x in np.linspace(-.33, .33, 9)], b.HABITACLE, (.022, .022, .024))
    I.rod(b, "cache_bagages", (-.60, .795, -1.030), (.60, .795, -1.030), .026, b.HABITACLE, (.030, .030, .033), 24)
    for s in (1, -1):
        b.rbox("cache_support", (s * .615, .795, -1.030), (.036, .066, .070), b.PLASTIC, NOIRE, .010)
        X.turned(b, "haut_parleur", (s * .525, .7745, -1.180), (0, 1, 0), [(.080, 0), (.078, .009), (.068, .011), (.065, .005), (.030, .001), (.0004, .005)], b.PLASTIC, (.022, .022, .024), 40, (1,))
        X.turned(b, "haut_parleur_grille", (s * .525, .7745, -1.180), (0, 1, 0), [(r + d, h) for r in np.linspace(.062, .012, 7) for d, h in ((.003, .007), (0, .0095), (-.003, .007))], b.PLASTIC, (.034, .034, .036), 40, (1,))
        b.rbox("bac", (s * .505, .779, -1.390), (.140, .012, .200), b.HABITACLE, (.036, .036, .039), .006)
        for z in (-1.07, -1.55):
            X.tube(b, "anneau", [(s * .385, .610, z - .02), (s * .385, .638, z - .014), (s * .385, .638, z + .014), (s * .385, .610, z + .02)], .004, b.CHROME, (.5, .5, .52), 8, 16)
    X.room_mirror(b, 1.140, -.060, (0, 1.196, .042))
    X.visors(b, .275, 1.186, -.150, GARNITURE, .10)
    b.rbox("plafonnier", (0, 1.232, -.180), (.110, .016, .075), b.PLASTIC, GARNITURE, .005)
    b.rbox("plafonnier_verre", (0, 1.223, -.180), (.080, .004, .048), b.OPTIQUE, (.70, .70, .66), .001)


def recede(b):
    """Repousse l'arrière vers sa vraie place : feux et aileron de 5,5 cm, bouclier de 3 cm (limite de la texture)."""
    e = pchip([1.62, 1.75, 1.90, 2.00, 2.11, 2.16, 2.213, 2.60], [0, .020, .042, .052, .055, .046, .030, .030])
    for ob in b.bpy.context.scene.objects:
        if ob.type == "MESH":
            keep = [n.vector.copy() for n in ob.data.corner_normals]
            for v in ob.data.vertices:
                if v.co.y > 1.62:  # z du jeu = -y de Blender
                    v.co.y += float(e(v.co.y))
            ob.data.normals_split_custom_set(keep)


def details(b, c):
    ob = b.bpy.data.objects["caisse"]
    # Bas du bouclier arrière, relevé entre les roues
    curve = lambda pts, n: [(x, y) for x, y, _ in along([(x, y, 0) for x, y in pts], n)]
    arc = curve([(0, .302), (.240, .312), (.403, .332), (.500, .345), (.590, .342), (.640, .326), (.664, .296), (.670, .240)], 24)
    arc = arc + [(.670, .15), (-.670, .15)] + [(-x, y) for x, y in arc[:0:-1]]
    n = len(arc)
    X.carve(b, ob, b.to_object("creux", [(x, y - b.RIDE, z) for z in (-1.900, -2.6) for x, y in arc], [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n)), tuple(range(n, 2 * n))], b.PLASTIC), "bas de bouclier")
    b.shade(ob, 36)
    sweep(b, "fond_ar", [[(.995 * x, max(y, .236) + .004, z) for x, y in arc] for z in (-1.895, -1.915)], b.PLASTIC, (.012, .012, .014))
    under = sorted((.995 * x, y, rear_z(x, y)) for x, y in arc if y >= .290)  # doublure noire de la découpe
    sweep(b, "doublure_ar", [[(x, y - .003, -1.910), (x, y - .003, z + .006), (x, y + .015, z + .020), (x, y + .015, -1.910)] for x, y, z in under], b.PLASTIC, (.012, .012, .014))

    tole = X.Tole(b)
    front(b, ob, tole)
    rear(b, ob, tole)
    flanks(b, ob, tole)
    glass = X.Tole(b, "caisse", "habitacle", "vitres", "vitre_bord")
    on = lambda x, z: glass.at("dessus", z, x)[0][1]
    X.wiper(b, on, (-.500, .690), (-.430, .690), (-.330, .690), (.090, .725))
    X.wiper(b, on, (-.030, .800), (.050, .775), (.090, .730), (.545, .585))
    X.wiper(b, on, (.300, -1.840), (.340, -1.780), (.390, -1.715), (.478, -1.330))
    X.wells(b, ob, low=((.174, .180), (.180, .190)))
    interior(b, ob, tole)
    bas = lambda z: SHELL.net(-z)[1] if abs(z) < 2 else SHELL.net(-z)[0]
    X.chassis(b, ob, bas, [(.030, .195, .900), (0, .192, .420), (0, .192, -.550), (-.050, .190, -.950), (-.250, .170, -1.250), (-.420, .215, -1.480), (-.510, .270, -1.640)], back=-1.88)
    X.suspension(b, (.05, .07, .22))
    tole.polish(ob)

    lip(b)
    wing(b)
    for s in (1, -1):
        mirror(b, s)
        x = s * .24
        y = tole.at("dessus", .90, x)[0][1]
        b.rbox("gicleur", (x, y + .003, .90), (.020, .008, .014), b.PLASTIC, b.DARK, .002)
        for k in (.004, -.004):
            b.rbox("gicleur_buse", (x + k, y + .0055, .8925), (.003, .003, .002), b.CHROME, (.4, .4, .42), 0)
    # Dessous arrière et double sortie d'échappement
    rings = [[(x, .325 + .06 * x * x, z + .030), (x, .240 + .25 * x * x, z + .016), (x, .236 + .25 * x * x, z + .200), (x, .325 + .06 * x * x, z + .200)] for x in np.linspace(-.44, .44, 23) for z in (rear_z(x, .32),)]
    sweep(b, "dessous_ar", rings, b.PLASTIC, (.022, .022, .024), 40)
    for x in (-.472, -.547):
        tip = (x, .262, -2.050)
        b.lathe("echappement", [(.026, .20), (.034, .20), (.034, -.020), (.031, -.024), (.028, -.020), (.027, .18)], tip, "z", b.CHROME, (.45, .45, .47), 40)
        b.lathe("echappement_fond", [(.0275, -.014), (.0270, .030), (0, .030)], tip, "z", b.PLASTIC, (.01, .01, .012), 24)
    b.lathe("silencieux", [(0, .42), (.080, .40), (.088, .36), (.088, .13), (.078, .11), (0, .11)], (-.510, .285, -2.040), "z", b.METAL, (.24, .24, .25), 40)
    recede(b)


def paint(t, v, c):
    """Dessin de la caisse : couvercles de phares ; tout le reste est en relief."""
    for s in (1, -1):
        v["top"].line(rect(PHARE[0], s * PHARE[2], PHARE[1], s * PHARE[3]), .0045, (110, 109, 108), close=True)


CAR = dict(shape=lambda b: (body(b), cabin(b)), details=details, paint=paint, rally=False, realiste=True)
