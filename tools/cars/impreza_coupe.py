"""Subaru Impreza WRX STi Type R (GC8 coupé), 1997-2000 : carrosserie modélisée sur mesure d'après cinq photos."""
import numpy as np

import interior as I
from car_shape import Shell, above, along, band, coons, inside, lift, pchip, rib, rounded, skin, sweep
from cars.skyline_r32 import inset

# --- formes relevées sur la voiture : (x, y) du bas de caisse à l'axe du toit, par section z
KEEL = [  # bas, bas saillant, gorge de jupe, bas de porte, flanc bas, pli, dessus du pli, flanc, flanc haut, épaule, joint de capot, nervure, axe
    (2.05, [(.740, .172), (.830, .180), (.845, .220), (.832, .250), (.825, .400), (.822, .505), (.800, .530), (.792, .570), (.782, .600), (.755, .632), (.665, .660), (.405, .682), (0, .690)]),
    (1.86, [(.770, .170), (.836, .180), (.850, .221), (.836, .252), (.832, .400), (.835, .512), (.812, .540), (.810, .590), (.803, .640), (.776, .690), (.688, .724), (.400, .748), (0, .758)]),
    (1.60, [(.780, .168), (.832, .178), (.842, .215), (.832, .250), (.842, .420), (.850, .548), (.840, .568), (.838, .620), (.828, .690), (.785, .758), (.682, .795), (.390, .819), (0, .829)]),
    (1.30, [(.800, .200), (.835, .215), (.850, .300), (.855, .340), (.866, .450), (.872, .560), (.872, .575), (.868, .680), (.850, .755), (.798, .820), (.706, .850), (.380, .872), (0, .881)]),
    (0.95, [(.770, .165), (.825, .178), (.806, .250), (.800, .282), (.833, .420), (.846, .549), (.840, .563), (.845, .680), (.833, .765), (.788, .832), (.722, .890), (.380, .900), (0, .906)]),
    (0.65, [(.770, .165), (.825, .178), (.804, .250), (.790, .280), (.825, .420), (.841, .551), (.835, .565), (.841, .690), (.832, .765), (.790, .834), (.748, .882), (.400, .880), (0, .880)]),
    (0.00, [(.770, .165), (.822, .176), (.800, .248), (.786, .278), (.822, .420), (.841, .558), (.835, .572), (.842, .700), (.834, .772), (.795, .840), (.760, .886), (.400, .900), (0, .910)]),
    (-.50, [(.770, .165), (.822, .176), (.800, .248), (.786, .280), (.826, .420), (.845, .565), (.839, .579), (.846, .710), (.836, .782), (.793, .850), (.755, .892), (.400, .920), (0, .930)]),
    (-.95, [(.770, .165), (.828, .180), (.810, .250), (.800, .282), (.842, .420), (.861, .566), (.857, .580), (.857, .710), (.841, .790), (.788, .862), (.736, .904), (.400, .930), (0, .945)]),
    (-1.3, [(.800, .210), (.835, .225), (.850, .300), (.855, .340), (.868, .450), (.875, .570), (.875, .585), (.868, .710), (.846, .795), (.792, .872), (.704, .934), (.400, .958), (0, .966)]),
    (-1.6, [(.780, .215), (.830, .226), (.840, .312), (.828, .340), (.838, .450), (.846, .585), (.840, .600), (.838, .690), (.824, .785), (.782, .862), (.664, .958), (.400, .972), (0, .978)]),
    (-1.9, [(.760, .215), (.828, .226), (.840, .316), (.828, .342), (.832, .450), (.838, .580), (.814, .606), (.808, .690), (.798, .770), (.757, .855), (.632, .950), (.400, .964), (0, .970)]),
    (-2.1, [(.740, .215), (.820, .226), (.832, .318), (.820, .345), (.824, .450), (.826, .578), (.800, .604), (.794, .680), (.780, .765), (.737, .858), (.587, .930), (.400, .943), (0, .948)]),
]
CREASES = (3, 5, 6, 11)
NOSE = [(.170, 2.200), (.185, 2.222), (.215, 2.225), (.240, 2.215), (.262, 2.195), (.290, 2.178), (.340, 2.175), (.385, 2.195), (.405, 2.222), (.430, 2.232), (.470, 2.232), (.495, 2.215),
        (.508, 2.180), (.520, 2.140), (.560, 2.128), (.600, 2.118), (.625, 2.108), (.640, 2.096), (.665, 2.075), (.690, 2.050)]
TAIL = [(.210, -2.225), (.230, -2.242), (.300, -2.245), (.325, -2.238), (.360, -2.222), (.420, -2.232), (.485, -2.238), (.500, -2.245), (.560, -2.244), (.600, -2.235), (.625, -2.205),
        (.645, -2.175), (.700, -2.170), (.800, -2.168), (.860, -2.155), (.905, -2.135), (.932, -2.118), (.948, -2.095)]

# --- habitacle : lignes du côté gauche en (x, y, z), triangulées entre les photos
MONTANT = [(.712, .892, .905), (.698, .934, .815), (.682, .980, .740), (.660, 1.032, .655), (.638, 1.084, .572), (.610, 1.135, .486), (.585, 1.186, .400), (.565, 1.243, .305),
           (.545, 1.276, .230), (.514, 1.292, .172)]  # bord du pare-brise
PORTE_HAUT = [(.745, .881, .730), (.733, .924, .683), (.717, .968, .628), (.702, 1.012, .570), (.684, 1.055, .508), (.663, 1.098, .440), (.643, 1.140, .372), (.618, 1.180, .292),
              (.597, 1.220, .210), (.587, 1.250, .135)]  # haut du cadre de vitre, montant
GOUTTIERE = [(.587, 1.250, .135), (.580, 1.276, .045), (.572, 1.292, -.050), (.565, 1.304, -.170), (.557, 1.311, -.290), (.549, 1.317, -.420), (.541, 1.319, -.600), (.535, 1.318, -.700),
             (.531, 1.309, -.780), (.530, 1.294, -.846)]
CUSTODE_AR = [(.530, 1.294, -.846), (.545, 1.262, -.920), (.562, 1.226, -.985), (.584, 1.190, -1.045), (.613, 1.145, -1.095), (.643, 1.095, -1.140), (.668, 1.052, -1.175),
              (.692, 1.005, -1.215), (.712, .960, -1.242), (.728, .912, -1.250)]
CEINTURE = [(.745, .881, .730), (.755, .882, .450), (.760, .885, .100), (.759, .889, -.250), (.754, .892, -.503), (.748, .898, -.800), (.738, .904, -1.050), (.728, .909, -1.250)]
RAIL = [(.514, 1.292, .172), (.490, 1.322, .090), (.470, 1.345, -.030), (.455, 1.360, -.180), (.447, 1.368, -.330), (.442, 1.372, -.470), (.440, 1.370, -.650), (.444, 1.358, -.820),
        (.456, 1.338, -.930), (.477, 1.313, -1.008)]  # jonc de toit
LUNETTE_BORD = [(.477, 1.313, -1.008), (.500, 1.290, -1.052), (.512, 1.255, -1.116), (.530, 1.204, -1.193), (.549, 1.152, -1.266), (.570, 1.100, -1.338), (.593, 1.050, -1.407),
                (.614, .983, -1.494)]
EPAULE = [(.728, .912, -1.250), (.715, .922, -1.330), (.680, .945, -1.420), (.625, .962, -1.510)]  # pied du montant arrière, posé sur l'aile
PB_BAS = [(0, .905, 1.070), (.150, .905, 1.066), (.300, .904, 1.052), (.450, .902, 1.025), (.570, .899, .985), (.660, .895, .940), (.712, .892, .905)]
PB_HAUT = [(0, 1.320, .245), (.120, 1.319, .243), (.250, 1.315, .236), (.380, 1.307, .218), (.460, 1.299, .196), (.514, 1.292, .172)]
LU_HAUT = [(0, 1.330, -1.090), (.120, 1.330, -1.089), (.250, 1.327, -1.082), (.370, 1.321, -1.055), (.430, 1.317, -1.030), (.477, 1.313, -1.008)]
LU_BAS = [(0, .975, -1.690), (.150, .975, -1.685), (.300, .975, -1.665), (.450, .976, -1.620), (.550, .979, -1.555), (.614, .983, -1.494)]
AXE_PB = [(0, .905, 1.070), (0, 1.020, .820), (0, 1.125, .606), (0, 1.193, .482), (0, 1.270, .335), (0, 1.320, .245)]
AXE_TOIT = [(0, 1.320, .245), (0, 1.336, .150), (0, 1.355, .030), (0, 1.371, -.100), (0, 1.383, -.250), (0, 1.390, -.450), (0, 1.388, -.650), (0, 1.381, -.800), (0, 1.362, -.950), (0, 1.330, -1.090)]
AXE_LU = [(0, 1.330, -1.090), (0, 1.245, -1.272), (0, 1.172, -1.397), (0, 1.094, -1.522), (0, .975, -1.690)]
PIED = ((-.422, 1.283), (-.470, .930)), ((-.455, 1.283), (-.555, .930))  # montant central noir : bord avant et arrière, (z, y) en haut et en bas


def plan(x, front):
    """Galbe de la face avant ou arrière en plan ; les coins viennent de CORNERS."""
    return (.27 if front else .14) * x * x


# Coins : serrés à la lame et au bouclier arrière, très fuyants à hauteur d'optiques et de feux
CORNERS = ((lambda y: float(np.interp(y, [.24, .33], [.30, .38])), .840), (lambda y: float(np.interp(y, [.32, .40, .56, .66], [.28, .32, .32, .42])), .828))
SHELL = Shell(KEEL, CREASES, (6, 5, 5, 5, 10, 8, 4, 8, 8, 8, 8, 9), NOSE, TAIL, ((.170, .690), (.210, .948)), plan, ((1.80, 1.45), (-1.90, -1.50)), arch=.365, corners=CORNERS)
front_z, rear_z = SHELL.front_z, SHELL.rear_z


TOIT, NOIR, TISSU, GRIS, ROUGE = (.40, .40, .38), (.020, .020, .022), (.060, .062, .067), (.034, .034, .037), (.50, .022, .028)  # teintes de l'habitacle


def cabin(b):
    """Pavillon tendu entre les lignes relevées : toit, montants et vitres transparentes dans leurs joints noirs."""
    M, A, T, L, K = 31, 33, 37, 33, 9  # points en travers, et en long : pare-brise, toit, lunette ; bandes
    wind = coons(along(PB_BAS, M), along(PB_HAUT, M), along(AXE_PB, A), along(MONTANT, A))
    roof = coons(along(PB_HAUT, M), along(LU_HAUT, M), along(AXE_TOIT, T), along(RAIL, T))
    back = coons(along(LU_HAUT, M), along(LU_BAS, M), along(AXE_LU, L), along(LUNETTE_BORD, L))
    front = band(along(MONTANT, A), along(PORTE_HAUT, A), .009, K)
    rail = band(along(RAIL, T), along(GOUTTIERE, T), .012 - .003 * np.exp(-np.arange(T) / 5), K)
    foot = np.r_[along(CUSTODE_AR, L * 3 // 5), along(EPAULE, L - L * 3 // 5 + 1)[1:]]
    rear = band(along(LUNETTE_BORD, L), foot, .012 + .005 * np.sin(np.pi * np.linspace(0, 1, L)), K + 4)
    top = np.r_[along(PORTE_HAUT, A), along(GOUTTIERE, T)[1:], along(CUSTODE_AR, 24)[1:]]
    belt = np.array(CEINTURE)[::-1]

    sunk = lambda g, row, d: np.stack([g[row] + d, g[row]])  # bord prolongé sous la tôle
    shell = [roof, front, rail, rear, sunk(front, 0, [0, -.06, 0]), sunk(rear, -1, [0, -.06, 0]), sunk(np.swapaxes(rear, 0, 1), -1, [-.01, -.05, 0])]
    skin(b, "pavillon", shell, b.BODY)["tex"] = b.CARTEX
    skin(b, "habitacle", [wind, back, roof, front, rail, rear], b.BODY)  # gabarit complet pour `above`, retiré à la fin
    I.headliner(b, [roof, front[2:], rail, rear[:-7]], TOIT, .015)

    # Pare-brise et lunette : sérigraphie noire au bord, verre légèrement en retrait
    for grid, pane_ in ((wind, inset(wind, .055, .030, .030)), (back, inset(back, .024, .040, .032))):
        outer, inner = (I.frame(lift(grid, h), lift(pane_, h)) for h in (.0012, -.0150))
        rim = [np.stack([lift(pane_, .0012)[k], lift(pane_, -.0150)[k]]) for k in ((0, slice(None)), (-1, slice(None)), (slice(None), -1))]
        skin(b, "joint_vitre", [*outer, *inner, *rim, sunk(lift(grid, .0012), 0 if grid is wind else -1, [0, -.05, .02 if grid is wind else -.02])], b.PLASTIC, NOIR, 50)
        skin(b, "vitre", [lift(pane_, -.0015)], b.VITRE, (.02, .032, .03), 50)
    sides(b, top, belt)
    for s in (1, -1):  # joncs de toit et de pare-brise, coins bas de la lunette bouchés
        x, y, z = LU_BAS[-1]
        b.rbox("joint_coin", (s * (x - .002), y - .0195, z), (.032, .034, .031), b.PLASTIC, NOIR, .010)
        for line, r in ((RAIL, .0032), (MONTANT, .0036)):
            p = along(line, 40) * [s, 1, 1]
            tube(b, "jonc", p, r, b.PLASTIC, NOIR, 6)
        # Garniture du montant central, vue de l'intérieur
        sweep(b, "montant", [[(s * (x - o), y, z + d) for o, d in ((.020, .062), (.040, .050), (.040, -.050), (.020, -.062))]
                             for x, y, z in ((.573, 1.285, -.440), (.660, 1.130, -.465), (.735, .905, -.505))], b.HABITACLE, (.075, .075, .078))


def tube(b, name, points, r, mat, color, n=10):
    """Tuyau de rayon r (ou un rayon par point) le long d'une suite de points."""
    p = np.asarray(points, float)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    u = np.cross(d[0], (0, 1, 0) if abs(d[0][1]) < .8 else (1, 0, 0))
    rings = []
    for q, t, k in zip(p, d, np.broadcast_to(r, len(p))):
        u = u - t * (u @ t)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        rings.append([tuple(q + k * (np.cos(a) * u + np.sin(a) * v)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)])
    return sweep(b, name, rings, mat, color, 60)


def side_x(top, belt):
    """x de la vitre latérale en (y, z), avec son léger galbe."""
    order = np.argsort(top[:, 2])

    def f(y, z):
        tz, bz = np.interp(z, top[order, 2], top[order, 1]), np.interp(z, belt[:, 2], belt[:, 1])
        v = np.clip((tz - y) / np.maximum(tz - bz, 1e-6), 0, 1)
        xt, xb = np.interp(z, top[order, 2], top[order, 0]), np.interp(z, belt[:, 2], belt[:, 0])
        return xt * (1 - v) + xb * v + .012 * ((tz - bz) / .37) ** 2 * 4 * v * (1 - v)
    return f


def sides(b, top, belt):
    """Vitres de porte et de custode dans un cadre noir d'un seul tenant."""
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon
    f = side_x(top, belt)
    panes = [pane(top, belt, z0, z1) for z0, z1 in ((None, PIED[0]), (PIED[1], None))]
    loops = [np.r_[top, along(CEINTURE[::-1], 40)[1:-1]]] + [np.r_[g[0], g[1:, -1], g[-1, -2::-1], g[-2:0:-1, 0]] for g in panes]
    loops = [q[np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > 4e-4] for q in loops]
    flat = np.concatenate(loops)
    tris = tessellate_polygon([[Vector((z, y, 0)) for _, y, z in q] for q in loops])

    def moved(p, h):
        y, z = p[..., 1], p[..., 2]
        n = np.stack([np.ones_like(y), -(f(y + .004, z) - f(y - .004, z)) / .008, -(f(y, z + .004) - f(y, z - .004)) / .008], -1)
        n[..., 1:] = np.clip(n[..., 1:], -.8, .8)
        return p + n / np.linalg.norm(n, axis=-1)[..., None] * h
    for s in (1, -1):
        for h, mat, color in ((.0015, b.PLASTIC, NOIR), (-.0160, b.HABITACLE, NOIR)):
            q = moved(flat, h)
            ob = b.to_object("cadre_vitre", [(s * x, y - b.RIDE, z) for x, y, z in q], [tuple(t) for t in tris], mat)
            ob["color"] = color
            b.shade(ob, 50)
        rims = [np.stack([moved(np.r_[q, q[:1]], .0015), moved(np.r_[q, q[:1]], -.0160)]) * [s, 1, 1] for q in loops[1:]]
        skin(b, "joint_vitre", rims, b.PLASTIC, NOIR, 50, False)
        # Filet du joint, en relief autour de chaque vitre
        for q in loops[1:]:
            tube(b, "levre", moved(np.r_[q, q[:1]], .0010)[::2] * [s, 1, 1], .0022, b.PLASTIC, NOIR, 6)
        skin(b, "vitre", [moved(g, -.0035) * [s, 1, 1] for g in panes], b.VITRE, (.02, .032, .03), 50, False)


def pane(top, belt, z0, z1, gap=.022, sill=.030):
    """Verre d'une porte ou d'une custode, rang par rang ; z0, z1 : bords inclinés, ou la ligne du cadre."""
    order = np.argsort(top[:, 2])
    roof_y = lambda z: np.interp(z, top[order, 2], top[order, 1])
    belt_y = lambda z: np.interp(z, belt[:, 2], belt[:, 1])
    f = side_x(top, belt)
    zs = np.linspace(-1.249, .729, 1400)
    line = roof_y(zs) - gap * np.sqrt(1 + np.minimum(np.gradient(roof_y(zs), zs) ** 2, 9))  # cadre, en retrait
    peak = zs[line.argmax()]
    lean = lambda e, y: np.interp(y, [e[1][1], e[0][1]], [e[1][0], e[0][0]])
    ahead_, behind = zs >= peak, zs <= peak
    front = (lambda y: np.interp(y, line[ahead_][::-1], zs[ahead_][::-1])) if z0 is None else lambda y: lean(z0, y)
    rear = (lambda y: np.interp(y, line[behind], zs[behind])) if z1 is None else lambda y: lean(z1, y)
    high = np.interp(lean(z1 or z0, 1.283), zs, line) - .0005
    low = belt_y(-.3) + sill
    rows = []
    for t in np.linspace(0, 1, 34):
        y = low + (high - low) * (1 - (1 - t) ** 1.5)
        z = np.linspace(front(y), rear(y), 30)
        yy = np.maximum(y, belt_y(z) + sill) if t < .12 else np.full(30, y)
        rows.append(np.stack([f(yy, z), yy, z], 1))
    return np.array(rows)


# --- dessin : contours relevés, côté gauche, en (x, y) ou (z, y)
# Optiques : (bord bas, bord haut) de chaque glace, de l'intérieur de la voiture vers l'aile
PHARE = ([(.354, .528), (.440, .5305), (.578, .534), (.652, .537)], [(.393, .617), (.442, .630), (.542, .646), (.617, .654), (.645, .655)])
VEILLEUSE = ([(.655, .537), (.722, .545), (.750, .551), (.757, .556)], [(.648, .655), (.675, .656), (.710, .652), (.738, .644), (.757, .628)])
CLIGNO = ([(.624, .401), (.700, .401), (.770, .402), (.782, .409)], [(.604, .449), (.700, .452), (.770, .454), (.783, .448)])
FEUX_BLANCS = [([(.373, .648), (.505, .648)], [(.373, .703), (.505, .7075)]), ([(.508, .648), (.600, .648), (.735, .652)], [(.508, .708), (.660, .711), (.722, .711)])]
FEUX_ROUGES = [([(.373, .706), (.505, .7105)], [(.382, .778), (.426, .800), (.505, .808)]), ([(.508, .711), (.660, .714), (.720, .714)], [(.508, .808), (.658, .811), (.711, .807)])]
FEU_AILE = ([(.738, .652), (.752, .658), (.764, .676)], [(.714, .806), (.741, .785), (.760, .745), (.766, .712)])
CALANDRE = [(0, .636), (.180, .635), (.318, .630), (.326, .612), (.324, .585), (.308, .553), (.278, .535), (.225, .528), (.110, .525), (0, .524)]
BOUCHE = [(0, .456), (.300, .456), (.440, .454), (.420, .418), (.400, .386), (.359, .322), (.325, .272), (.200, .264), (0, .262)]
PRISE = [(.612, .390), (.777, .395), (.772, .378), (.757, .357), (.728, .322), (.678, .300), (.614, .295)]
CACHE = (.495, .352, .084)  # cache rond des antibrouillards : centre et rayon
FENTES = [[(.366, 1.752), (.374, 1.767), (.392, 1.768), (.458, 1.742), (.471, 1.728), (.468, 1.590), (.460, 1.572), (.442, 1.572), (.374, 1.597), (.363, 1.612)],
          [(.503, 1.720), (.511, 1.733), (.528, 1.732), (.594, 1.706), (.606, 1.692), (.601, 1.558), (.592, 1.543), (.574, 1.544), (.509, 1.566), (.499, 1.580)]]  # ouïes du capot, en (x, z)
JOINT_CAPOT = [(2.005, .690), (1.942, .686), (1.843, .680), (1.722, .680), (1.591, .682), (1.476, .692), (1.360, .708), (1.200, .720), (1.000, .722), (.925, .728)]
PORTE = [(.797, .884), (.826, .805), (.852, .725), (.860, .631), (.858, .551), (.856, .417), (.841, .319), (.825, .285), (.700, .279), (-.440, .279), (-.490, .290), (-.513, .319),
         (-.538, .442), (-.545, .569), (-.545, .680), (-.535, .796), (-.500, .895)]
PLAQUE_AR = [(0, .489), (.236, .488), (.252, .478), (.255, .345), (.246, .333), (0, .331)]
TRAPPE = [(-1.623, .708), (-1.643, .728), (-1.616, .840), (-1.600, .853), (-1.470, .853), (-1.444, .836), (-1.460, .730), (-1.478, .710)]  # trappe à essence
ROSE, ARGENT = (.52, .10, .19), (.80, .81, .83)


def whole(half):
    """Contour entier d'après sa moitié gauche, axe compris aux deux bouts."""
    return half + [(-x, y) for x, y in half[-2:0:-1]]


def subtract(b, ob, *parts):
    """Retranche des volumes disjoints de la caisse ; la découpe exacte échoue parfois : on décale à peine."""
    volume = lambda: sum(q.area * q.normal.dot(q.center) for q in ob.data.polygons)
    saved, before = ob.data.copy(), volume()
    for part in parts:
        b.outward(part)
    cut = parts[0]
    if len(parts) > 1:
        b.bpy.ops.object.select_all(action="DESELECT")
        for part in parts:
            part.select_set(True)
        b.bpy.context.view_layer.objects.active = cut
        b.bpy.ops.object.join()
    for nudge in (0, .0007, -.0011, .0017, -.0023):
        cut.location = (nudge, nudge, nudge)
        b.bpy.context.view_layer.update()
        b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
        if .7 * before < volume() < before - 1e-7:
            break
        ob.data = saved.copy()
    else:
        raise RuntimeError("découpe impossible : " + cut.name)
    b.bpy.data.objects.remove(cut)


def carve(b, ob, outline, floor, face=None, deep=.05):
    """Ouverture de contour quelconque dans la caisse ; avec `face`, un fond noir commence à `deep` sous la tôle."""
    side = 1 if floor > 0 else -1
    subtract(b, ob, sweep(b, "creux", [[(x, y, z) for x, y in outline] for z in (floor, floor + side * .5)], b.PLASTIC, b.DARK))
    if face:
        mx, my = np.mean(outline, 0)
        wide = [(x + .002 * np.sign(x - mx), y + .002 * np.sign(y - my)) for x, y in outline]
        sweep(b, "fond", [[(x, y, floor - side * .002) for x, y in wide], [(x, y, face(x, y) - side * deep) for x, y in wide]], b.PLASTIC, (.012, .012, .014))


def true_normals(b, ob, ref):
    """Rend à la tôle percée les normales de la caisse d'origine : les découpes ne se voient plus dans les reflets."""
    from mathutils.bvhtree import BVHTree
    from mathutils.interpolate import poly_3d_calc
    ref.calc_loop_triangles()
    tree = BVHTree.FromPolygons([v.co for v in ref.vertices], [t.vertices for t in ref.loop_triangles])
    tris, before, now = ref.loop_triangles, ref.corner_normals, ob.data.corner_normals
    out = [tuple(n.vector) for n in now]
    for q in ob.data.polygons:
        for l in q.loop_indices:
            p = ob.data.vertices[ob.data.loops[l].vertex_index].co.lerp(q.center, .02)
            at, _, k, far = tree.find_nearest(p, .004)
            if at is None or tris[k].normal.dot(q.normal) < .93:
                continue
            w = poly_3d_calc([ref.vertices[v].co for v in tris[k].vertices], at)
            n = sum((before[j].vector * e for j, e in zip(tris[k].loops, w)), at * 0)
            out[l] = tuple(n.normalized())
    ob.data.normals_split_custom_set(out)


def hits(b, points, view):
    """Points d'un tracé posés sur la tôle, et leurs normales. view : "gauche"/"droite" (z, y), "dessus" (x, z), "face"/"dos" (x, y)."""
    ob, out = b.bpy.data.objects["caisse"], []
    for u, v in points:
        o, d = {"gauche": ((2, v, u), (-1, 0, 0)), "droite": ((-2, v, u), (1, 0, 0)), "dessus": ((u, 2, v), (0, -1, 0)), "face": ((u, v, 3), (0, 0, -1)), "dos": ((u, v, -3), (0, 0, 1))}[view]
        ok, at, n, _ = ob.ray_cast(b.to_bl((o[0], o[1] - b.RIDE, o[2])), b.to_bl(d))
        if ok:
            out.append((*b.from_bl(at), *b.from_bl(n)))
    return np.array(out) + [0, b.RIDE, 0, 0, 0, 0]


def dense(points, step=.022, close=False):
    """Suite de points resserrée à `step` mètres, coins à peine arrondis."""
    p = np.array(points + points[:1] if close else points, float)
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.linspace(0, at[-1], int(at[-1] / step) + 2)
    return np.stack([np.interp(q, at, p[:, k]) for k in range(p.shape[1])], 1)


def groove(b, path, w=.0036, d=.0050, close=False):
    """Coin étroit qui suit `path` (points et normales de `hits`) : la rainure d'un joint de tôle."""
    path = path[:-1] if close else path
    p, n = path[:, :3], path[:, 3:]
    for _ in range(2):
        n = n + np.roll(n, 1, 0) + np.roll(n, -1, 0) if close else np.r_[n[:1], n[:-2] + n[1:-1] * 2 + n[2:], n[-1:]]
        n = n / np.linalg.norm(n, axis=1)[:, None]
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0) if close else np.gradient(p, axis=0)
    c = np.cross(t, n)
    c /= np.linalg.norm(c, axis=1)[:, None]
    rings = [[tuple(q + e * w * k + m * h) for k, h in ((-1.3, .004), (1.3, .004), (.14, -d), (-.14, -d))] for q, m, e in zip(p, n, c)]
    if not close:
        return sweep(b, "rainure", rings, b.PLASTIC, b.DARK)
    k = len(rings)
    verts = [(x, y - b.RIDE, z) for r in rings for x, y, z in r]
    return b.to_object("rainure", verts, [(i * 4 + j, i * 4 + (j + 1) % 4, (i + 1) % k * 4 + (j + 1) % 4, (i + 1) % k * 4 + j) for i in range(k) for j in range(4)], b.PLASTIC)


def seams(b, body):
    """Joints de tôle creusés : portes, capot, malle, pare-chocs, jupes et trappe à essence."""
    one = []
    line = lambda view, pts, **k: one.append(groove(b, hits(b, dense(pts, close=k.get("close", False)), view), **k))

    def turn(s, side, y, way):
        """Suite d'un pli de bouclier sur le flanc, de l'aplomb de x = .74 au passage de roue."""
        start = hits(b, [(s * .740, y)], "face" if way > 0 else "dos")[0][2]
        return hits(b, dense([(start - way * .015, y), (way * 1.700, y)]), side)
    for s, side in ((1, "gauche"), (-1, "droite")):
        line(side, PORTE)
        line("dessus", [(s * x, z) for z, x in JOINT_CAPOT[2:]])
        line(side, [(1.80, .550), (1.72, .5555), (1.655, .560)], w=.003)
        line(side, [(-1.655, .5945), (-1.90, .598), (-2.02, .600)], w=.003)
        line(side, [(-.251, .184), (-.251, .274)], w=.003)
        line("dessus", [(s * .600, -1.80), (s * .606, -1.68), (s * .613, -1.56), (s * .614, -1.520)], w=.003)
        line("dos", [(s * .561, .818), (s * .569, .879), (s * .574, .915)], w=.003)
        for x0, y in ((.268, .497), (.455, .328)):  # plis du bouclier arrière, jusqu'au passage de roue
            one.append(groove(b, np.r_[hits(b, dense([(s * x0, y), (s * .740, y)]), "dos"), turn(s, side, y, -1)], .003, .0035))
    lip = hits(b, dense([(.740, .221), (-.740, .221)]), "face")
    one.append(groove(b, np.r_[turn(1, "gauche", .221, 1)[::-1], lip, turn(-1, "droite", .221, 1)], .0028, .004))
    line("droite", TRAPPE, w=.0022, d=.003, close=True)
    mark = b.bpy.data.materials.new
    for name in ("tole", "joint"):
        body.data.materials.append(mark(name))
    from mathutils.bvhtree import BVHTree
    skin_ = BVHTree.FromPolygons([v.co for v in body.data.vertices], [q.vertices for q in body.data.polygons])
    subtract(b, body, *one)
    for q in body.data.polygons:  # le fond des rainures devient noir, voir `undercoat`
        q.material_index = int(skin_.find_nearest(q.center)[3] > .0009)


def pockets(b, body):
    """Creux des poignées de porte."""
    outline = [(-.262, .729), (-.418, .729), (-.434, .742), (-.436, .772), (-.422, .788), (-.262, .789), (-.254, .776), (-.254, .742)]
    subtract(b, body, *(sweep(b, "creux", [[(s * x, y, z) for z, y in outline] for x in (flank(.758, -.34) - .017, 1.0)], b.PLASTIC, b.DARK) for s in (1, -1)))


def mesh(b, lines, outline, face, deep, w, color, thick=0):
    """Grillage au fond d'une ouverture, `thick` en profondeur ; lines : segments ((x, y), (x, y)), coupés au contour."""
    verts, faces = [], []
    for p, q in lines:
        p, q = np.array(p, float), np.array(q, float)
        d = q - p
        long = np.hypot(*d)
        o = np.array([-d[1], d[0]]) / long * w / 2
        pts = [p + d * t for t in np.linspace(0, 1, max(int(long / .03), 1) + 1)]
        for a, c in zip(pts, pts[1:]):
            if inside(a, outline) and inside(c, outline):
                k = len(verts)
                verts += [(x, y - b.RIDE, face(x, y) - deep) for x, y in (a - o, c - o, c + o, a + o)]
                faces.append((k, k + 1, k + 2, k + 3))
                if thick:
                    verts += [(x, y, z - thick) for x, y, z in verts[k:]]
                    faces += [(k, k + 1, k + 5, k + 4), (k + 3, k + 2, k + 6, k + 7)]
    ob = b.to_object("grillage", verts, faces, b.PLASTIC)
    ob["color"] = color


def frame(b, name, outline, face, profile, mat, color, top=1.0):
    """Encadrement saillant d'une ouverture ; profile : (écart vers l'extérieur, saillie) ; `top` : largeur du bord haut."""
    p = np.array(outline + outline[:1], float)
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.linspace(0, at[-1], 121)
    p = np.stack([np.interp(q, at, p[:, k]) for k in (0, 1)], 1)[:-1]
    for _ in range(3):  # angles adoucis
        p = (np.roll(p, 1, 0) + 2 * p + np.roll(p, -1, 0)) / 4
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
    n *= np.sign((n * (p - p.mean(0))).sum())
    rings = []
    for (x, y), (nx, ny) in zip(p, n):
        k = 1 - (1 - top) * max(ny, 0)
        rings.append([(x + nx * o * k, y + ny * o * k, face(x + nx * o * k, y + ny * o * k) + h) for o, h in profile])
    sweep(b, name, rings + rings[:1], mat, color, 40)


def flank(y, z):
    """Demi-largeur de la caisse à cette hauteur."""
    p = SHELL.net(-z)
    return float(np.interp(y, p[3:11, 1], p[3:11, 0]))


def mirror(b, s):
    """Rétroviseur rectangulaire arrondi, posé sur un pied triangulaire au coin de la vitre."""
    rounded(b, "retro", s, [(.938, .986, .474, .030, .020), (.934, .986, .476, .042, .032), (.922, .986, .481, .048, .044), (.895, .985, .489, .051, .052), (.860, .983, .500, .051, .056),
                            (.825, .980, .512, .049, .056), (.798, .976, .522, .044, .050), (.783, .972, .529, .034, .038), (.776, .969, .533, .016, .018)], .42, b.PAINT, (1, 1, 1))
    rounded(b, "retro_pied", s, [(.850, .952, .520, .016, .040), (.820, .947, .535, .028, .054), (.795, .938, .556, .036, .068), (.772, .926, .580, .038, .080), (.752, .915, .602, .032, .084),
                                 (.736, .905, .618, .016, .070)], .60, b.PAINT, (1, 1, 1))
    glass = [[(s * x, .984 - h, z + .003), (s * x, .984 + h, z + .003), (s * x, .984 + h, z - .004), (s * x, .984 - h, z - .004)]
             for x, h, z in ((.800, .030, .4740), (.808, .038, .4690), (.908, .036, .4385), (.916, .029, .4360))]
    sweep(b, "retro_glace", glass, b.CHROME, (.70, .75, .80))


def grip(b, s):
    """Poignée : palette bombée au-dessus de sa fente, serrure ronde au bout."""
    rings = []
    for z in np.linspace(-.268, -.402, 21):
        t = abs(z + .335) / .067
        tall = .019 * (1 - .55 * max(t - .72, 0) / .28)
        x = flank(.766, z)
        rings.append([(s * (x + o), .766 + tall * k, z) for k, o in ((-1, -.006), (-1, .004), (-.6, .0075), (.2, .0070), (.8, .0045), (1, .0005), (1, -.006))])
    sweep(b, "poignee", rings, b.PAINT, (1, 1, 1), 40)
    b.lathe("serrure", [(r, s * h) for r, h in ((.012, -.006), (.012, .002), (.009, .0035), (0, .0035))], (s * flank(.764, -.419), .764, -.419), "x", b.METAL, (.45, .45, .47), 20)


def glass(b, low, high, front=True, n=60, m=15, stand=.004):
    """Grille d'une glace d'optique, côté gauche, posée sur la tôle ; plus droite que le capot en haut, pour rester pleine."""
    low, high = (along([(x, y, 0) for x, y in e], n) for e in (low, high))
    v = np.linspace(0, 1, m)[None, :, None]
    grid = low[:, None] * (1 - v) + high[:, None] * v
    ob = b.bpy.data.objects["caisse"]
    side = 1 if front else -1
    for row in grid:
        z = []
        for x, y, _ in row:
            ok, at, _, _ = ob.ray_cast(b.to_bl((x, y - b.RIDE, side * 3)), b.to_bl((0, 0, -side)))
            z.append(-at[1])
        z, y = np.array(z), row[:, 1]
        if front:
            k = m // 3
            z = np.maximum(z, z[k] - np.maximum(y - y[k], 0) * .45)
        row[:, 2] = z + side * stand
    return grid


def optic(b, s, grid, deep, tint, back, ribs=0, facets=None, bulbs=()):
    """Optique complète : joint, cuvette, ampoules et glace. back : (matière, couleur) du fond ; ribs : pas des stries de la glace ;
    facets : (colonnes, rangs) des facettes du fond ; bulbs : (u, v, rayon, matière, couleur)."""
    n, m = grid.shape[:2]
    side = 1 if grid[0, 0, 2] > 0 else -1
    normal = np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)).reshape(-1, 3).mean(0)
    normal *= side * np.sign(normal[2]) / np.linalg.norm(normal)
    flip = np.array([s, 1, 1])
    front = grid
    if ribs:
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(grid[:, m // 2], axis=0), axis=1))]
        fine = np.linspace(0, at[-1], int(at[-1] / ribs * 6) + 1)
        front = pchip(at, grid)(fine) + normal * (.0009 * np.abs(np.sin(np.pi * fine / ribs)))[:, None, None]
    skin(b, "glace", [front * flip], b.VERRE, tint, 60, False)
    u, v = np.linspace(-1, 1, n)[:, None], np.linspace(-1, 1, m)[None]
    bowl = lambda a, c: .007 + deep * (1 - np.abs(a) ** 2.6) * (1 - np.abs(c) ** 2.6)
    cup = grid - normal * bowl(u, v)[..., None]
    if facets:
        i, j = (np.unique(np.linspace(0, k - 1, q + 1).round().astype(int)) for k, q in zip((n, m), facets))
        cup = cup[i][:, j]
    skin(b, "cuvette", [cup * flip], *back, 4 if facets else 50, False)
    if back[1] == (.62, .045, .05):  # bande lumineuse du feu rouge, au milieu de la cuvette
        i, j = slice(n // 8, n - n // 8), slice(m // 4, m - m // 4)
        bar = (grid - normal * (.004 + .55 * bowl(u, v))[..., None])[i, j]
        rim = np.concatenate([bar[:, 0], bar[-1, 1:], bar[-2::-1, -1], bar[0, -2::-1]])
        skin(b, "feu_rouge", [bar * flip, np.stack([rim, rim - normal * .008]) * flip], b.BRAKE, (.55, .010, .012), 40, False)
    edge = np.concatenate([grid[:, 0], grid[-1, 1:], grid[-2::-1, -1], grid[0, -2::-1]]) * flip
    skin(b, "joint_optique", [np.stack([edge + normal * flip * .0012, edge - normal * flip * .018])], b.PLASTIC, (.05, .05, .055), both=False)
    tube(b, "joint_optique", edge[::2], .0015, b.PLASTIC, NOIR, 6)
    for p, q, r, mat, color in bulbs:
        i, j = int((p + 1) / 2 * (n - 1)), int((q + 1) / 2 * (m - 1))
        c = (grid[i, j] - normal * (bowl(p, q) - .001)) * flip
        axis = normal * flip
        w = np.cross(axis, (0, 1, 0))
        w /= np.linalg.norm(w)
        h = np.cross(w, axis)
        prof = ((1.5, 0), (1.45, .35), (1.0, .45), (1.0, 1.1), (.90, 1.55), (.62, 1.9), (.25, 2.05), (.02, 2.08))
        sweep(b, "ampoule", [[tuple(c + r * k * (np.cos(a) * w + np.sin(a) * h) + axis * r * e) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)] for k, e in prof[2:]], mat, color, 60)
        sweep(b, "douille", [[tuple(c + r * k * (np.cos(a) * w + np.sin(a) * h) + axis * r * e) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)] for k, e in prof[:3]], b.CHROME, (.6, .6, .62), 60)


def lamps(b, body):
    """Phares, clignotants et feux arrière : relevé des glaces sur la tôle, creusement, puis pièces."""
    clear, white, lamp = (.90, .93, .95), (.95, .96, .97), (1, .97, .86)
    chrome, red = (b.CHROME, (.86, .87, .90)), (b.CHROME, (.62, .045, .05))
    amber = (b.OPTIQUE, (.86, .27, .03))
    jobs = [(glass(b, *PHARE), .062, clear, chrome, .0085, (16, 7), ((-.02, .0, .0115, b.GLOW, lamp),)),
            (glass(b, *VEILLEUSE, n=40), .042, clear, chrome, 0, (7, 6), ((-.1, 0, .0075, b.GLOW, lamp),)),
            (glass(b, *CLIGNO, n=60), .014, (.92, .26, .04), amber, .0075, None, ())]
    jobs += [(glass(b, *e, front=False, n=40), .030, clear, (b.OPTIQUE, white) if k else chrome, .0105, (6, 4), ((0, 0, .0085, b.CHROME, (.9, .9, .9)),)) for k, e in enumerate(FEUX_BLANCS)]
    jobs += [(glass(b, *e, front=False, n=40), .026, (.40, .010, .014), red, .0125, (7, 5), ()) for e in FEUX_ROUGES]
    jobs += [(glass(b, *FEU_AILE, front=False, n=36), .018, (.40, .010, .014), red, .0125, (5, 6), ())]
    ring = lambda *grids: [tuple(q) for q in np.concatenate([np.r_[grids[0][0, ::-1]], *(g[1:, 0] for g in grids), grids[-1][-1, 1:], *(g[-2::-1, -1] for g in grids[::-1])])[:, :2]]
    grids = [j[0] for j in jobs]
    cut = [tuple(q) for q in np.concatenate([grids[3][0, ::-1], grids[3][:, 0], grids[4][:, 0], grids[7][:, 0], grids[7][-1], grids[7][::-1, -1], grids[6][::-1, -1], grids[5][::-1, -1], grids[5][0, ::-1]])[:, :2]]
    for s in (1, -1):
        for outline, floor in ((ring(grids[0], grids[1]), 1.775), (ring(grids[2]), 1.880), (cut, -1.800)):
            q = np.array(outline)
            q = q[np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > 1e-3]
            carve(b, body, [(s * x, y) for x, y in q], floor)
        for job in jobs:
            optic(b, s, *job)
        # Répétiteur d'aile : socle, réflecteur ambre et glace bombée
        x = flank(.707, .967)
        for name, h, hy, hz, mat, color in (("repetiteur_joint", .0015, .0185, .0530, b.PLASTIC, NOIR), ("repetiteur", .004, .0150, .0490, b.OPTIQUE, (.60, .58, .52)), ("repetiteur_glace", .0085, .0160, .0500, b.VERRE, (.92, .92, .88))):
            rounded(b, name, s, [(x - .012, .707, .967, hy, hz), (x + h * .6, .707, .967, hy, hz), (x + h * .9, .707, .967, hy * .92, hz * .97), (x + h, .707, .967, hy * .6, hz * .85)], .35, mat, color)


def cover(b, s):
    """Cache rond d'antibrouillard, posé sur la barrette oblique, avec sa languette et ses lettres."""
    cx, cy, r = CACHE
    for name, prof, mat, color in (("cache_joint", ((1.035, -.030), (1.035, .0005), (.99, .001)), b.PLASTIC, NOIR),
                                   ("cache", ((1, -.020), (1, .005), (.985, .010), (.95, .0125), (.86, .0135), (.84, .0125), (.82, .0135), (.60, .0141), (.40, .0145), (.20, .0148), (.02, .0149)), b.PAINT, (1, 1, 1))):
        rings = []
        for k, h in prof:
            ring = []
            for a in np.linspace(0, 2 * np.pi, 73)[:-1]:
                tab = .012 * (1 - float(b.smooth(.24, .34, abs(a - np.pi / 2))))
                x, y = cx + (r + tab) * k * np.cos(a), cy + (r + tab) * k * np.sin(a)
                ring.append((s * x, y, base(x, y) + h))
            rings.append(ring)
        sweep(b, name, rings, mat, color, 40)
    letters(b, "STi", .040, .0022, lambda u, v, h: (s * cx + u + .22 * v, cy - .012 + v, base(abs(s * cx + u), cy - .012 + v) + .0144 + h), b.OPTIQUE, ROSE)


def letters(b, text, size, thick, place, mat, color, font="ariblk.ttf", space=1.0):
    """Inscription en relief : place(u, v, h) pose chaque point du texte, centré en u, sur la tôle."""
    curve = b.bpy.data.curves.new("texte", "FONT")
    curve.body, curve.size, curve.align_x, curve.space_character = text, size, "CENTER", space
    curve.font = b.bpy.data.fonts.load("C:/Windows/Fonts/" + font, check_existing=True)
    curve.extrude, curve.bevel_depth, curve.bevel_resolution, curve.resolution_u = thick / 2, thick * .22, 1, 4
    ob = b.bpy.data.objects.new("texte", curve)
    b.bpy.context.scene.collection.objects.link(ob)
    me = b.bpy.data.meshes.new_from_object(ob.evaluated_get(b.bpy.context.evaluated_depsgraph_get()))
    verts = [place(v.co.x, v.co.y, v.co.z + thick / 2) for v in me.vertices]
    out = b.to_object("inscription", [(x, y - b.RIDE, z) for x, y, z in verts], [tuple(q.vertices) for q in me.polygons], mat)
    out["color"] = color
    b.shade(out, 35)
    b.bpy.data.objects.remove(ob)


def base(x, y):
    """Plan du cache rond : la tôle du bouclier sans son galbe vertical."""
    cx, cy, r = CACHE
    up, down = SHELL.front_z(cx, cy + r), SHELL.front_z(cx, cy - r)
    return SHELL.front_z(x, cy) + max((up + down) / 2 - SHELL.front_z(cx, cy), 0) + (up - down) * (y - cy) / (2 * r)


def scoop(b):
    """Prise d'air du capot : bouche large aux joues évasées, quatre cloisons, dos fondu dans la tôle."""
    def ring(z, tall, w, foot, inner=0):
        pts = []
        for x, k in ((-foot, 0), (-w - .012, .55), (-w, .86), (-w + .022, 1), (-.12, 1.05), (0, 1.06), (.12, 1.05), (w - .022, 1), (w, .86), (w + .012, .55), (foot, 0)):
            x -= np.sign(x) * inner * 1.3
            pts.append((x, above(b, x, z) - .004 + inner + max(tall * k - 2 * inner, 0), z))
        return pts + [(x, y - (.012 if not inner else .001), z) for x, y, z in (pts[-1], pts[0])]
    rings = [ring(1.415, .044, .262, .292, .006), ring(1.476, .050, .272, .304, .006), ring(1.480, .053, .273, .306, .002), ring(1.478, .054, .274, .308)]
    for t in np.linspace(0, 1, 16)[1:]:
        z = 1.478 - .300 * t
        rings.append(ring(z, .054 * (1 - t ** 1.7), .274 - .030 * t, .308 - .040 * t))
    sweep(b, "ecope", rings, b.PAINT, (1, 1, 1), 40)
    dark = [(x, y, 1.418) for x, y, _ in ring(1.418, .044, .262, .292, .006)]
    sweep(b, "ecope_fond", [dark, [(x, y, 1.421) for x, y, _ in dark]], b.PLASTIC, (.012, .012, .014))
    for x in (-.156, -.052, .052, .156):
        b.rbox("ecope_cloison", (x, above(b, 0, 1.55) + .036, 1.446), (.007, .046, .056), b.PAINT, (1, 1, 1), .002)
    # Bavette devant la bouche
    lip = []
    for x in np.linspace(-.325, .325, 31):
        nose = 1.548 - .060 * abs(x / .325) ** 5
        lip.append([(x, above(b, x, z) + h, z) for z, h in ((1.44, -.006), (1.44, .006), (1.50, .0065), (nose - .008, .004), (nose, -.002), (nose - .01, -.008))])
    sweep(b, "ecope_bavette", lip, b.PAINT, (1, 1, 1), 40)


def louvre(b, s, outline):
    """Ouïe de capot : cadre arrondi et fond sombre légèrement creux."""
    top = lambda x, z: above(b, s * x, z)
    m = np.mean(outline, 0)
    ring = lambda k, h: [(s * (m[0] + (x - m[0]) * (1 + k / .052)), top(x, z) + h, m[1] + (z - m[1]) * (1 + k / .085)) for x, z in outline]
    sweep(b, "ouie_cadre", [ring(.009, -.004), ring(.007, .002), ring(.003, .0045), ring(0, .003), ring(-.002, .0005)], b.PAINT, (1, 1, 1), 50)
    disc = lambda q: [(s * x, top(x, z) + .0022, z) for x, z in (m + (np.array(p) - m) * q for p in outline)]
    sweep(b, "ouie", [disc(q) for q in (.99, .75, .5, .25, .02)], b.PLASTIC, (.02, .02, .022))
    verts, faces = [], []
    for d in (1, -1):  # grillage croisé
        for c in np.arange(-.14, .14, .016):
            p, q = [(m[0] + e, m[1] + c + d * e * 1.1) for e in (-.052, .052)]
            run = [np.array(p) + (np.array(q) - p) * t for t in np.linspace(0, 1, 15)]
            for u, w in zip(run, run[1:]):
                if inside(u, outline) and inside(w, outline):
                    k = len(verts)
                    verts += [(s * x, top(x, z) + .0034 - b.RIDE, z + o) for (x, z), o in ((u, -.0013), (w, -.0013), (w, .0013), (u, .0013))]
                    faces.append((k, k + 1, k + 2, k + 3) if s < 0 else (k + 3, k + 2, k + 1, k))
    b.to_object("ouie_grille", verts, faces, b.PLASTIC)["color"] = (.10, .10, .11)


def wing(b):
    """Grand aileron : pieds droits puis inclinés vers une lame plate, sur une embase qui porte le troisième feu."""
    half = [(.600, .945, -1.735, -2.030), (.640, .955, -1.705, -2.034), (.661, 1.020, -1.742, -2.045), (.660, 1.066, -1.788, -2.054), (.640, 1.108, -1.828, -2.076), (.606, 1.156, -1.876, -2.100),
            (.570, 1.200, -1.905, -2.114), (.538, 1.224, -1.918, -2.120), (.480, 1.229, -1.922, -2.122), (.250, 1.231, -1.924, -2.124), (0, 1.232, -1.925, -2.125)]
    half = pchip(np.arange(11), half)(np.linspace(0, 10, 61))
    path = np.r_[half, (half * [-1, 1, 1, 1])[-2::-1]]
    tan = np.gradient(path[:, :2], axis=0)
    nor = np.c_[tan[:, 1], -tan[:, 0]] / np.linalg.norm(tan, axis=1)[:, None]
    nor *= np.sign((nor * (path[:, :2] - [0, .9])).sum(1))[:, None]  # vers l'extérieur
    rings = []
    for (x, y, lead, trail), (nx, ny) in zip(path, nor):
        thick = .040 - .008 * abs(ny)
        rings.append([(x + nx * o, y + ny * o, lead + (trail - lead) * q)
                      for q, o in ((0, -.010), (.03, -.003), (.15, 0), (.5, 0), (.85, 0), (.985, 0), (1, -.004), (1, -.016), (.96, -.020), (.75, -thick * .9), (.4, -thick), (.12, -thick * .8), (.02, -.018))])
    sweep(b, "aileron", rings, b.PAINT, (1, 1, 1), 32)
    # Embase posée sur la malle, relevée au milieu et arrondie contre les pieds
    rings = []
    for x in np.linspace(-.612, .612, 61):
        bump = 1 - float(b.smooth(.165, .215, abs(x)))
        fillet = .030 * max((abs(x) - .53) / .082, 0) ** 2
        front, back = -1.965 - .02 * bump, -2.128 + .11 * max((abs(x) - .40) / .212, 0) ** 2
        low = max(above(b, x, front) - .012, .935)
        high = .968 + .016 * bump + fillet
        rings.append([(x, low, front), (x, .960 + fillet, front - .004), (x, high, front - .030), (x, high + .002, (front + back) / 2), (x, high, back + .012), (x, high - .005, back + .002), (x, .950, back), (x, .940, back + .03)])
    sweep(b, "aileron_embase", rings, b.PAINT, (1, 1, 1), 32)
    b.rbox("troisieme_feu", (0, .9725, -2.1265), (.280, .015, .012), b.BRAKE, (.50, .012, .015), .004)


def flat(b, name, quads, mat, color):
    """Petites facettes isolées (graduations, aiguilles), en un seul objet."""
    ob = b.to_object(name, [(x, y - b.RIDE, z) for q in quads for x, y, z in q], [tuple(range(4 * k, 4 * k + 4)) for k in range(len(quads))], mat)
    ob["color"] = color


def dial(b, x, y, z, r, needle):
    """Cadran tourné vers le conducteur : fond noir, cerclage, graduations et aiguille."""
    b.lathe("cadran", [(0, 0), (r * .94, 0)], (x, y, z), "z", b.PLASTIC, (.008, .008, .009), 40)
    b.lathe("cerclage", [(r * .94, .001), (r * .97, -.005), (r, -.004), (r, .004)], (x, y, z), "z", b.CHROME, (.45, .45, .47), 40)

    def bar(a, r0, r1, w, h):
        d, e = np.array([-np.sin(a), np.cos(a), 0]), np.array([np.cos(a), np.sin(a), 0]) * w / 2
        c = np.array([x, y, z - h])
        return [tuple(c + d * r0 - e), tuple(c + d * r1 - e), tuple(c + d * r1 + e), tuple(c + d * r0 + e)]
    span = np.linspace(-2.25, 2.25, 19)
    flat(b, "graduations", [bar(a, r * (.70 if k % 2 == 0 else .78), r * .88, r * .045 if k % 2 == 0 else r * .025, .0012) for k, a in enumerate(span)], b.OPTIQUE, (.80, .80, .78))
    flat(b, "aiguille", [bar(needle, -r * .12, r * .74, r * .05, .0026)], b.OPTIQUE, (.85, .07, .03))
    b.lathe("axe", [(0, -.005), (r * .10, -.0045), (r * .11, 0)], (x, y, z), "z", b.PLASTIC, NOIR, 14)


def vent(b, x, y, z, w, h):
    """Aérateur : cadre, creux noir et ailettes."""
    b.rbox("aerateur", (x, y, z), (w, h, .012), b.PLASTIC, (.026, .026, .028), .004)
    b.rbox("aerateur_fond", (x, y, z - .0045), (w * .88, h * .78, .006), b.PLASTIC, (.004, .004, .004), 0)
    for k in np.linspace(-.30, .30, 4):
        b.rbox("ailette", (x, y + k * h, z - .0080), (w * .86, .0028, .006), b.PLASTIC, (.05, .05, .054), .001)


def dashboard(b):
    """Planche de bord de GC8, volant à droite : casquette, combiné, console, commandes."""
    cowl = lambda x: float(np.interp(abs(x), [0, .35, .55, .64, .69], [1.030, 1.005, .930, .855, .790]))
    rings = []
    for x in np.linspace(-.688, .688, 73):
        front, h = cowl(x), .046 * (1 - float(b.smooth(.150, .235, abs(x + .36))))
        end = float(b.smooth(.64, .688, abs(x)))  # retombe vers les portes
        rings.append([(x, y - .035 * end * (y > .7), max(min(z + .05 * end, front), .5)) for z, y in
                      ((front, .500), (front, .898), (.86, .904 + .25 * h), (.74, .902 + .8 * h), (.655, .894 + h), (.622, .884 + h), (.612, .874 + h), (.618, .866 + h),
                       (.665, .860 + h), (.672, .845 + .5 * h), (.660, .790), (.612, .772), (.596, .755), (.594, .720), (.606, .690), (.640, .660), (.650, .580), (.690, .520))])
    sweep(b, "planche", rings, b.HABITACLE, GRIS, 35)
    # Combiné : quatre cadrans sous la casquette
    b.rbox("combine", (-.36, .838, .668), (.335, .098, .014), b.PLASTIC, (.012, .012, .013), .008)
    for x, y, r, a in ((-.405, .842, .043, -1.9), (-.312, .842, .043, -2.1), (-.480, .834, .026, .6), (-.238, .834, .026, -.5)):
        dial(b, x, y, .659, r, a)
    for x in (-.62, .62):
        vent(b, x, .800, .622, .100, .055)
    # Façade centrale : aérateurs, autoradio, trois molettes, montre
    b.rbox("facade", (0, .700, .592), (.225, .215, .030), b.PLASTIC, (.022, .022, .024), .010)
    for x in (-.053, .053):
        vent(b, x, .772, .575, .096, .052)
    b.rbox("autoradio", (0, .712, .5745), (.182, .050, .012), b.PLASTIC, (.012, .012, .013), .003)
    b.rbox("afficheur", (.018, .720, .5675), (.080, .017, .002), b.OPTIQUE, (.05, .30, .22), 0)
    for k in range(6):
        b.rbox("touche", (-.045 + .025 * k, .698, .5675), (.019, .008, .004), b.PLASTIC, (.09, .09, .095), .001)
    for x, y, r in ((-.074, .712, .0085), (-.062, .640, .018), (0, .640, .018), (.062, .640, .018)):
        b.lathe("molette", [(0, -.016), (r * .85, -.016), (r, -.012), (r * 1.05, 0)], (x, y, .577 if r > .01 else .569), "z", b.PLASTIC, (.05, .05, .054), 24)
        flat(b, "repere", [[(x - .0011, y + r * .25, (.577 if r > .01 else .569) - .0165), (x + .0011, y + r * .25, (.577 if r > .01 else .569) - .0165), (x + .0011, y + r * .85, (.577 if r > .01 else .569) - .0165), (x - .0011, y + r * .85, (.577 if r > .01 else .569) - .0165)]], b.OPTIQUE, (.8, .8, .8))
    b.rbox("boite_a_gants", (.36, .735, .592), (.360, .075, .012), b.HABITACLE, (.040, .040, .043), .006)
    b.rbox("poignee_boite", (.36, .755, .585), (.070, .014, .008), b.PLASTIC, NOIR, .003)
    # Volant trois branches, commodos et pédales
    I.steering(b, -.36, .800, .415, radius=.182, tilt=.40, grip=.0155, spokes=((.10, .036), (np.pi - .10, .036), (-np.pi / 2, .040)), hub=.058)
    b.lathe("volant_badge", [(0, -.002), (.016, -.0015), (.018, .002)], (-.36, .8065, .4005), "z", b.OPTIQUE, ROSE, 24)
    for side in (1, -1):
        I.rod(b, "commodo", (-.36 + side * .03, .785, .480), (-.36 + side * .150, .800, .470), .0065, b.PLASTIC, NOIR)
    for x in (-.255, -.345, -.440):
        I.rod(b, "bras_pedale", (x, .560, .860), (x, .385, .800), .007, b.METAL, (.25, .25, .26))
        b.rbox("pedale", (x, .375, .790), (.052 if x < -.3 else .044, .062, .014), b.METAL, (.45, .45, .47), .004, rot=-.5)


def console(b):
    """Tunnel central : console, levier de vitesses et son soufflet, frein à main, accoudoir."""
    rings = []
    for z, w, y in ((.640, .110, .640), (.520, .108, .600), (.400, .102, .520), (.300, .098, .480), (.100, .095, .462), (-.050, .092, .465), (-.120, .090, .500), (-.330, .088, .512), (-.400, .084, .480)):
        rings.append([(-w - .02, .262, z), (-w, y - .030, z), (-w + .012, y - .006, z), (-w + .030, y, z), (w - .030, y, z), (w - .012, y - .006, z), (w, y - .030, z), (w + .02, .262, z)])
    sweep(b, "console", rings, b.PLASTIC, (.030, .030, .033), 35)
    b.lathe("soufflet", [(.052, .468), (.050, .482), (.040, .496), (.041, .503), (.030, .518), (.031, .525), (.021, .540), (.013, .556), (.010, .560)], (0, 0, .235), "y", b.HABITACLE, (.018, .018, .019), 28, 60)
    I.rod(b, "levier", (0, .540, .235), (0, .628, .215), .0055, b.CHROME, (.70, .70, .72))
    b.lathe("pommeau", [(0, .668), (.012, .666), (.020, .656), (.0225, .642), (.020, .628), (.012, .618), (.007, .616)], (0, 0, .211), "y", b.OPTIQUE, (.42, .02, .025), 28, 60)
    I.rod(b, "frein_a_main", (.036, .470, -.090), (.036, .545, .110), .012, b.PLASTIC, NOIR, 16)
    I.rod(b, "bouton_frein", (.036, .5445, .1085), (.036, .5505, .1245), .0065, b.CHROME, (.7, .7, .72))
    b.rbox("cendrier", (0, .5665, .455), (.120, .010, .075), b.PLASTIC, (.016, .016, .018), .004, rot=.58)


def door_card(b, s):
    """Contre-porte et panneau de custode, avec accoudoir, poignée, lève-vitre et haut-parleur."""
    rings = []
    for z in np.r_[np.linspace(.735, -.480, 45), np.linspace(-.500, -.835, 10)]:
        door = z > -.49
        arm = .040 * float(b.smooth(-.42, -.30, z) * (1 - b.smooth(.18, .42, z))) if door else .010
        pocket = .012 * float(b.smooth(-.30, -.22, z) * (1 - b.smooth(.50, .58, z))) if door else 0
        g = 0 if abs(z + .49) > .012 else .004
        rings.append([(s * (x - g), y, z) for x, y in ((.7265, .9080), (.7180, .9130), (.7020, .9120), (.6920, .9020), (.6885, .8700), (.6880, .7600), (.6860 - arm * .3, .6700), (.6860 - arm, .6480),
                                                       (.6870 - arm, .6180), (.6880 - arm * .3, .5900), (.6880, .5400), (.6880, .4400), (.6860 - pocket, .4250), (.6860 - pocket, .3300), (.6900, .3000), (.6960, .3000), (.6960, .8800), (.7200, .8950))])
    sweep(b, "contre_porte", rings, b.HABITACLE, GRIS, 35)
    tissu = [[(s * (.6885 - o), y, z) for y in np.linspace(.690, .845, 6)] for z, o in [(z, .0012) for z in np.linspace(.480, -.440, 24)]]
    skin(b, "tissu_porte", [np.array(tissu)], b.HABITACLE, (.105, .108, .118), 40, False)
    b.rbox("ouvre_porte", (s * .684, .770, .395), (.010, .034, .110), b.PLASTIC, NOIR, .004)
    b.rbox("ouvre_porte_palette", (s * .678, .770, .385), (.006, .018, .070), b.CHROME, (.55, .55, .57), .002)
    b.rbox("leve_vitre", (s * .662, .651, .110), (.030, .008, .090), b.PLASTIC, (.014, .014, .015), .003)
    for z in (.128, .092):
        b.rbox("bouton_vitre", (s * .662, .6565, z), (.016, .006, .022), b.PLASTIC, (.07, .07, .075), .002)
    b.lathe("haut_parleur", [(0, -s * .004), (.060, -s * .004), (.066, -s * .008), (.072, 0)], (s * .6850, .500, .430), "x", b.PLASTIC, (.014, .014, .015), 32)
    # Bord haut derrière la custode, au-dessus du passage de roue
    rings = [[(s * x, y, z) for x, y in ((k - .002, .911), (k - .012, .916), (k - .045, .914), (k - .058, .900), (k - .060, .800), (k - .040, .800))] for z, k in ((-.835, .7280), (-1.000, .7220), (-1.120, .7130), (-1.215, .7000))]
    sweep(b, "garniture_custode", rings, b.HABITACLE, GRIS, 35)


def cockpit(b):
    """Habitacle : planche, console, baquets rouges, banquette, contre-portes, plage arrière, rétroviseur et ceintures."""
    I.tub(b, [([(0, 1.000), (.350, .975), (.550, .890), (.660, .800), (.700, .740), (.700, -.860), (.560, -.890), (.560, -1.040), (0, -1.040)], .270),
              ([(0, -.860), (.690, -.860), (.680, -1.180), (.610, -1.380), (.450, -1.540), (0, -1.630)], .800)], GRIS)
    dashboard(b)
    console(b)
    for s in (1, -1):
        door_card(b, s)
        bucket(b, s * .360)
        # Banquette arrière en deux places, puis ceintures
        x = s * .262
        I.cushion(b, "banquette", [((x, .425, -.500), (1, 0), .245, .065, .010), ((x, .425, -.680), (1, 0), .255, .070, .020), ((x, .410, -.850), (.95, .3), .250, .070, .010)], TISSU)
        I.cushion(b, "dossier_ar", [((x, .450, -.850), (.30, .95), .250, .060, .012), ((x, .660, -.915), (.30, .95), .255, .062, .018), ((x, .880, -.985), (.30, .95), .240, .048, .006)], TISSU)
        for d in (-.085, .085):  # coutures de la banquette
            tube(b, "couture", [(x + d, .500, z) for z in np.linspace(-.500, -.780, 8)], .003, b.HABITACLE, NOIR, 6)
        strap(b, [(s * .612, 1.120, -.462), (s * .640, .960, -.478), (s * .655, .780, -.455), (s * .650, .420, -.420)])
        b.rbox("renvoi_ceinture", (s * .614, 1.125, -.466), (.014, .040, .052), b.PLASTIC, NOIR, .005)
        I.rod(b, "boucle", (s * .125, .440, -.120), (s * .135, .530, -.095), .011, b.PLASTIC, NOIR)
        b.rbox("bouton_boucle", (s * .1355, .533, -.094), (.020, .008, .014), b.OPTIQUE, (.60, .03, .03), .002)
        b.rbox("pare_soleil", (s * .275, 1.2990, .1150), (.340, .014, .125), b.HABITACLE, (.36, .36, .345), .006, rot=.20)
        b.rbox("poignee_maintien", (s * .520, 1.262, -.150), (.014, .014, .150), b.PLASTIC, (.20, .20, .195), .006)
        b.lathe("haut_parleur_ar", [(0, .948), (.055, .950), (.066, .953), (.074, .942)], (s * .400, 0, -1.290), "y", b.PLASTIC, (.016, .016, .018), 32)
    # Plage arrière
    shelf = lambda x, z: .938 + .046 * float(b.smooth(-1.30, -1.64, z))
    rings = []
    for x in np.linspace(-.655, .655, 41):
        far = -float(np.interp(abs(x), [0, .30, .45, .55, .62, .655], [1.672, 1.650, 1.605, 1.540, 1.430, 1.330]))
        zs = np.linspace(-1.005, far, 12)
        rings.append([(x, shelf(x, z) - (.012 if k == 0 else 0), z) for k, z in enumerate(zs)] + [(x, shelf(x, far) - .03, far), (x, .880, -1.005)])
    sweep(b, "plage_arriere", rings, b.HABITACLE, (.045, .045, .048), 35)
    # Rétroviseur intérieur et plafonnier
    rounded(b, "retro_int", 1, [(x, 1.226, .300, .033 * k, .013 * k) for x, k in zip(np.linspace(-.122, .122, 13), (.55, .85, .97, *(1,) * 7, .97, .85, .55))], .45, b.PLASTIC, NOIR)
    b.rbox("retro_int_glace", (0, 1.226, .2858), (.226, .052, .003), b.CHROME, (.72, .76, .80), .004)
    tube(b, "retro_int_pied", [(0, 1.250, .306), (0, 1.280, .300), (0, 1.312, .238)], (.008, .009, .014), b.PLASTIC, NOIR)
    b.rbox("plafonnier", (0, 1.350, -.080), (.110, .020, .070), b.PLASTIC, (.55, .55, .53), .006)


def bucket(b, x):
    """Baquet à appuie-tête intégré : pourtour rouge, milieu et coque gris."""
    lean = .34
    up, out = np.array([0, np.cos(lean), -np.sin(lean)]), (np.sin(lean), np.cos(lean))
    foot = np.array([x, .430, -.045])
    on = lambda t, h=0., dx=0.: tuple(foot + up * t + [dx, out[0] * h, out[1] * h])
    I.cushion(b, "assise", [((x, .410, -.030), (1, 0), .235, .068, .018), ((x, .432, .200), (1, 0), .240, .072, .022), ((x, .458, .410), (.96, .28), .228, .062, .008)], TISSU)
    I.cushion(b, "dossier", [(on(0), out, .205, .052, .014), (on(.18), out, .232, .058, .026), (on(.42), out, .238, .056, .024), (on(.54), out, .190, .046, .012), (on(.62), out, .132, .040, .010),
                             (on(.70), out, .118, .036, .012), (on(.785), out, .090, .028, .004)], TISSU)
    I.cushion(b, "coque", [(on(.02, -.050), out, .200, .022, 0), (on(.20, -.055), out, .226, .024, 0), (on(.44, -.050), out, .228, .024, 0), (on(.56, -.040), out, .170, .022, 0), (on(.70, -.032), out, .110, .018, 0),
                           (on(.775, -.022), out, .082, .014, 0)], (.13, .13, .14), b.PLASTIC)
    # Bourrelets rouges : ils montent des hanches aux épaules et font le tour de l'appuie-tête
    path = [(.02, .175, .034), (.12, .200, .040), (.28, .212, .044), (.42, .204, .040), (.52, .160, .034), (.60, .118, .030), (.68, .102, .028), (.745, .080, .027), (.785, .040, .025), (.795, 0, .024)]
    half = np.array([(*on(t, .032, w), r) for t, w, r in path])
    other = np.array([(*on(t, .032, -w), r) for t, w, r in path[-2::-1]])
    ring = np.r_[half, other]
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring[:, :3], axis=0), axis=1))]
    fine = pchip(at, ring)(np.linspace(0, at[-1], 90))
    ends = np.minimum(np.arange(90), np.arange(90)[::-1])
    tube(b, "bourrelet", fine[:, :3], fine[:, 3] * np.interp(ends, [0, 1, 2, 4], [.3, .7, .9, 1]), b.HABITACLE, ROUGE, 16)
    for s in (1, -1):
        side = [(x + s * .196, .462, -.010, .030), (x + s * .206, .480, .100, .040), (x + s * .207, .492, .260, .042), (x + s * .198, .500, .390, .034), (x + s * .192, .492, .440, .022)]
        side = pchip(np.arange(5), side)(np.linspace(0, 4, 30))
        tube(b, "bourrelet_assise", side[:, :3], side[:, 3] * np.interp(np.minimum(np.arange(30), np.arange(30)[::-1]), [0, 1, 2, 4], [.3, .7, .9, 1]), b.HABITACLE, ROUGE, 16)
        tube(b, "couture", [on(t, .046, s * .095) for t in np.linspace(.06, .50, 14)], .0028, b.HABITACLE, NOIR, 6)
        I.rod(b, "glissiere", (x + s * .170, .300, -.100), (x + s * .170, .300, .360), .012, b.METAL, (.22, .22, .23))
    b.rbox("socle", (x, .330, .150), (.340, .070, .400), b.PLASTIC, NOIR, .010)


def strap(b, points, w=.046):
    """Sangle plate qui passe par `points`."""
    p = pchip(np.arange(len(points)), points)(np.linspace(0, len(points) - 1, 24))
    sweep(b, "ceinture", [[(x, y, z - w / 2), (x + .0015, y, z - w / 2), (x + .0015, y, z + w / 2), (x, y, z + w / 2)] for x, y, z in p], b.HABITACLE, (.030, .030, .033))


def lined(b, body, lo, hi, through=(0, 0)):
    """Creuse un logement par-dessous, de lo à hi (x, y, z), et le garnit de noir. Un logement hors de l'axe est doublé.

    through : hauteur libre, dans la largeur du tunnel, des cloisons arrière et avant."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    for s in (1, -1) if lo[0] > 0 else (1,):
        a, c = lo * [s, 1, 1], hi * [s, 1, 1]
        subtract(b, body, b.rbox("creux", (a + c) / 2, abs(c - a), b.PLASTIC, b.DARK, 0))
        a, c = a + np.sign(c - a) * .0015, c - np.sign(c - a) * .0015
        x, y, z = zip(a, c)
        faces = [[(x[0], y[1], z[0]), (x[1], y[1], z[0]), (x[1], y[1], z[1]), (x[0], y[1], z[1])]]
        faces += [[(q, y[0], z[0]), (q, y[0], z[1]), (q, y[1], z[1]), (q, y[1], z[0])] for q in x]
        for end, free in zip(z, through):
            parts = [(x[0], -.42, y[0]), (.42, x[1], y[0]), (-.42, .42, free)] if free else [(x[0], x[1], y[0])]
            faces += [[(u, low, end), (v, low, end), (v, y[1], end), (u, y[1], end)] for u, v, low in parts if v - u > .01 and y[1] - low > .001 or s < 0]
        flat(b, "bac", [[(p, max(q, .176), r) for p, q, r in f] for f in faces], b.PLASTIC, (.022, .022, .024))


def spring(b, p, q, r, wire, turns, color):
    """Ressort hélicoïdal entre deux points."""
    p, q = np.array(p, float), np.array(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    u = np.cross(d, (0, 0, 1.))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    a = np.linspace(0, 2 * np.pi * turns, int(turns * 18))
    tube(b, "ressort", [p + (q - p) * t + r * (np.cos(k) * u + np.sin(k) * v) for t, k in zip(np.linspace(0, 1, len(a)), a)], wire, b.OPTIQUE, color, 8)


def underside(b, body):
    """Dessous : longerons, moteur à plat, boîte, transmission intégrale, réservoir, ligne d'échappement et trains roulants."""
    IRON, ALU, STEEL, ZINC = (.055, .055, .060), (.42, .42, .44), (.20, .20, .21), (.34, .33, .31)
    lined(b, body, (-.620, .10, -.900), (.620, .238, .880), (.238, .238))
    lined(b, body, (-.420, .10, 1.015), (.420, .470, 1.860), (.238, 0))
    lined(b, body, (-.420, .10, -1.840), (.420, .430, -1.075), (0, .238))
    for z0, z1 in ((.870, 1.025), (-1.085, -.890)):  # passages du tunnel entre les logements
        subtract(b, body, b.rbox("creux", (0, .168, (z0 + z1) / 2), (.836, .136, z1 - z0), b.PLASTIC, b.DARK, 0))
        flat(b, "bac", [[(-.418, .2345, z0), (.418, .2345, z0), (.418, .2345, z1), (-.418, .2345, z1)]] + [[(x, .176, z0), (x, .176, z1), (x, .236, z1), (x, .236, z0)] for x in (-.4165, .4165)], b.PLASTIC, (.022, .022, .024))
    for z in (1.3, -1.3):
        lined(b, body, (.435, .10, z - .125), (.640, .640, z + .125))
    for s in (1, -1):
        b.rbox("longeron", (s * .400, .212, 0), (.075, .056, 1.740), b.PLASTIC, IRON, .010)
        b.rbox("longeron_av", (s * .345, .300, 1.400), (.060, .080, .860), b.PLASTIC, IRON, .010)
        b.rbox("longeron_ar", (s * .360, .330, -1.460), (.060, .070, .720), b.PLASTIC, IRON, .010)
        for z, top in ((1.300, .625), (-1.300, .625)):  # combinés filetés, moyeux, triangles et arbres de roue
            low, high = np.array([s * .572, .300, z]), np.array([s * .515, top, z])
            I.rod(b, "amortisseur", low, low + (high - low) * .55, .023, b.METAL, (.55, .43, .12), 18)
            I.rod(b, "tige_amortisseur", low + (high - low) * .5, high, .010, b.CHROME, (.75, .75, .77), 14)
            spring(b, low + (high - low) * .36, low + (high - low) * .97, .044, .0062, 5.5, (.55, .03, .035))
            for t in (.35, .98):
                I.rod(b, "coupelle", low + (high - low) * t - [0, .003, 0], low + (high - low) * t + [0, .003, 0], .052, b.METAL, STEEL, 24)
            b.rbox("fusee", (s * .583, .320, z), (.034, .150, .080), b.METAL, IRON, .010)
            for dz in (.150, -.085) if z > 0 else (.200, -.100):
                tube(b, "triangle", [(s * .300, .222, z + dz), (s * .440, .214, z + dz * .55), (s * .585, .232, z)], (.017, .019, .015), b.METAL, IRON, 10)
                I.rod(b, "silentbloc", (s * .300, .222, z + dz - .024), (s * .300, .222, z + dz + .024), .026, b.PLASTIC, NOIR, 16)
            I.rod(b, "arbre_roue", (s * .170, .318, z + .010), (s * .590, .322, z), .0125, b.METAL, STEEL, 14)
            for x in (.215, .535):  # soufflets
                tube(b, "soufflet_roue", [(s * (x + d), .319, z + .006) for d in np.linspace(-.036, .036, 9)], [.034, .029, .033, .027, .030, .024, .027, .021, .018] if x < .4 else [.018, .021, .027, .024, .030, .027, .033, .029, .034], b.PLASTIC, NOIR, 18)
        I.rod(b, "biellette", (s * .280, .262, 1.180), (s * .582, .270, 1.195), .008, b.METAL, STEEL)
        tube(b, "barre_stabilisatrice", [(0, .222, 1.130), (s * .260, .222, 1.130), (s * .330, .224, 1.150), (s * .410, .230, 1.230), (s * .540, .245, 1.255)], .010, b.METAL, IRON)
        b.rbox("culasse", (s * .295, .335, 1.560), (.120, .130, .330), b.METAL, ALU, .014)
        b.rbox("cache_soupapes", (s * .372, .335, 1.560), (.040, .110, .300), b.PLASTIC, (.10, .10, .11), .014)
        tube(b, "collecteur", [(s * .270, .262, 1.660), (s * .250, .225, 1.600), (s * .180, .208, 1.480), (s * .100, .206, 1.390), (.060, .206, 1.320)], .021, b.METAL, ZINC, 12)
        b.rbox("bavolet", (s * .565, .208, 0), (.090, .050, 1.740), b.PLASTIC, (.030, .030, .033), .010)
    b.rbox("bloc_moteur", (0, .345, 1.560), (.470, .160, .330), b.METAL, (.32, .32, .34), .016)
    b.rbox("carter_huile", (.020, .245, 1.560), (.270, .080, .280), b.METAL, IRON, .018)
    b.lathe("filtre_huile", [(0, .200), (.034, .202), (.038, .208), (.038, .270)], (-.100, 0, 1.680), "y", b.OPTIQUE, (.05, .08, .28), 24)
    b.rbox("traverse_av", (0, .205, 1.300), (.640, .046, .095), b.PLASTIC, IRON, .012)
    b.rbox("radiateur", (0, .330, 1.815), (.640, .260, .036), b.METAL, (.10, .10, .105), .004)
    b.rbox("boite_vitesses", (0, .300, 1.175), (.230, .170, .300), b.METAL, ALU, .024, lambda x, y, z: (x * (.84 + .16 * z), y * (.86 + .14 * z), z))
    b.rbox("boite_transfert", (0, .212, .700), (.165, .046, .330), b.METAL, ALU, .016)
    b.rbox("traverse_boite", (0, .196, .560), (.700, .026, .070), b.PLASTIC, IRON, .008)
    tube(b, "arbre_transmission", [(-.050, .206, z) for z in (.560, .530, .500, .10, .06, .02, -.02, -.60, -1.00, -1.060)], (.032, .032, .027, .027, .034, .034, .027, .027, .027, .032), b.METAL, STEEL, 18)
    b.rbox("palier", (-.050, .206, .040), (.190, .044, .046), b.PLASTIC, IRON, .008)
    b.rbox("pont_ar", (0, .315, -1.300), (.210, .160, .240), b.METAL, (.26, .26, .27), .030)
    b.rbox("traverse_ar", (0, .250, -1.180), (.640, .050, .070), b.PLASTIC, IRON, .012)
    b.rbox("reservoir", (-.200, .206, -.640), (.300, .058, .440), b.PLASTIC, (.040, .040, .044), .018)
    # Échappement : descente, catalyseur, silencieux intermédiaire, puis silencieux arrière et sortie
    line = [(.060, .206, 1.320), (.110, .204, 1.180), (.150, .203, .900), (.150, .203, .600), (.150, .203, -.950), (.160, .212, -1.080), (.215, .250, -1.250), (.240, .262, -1.450), (.240, .264, -1.700), (.260, .266, -1.850)]
    tube(b, "echappement_ligne", along(line, 60), .0255, b.METAL, ZINC, 16)
    for z0, z1, r in ((.480, .250, .034), (-.250, -.560, .034)):
        b.lathe("pot", [(0, z1 - .030), (.026, z1 - .030), (r * 1.25, z1), (r * 1.25, z0), (.026, z0 + .030), (0, z0 + .030)], (.150, .206, 0), "z", b.METAL, ZINC, 24)
        b.rbox("ecran_thermique", (.150, .233, (z0 + z1) / 2), (.150, .004, abs(z1 - z0) + .080), b.METAL, (.45, .45, .46), .001)
    for z in (1.080, .560, -.150, -1.020):
        p = min(line, key=lambda q: abs(q[2] - z))
        I.rod(b, "bride", (p[0], p[1], z - .006), (p[0], p[1], z + .006), .040, b.METAL, STEEL, 6)
    tube(b, "conduites", [(-.300, .230, z) for z in np.linspace(.850, -.420, 6)], .005, b.METAL, STEEL, 8)


def undercoat(b, body):
    """Sépare de la caisse ce qui n'est pas peint : fond des rainures et dessous enduit de noir."""
    me = body.data

    def under(q):
        x, y, z = b.from_bl(q.center)
        return q.normal.z < -.75 and y + b.RIDE < .245 and abs(x) < .80 or abs(x) < .66 and y + b.RIDE < .66 and abs(z) < 1.87
    groups = {"joints": [q.index for q in me.polygons if q.material_index == 1]}
    groups["sous_caisse"] = [q.index for q in me.polygons if q.material_index != 1 and under(q)]
    for name, faces in groups.items():
        used = sorted({v for i in faces for v in me.polygons[i].vertices})
        at = {v: i for i, v in enumerate(used)}
        new = b.bpy.data.meshes.new(name)
        new.from_pydata([me.vertices[v].co for v in used], [], [[at[v] for v in me.polygons[i].vertices] for i in faces])
        ob = b.bpy.data.objects.new(name, new)
        b.bpy.context.scene.collection.objects.link(ob)
        ob["mat"], ob["color"], ob["tex"] = b.PLASTIC, (.012, .012, .014) if name == "joints" else (.026, .026, .028), b.PLAIN
        b.shade(ob, 24)
    bm = b.bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    b.bmesh.ops.delete(bm, geom=[bm.faces[i] for g in groups.values() for i in g], context="FACES")
    bm.to_mesh(me)
    bm.free()


def wipers(b):
    """Balais, bras articulés et axes, posés sur les vitres."""
    def blade(p, q, pivot, elbow):
        run = [np.array([x, above(b, x, z), z]) for x, z in dense([p, q], .03)]
        d = (run[-1] - run[0]) / np.linalg.norm(run[-1] - run[0])
        tube(b, "caoutchouc", [r + [0, .0055, 0] for r in run], .0035, b.PLASTIC, (.010, .010, .011), 6)
        tube(b, "balai", [r + [0, .0125 + .004 * np.sin(np.pi * t), 0] for r, t in zip(run, np.linspace(0, 1, len(run)))], .0042, b.PLASTIC, NOIR, 8)
        mid = run[len(run) // 2] + [0, .0215, 0]
        for t in (.22, .78):  # palonniers
            k = run[int(t * (len(run) - 1))] + [0, .012, 0]
            tube(b, "palonnier", [k, (k + mid) / 2 + [0, .004, 0], mid], .0032, b.PLASTIC, NOIR, 6)
        foot = np.array([pivot[0], above(b, *pivot), pivot[1]])
        joint = np.array([elbow[0], above(b, *elbow) + .020, elbow[1]])
        b.lathe("axe_essuie_glace", [(0, .026), (.010, .024), (.013, .016), (.015, -.004)], tuple(foot), "y", b.PLASTIC, NOIR, 18)
        tube(b, "bras", [foot + [0, .016, 0], (foot + joint) / 2 + [0, .007, 0], joint, mid + d * .012], (.0085, .0070, .0052, .0045), b.PLASTIC, NOIR, 8)
    blade((.030, 1.004), (.600, .925), (.020, 1.095), (.170, 1.030))
    blade((-.620, .922), (-.080, .990), (-.560, 1.030), (-.450, .985))
    blade((.460, -1.548), (-.020, -1.590), (.010, -1.668), (.080, -1.610))


def details(b, c):
    body = b.bpy.data.objects["caisse"]
    b.shade(body, 24)
    whole_skin = body.data.copy()
    grille, mouth, rear = whole(CALANDRE), whole(BOUCHE), whole(PLAQUE_AR)
    outside(b, grille, mouth)
    wipers(b)
    seams(b, body)
    pockets(b, body)
    lamps(b, body)
    carve(b, body, grille, 1.98, front_z, .050)
    carve(b, body, mouth, 2.02, front_z, .075)
    for s in (1, -1):
        carve(b, body, [(s * x, y) for x, y in PRISE], 1.84, front_z, .045)
    carve(b, body, rear, -2.192)
    carve(b, body, [(-.415, .10), (.445, .10), (.440, .285), (.420, .306), (-.390, .306), (-.410, .285)], -1.90)  # bas du bouclier relevé au milieu
    underside(b, body)
    undercoat(b, body)
    cockpit(b)
    b.shade(body, 24)
    true_normals(b, body, whole_skin)
    b.bpy.data.objects.remove(b.bpy.data.objects["habitacle"])


def outside(b, grille, mouth):
    """Pièces rapportées de la carrosserie."""
    # Calandre en nid d'abeilles et son encadrement couleur caisse
    a = .0255
    comb = []
    for i in range(-10, 11):
        for j in range(-3, 4):
            x, y = 1.5 * a * i, .580 + a * 3 ** .5 * (j + (i % 2) / 2)
            comb += [((x + a * np.cos(t), y + a * np.sin(t)), (x + a * np.cos(t + np.pi / 3), y + a * np.sin(t + np.pi / 3))) for t in (0, np.pi / 3, 2 * np.pi / 3)]
    mesh(b, comb, grille, front_z, .034, .0050, (.030, .030, .034), .008)
    for y in (.545, .562, .579, .596, .613):  # faisceau du condenseur, derrière
        mesh(b, [((-.30, y), (.30, y))], grille, front_z, .048, .010, (.24, .24, .25))
    frame(b, "calandre_cadre", grille, front_z, [(-.001, -.042), (-.001, .012), (.004, .021), (.012, .023), (.021, .017), (.030, .002), (.034, -.014)], b.PAINT, (1, 1, 1), .35)
    oval(b, 0, .583, front_z(0, .583) - .012, .041, .021)
    lattice = [((x, .25), (x + d * .22, .47)) for d in (1, -1) for x in np.arange(-.68, .69, .022)]
    mesh(b, lattice, mouth, front_z, .068, .0026, (.075, .075, .08), .004)
    b.rbox("plaque_support", (0, .366, 2.180), (.540, .124, .016), b.PLASTIC, NOIR, .004)
    b.rbox("plaque_support", (0, .412, -2.1905), (.342, .114, .008), b.PLASTIC, NOIR, .003)
    for x, y, z, w, h in ((0, .366, 2.192, .52, .110), (0, .412, -2.198, .326, .100)):
        b.rbox("plaque", (x, y, z), (w, h, .010), b.BODY, (1, 1, 1), .002)["tex"] = b.CARTEX
    for x in (-.120, .120):  # éclaireurs de plaque
        b.rbox("eclaireur", (x, .478, -2.206), (.050, .012, .018), b.OPTIQUE, (.80, .80, .76), .003)
    scoop(b)
    for s in (1, -1):
        slot = [(s * x, y) for x, y in PRISE]
        mesh(b, [((s * x, .28), (s * (x + d * .13), .41)) for d in (1, -1) for x in np.arange(.48, .93, .020)], slot, front_z, .038, .0026, (.075, .075, .08), .004)
        cover(b, s)
        for q in FENTES:
            louvre(b, s, q)
        mirror(b, s)
        grip(b, s)
        rib(b, s, [(.345, 2.020), (.372, 1.930), (.395, 1.830), (.410, 1.740)], [(-.055, -.0012), (-.030, .0020), (-.008, .0055), (.004, .0060), (.014, .0040), (.024, .0010), (.034, -.0012)], .02, .5)
        y = above(b, s * .260, 1.183)
        b.rbox("gicleur", (s * .260, y + .003, 1.183), (.026, .009, .016), b.PLASTIC, b.DARK, .003)
        I.rod(b, "gicleur_buse", (s * .260, y + .006, 1.176), (s * .260, y + .0085, 1.170), .0022, b.METAL, (.5, .5, .5), 8)
        # Pastille ronde derrière la roue avant
        x = flank(.490, .920)
        b.lathe("pastille", [(.0275, s * -.006), (.0275, s * .0052), (.0245, s * .0064), (.0225, s * .0052)], (s * x, .490, .920), "x", b.CHROME, ARGENT, 40)
        b.lathe("pastille_fond", [(.0230, s * .0048), (0, s * .0052)], (s * x, .490, .920), "x", b.OPTIQUE, ROSE, 40)
        letters(b, "STi", .0170, .0012, lambda u, v, h: (s * (x + .0050 + h), .4845 + v, .920 - s * u), b.CHROME, ARGENT)
    # Inscriptions de la malle
    lean = lambda x, y: (x, y, rear_z(x, y))
    for text, size, x0, y0, thick, color, font in (("WRX", .104, -.055, .680, .0055, ARGENT, "ariblk.ttf"), ("SUBARU IMPREZA", .0140, -.110, .6530, .0018, ARGENT, "arialbd.ttf")):
        def place(u, v, h):
            x, y = x0 - u - .20 * v, y0 + v
            return x, y, rear_z(x, y) - .0008 - h
        letters(b, text, size, thick, place, b.CHROME, color, font, 1.12)
    tube(b, "filet_malle", [lean(x, .6675 + .010 * t ** 2) for t, x in zip(np.linspace(1, 0, 24), np.linspace(.070, -.215, 24))], np.interp(np.linspace(0, 1, 24), [0, .25, 1], [.0004, .0020, .0008]), b.CHROME, ARGENT, 6)
    x, y, z = lean(-.285, .700)
    b.lathe("serrure_malle", [(.0125, .004), (.0125, -.002), (.0105, -.0045), (.004, -.0045), (.0035, -.002), (0, -.002)], (x, y, z), "z", b.CHROME, (.62, .62, .64), 28)
    tube(b, "moulure_malle", [lean(x, .811) for x in np.linspace(-.360, .360, 30)], .0042, b.PLASTIC, NOIR, 8)
    # Sortie d'échappement et silencieux arrière
    b.lathe("echappement", [(.030, .12), (.030, -.030), (.033, -.043), (.0365, -.044), (.039, -.040), (.039, -.020), (.0375, .20)], (.372, .272, -2.190), "z", b.CHROME, (.78, .78, .80), 48)
    b.lathe("echappement_fond", [(.031, .11), (0, .11)], (.372, .272, -2.190), "z", b.PLASTIC, (.010, .010, .012), 30)
    rounded(b, "silencieux", 1, [(x, .262, -1.985, .052 * k, .078 * k) for x, k in ((-.150, .80), (-.146, .95), (-.135, 1), (.270, 1), (.281, .95), (.285, .80))], .75, b.METAL, (.13, .13, .135))
    tube(b, "silencieux_sortie", [(.280, .265, -1.985), (.330, .268, -2.000), (.365, .271, -2.040), (.372, .272, -2.090)], .029, b.METAL, (.15, .15, .155), 16)
    b.rbox("dessous", (.01, .3015, -2.030), (.800, .006, .250), b.PLASTIC, b.DARK, .002)
    wing(b)


def oval(b, x, y, z, w, h):
    """Écusson ovale : fond rosé, cerclage et trait incliné chromés."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = lambda k, d: [(x + (w + k) * np.cos(t), y + (h + k) * np.sin(t), z + d) for t in a]
    sweep(b, "ecusson_cercle", [ring(0, -.010), ring(0, .004), ring(-.0012, .0055), ring(-.0036, .0055), ring(-.0044, .003)], b.CHROME, ARGENT, 50)
    sweep(b, "ecusson", [ring(-.004, -.002), ring(-.004, .003), ring(-.012, .0042)], b.OPTIQUE, ROSE, 50)
    tube(b, "ecusson_trait", [(x - .008, y - .012, z + .0045), (x - .001, y - .003, z + .0058), (x + .001, y + .003, z + .0058), (x + .008, y + .012, z + .0045)], (.0012, .0024, .0024, .0012), b.CHROME, ARGENT, 8)


def paint(t, v, c):
    """Dessin : fond sombre des joints creusés, plaques et creux de poignée ; tout le reste est en relief."""
    f, r, top = v["front"], v["rear"], v["top"]
    JOINT = (58, 57, 58)
    seam = lambda view, pts, w=.0032, close=False: view.line(pts, w, JOINT, close=close)
    for s in (v["left"], v["right"]):
        seam(s, PORTE)
        seam(s, [(1.80, .550), (1.72, .5555), (1.655, .560)])
        seam(s, [(-1.655, .5945), (-1.90, .598), (-2.02, .600)])
        seam(s, [(-.251, .184), (-.251, .274)])
    seam(v["right"], TRAPPE, close=True)
    for sg in (1, -1):
        seam(top, [(z, sg * x) for z, x in JOINT_CAPOT[2:]])
        seam(top, [(-1.80, sg * .600), (-1.68, sg * .606), (-1.52, sg * .614)])
        seam(r, [(sg * .561, .818), (sg * .569, .879), (sg * .574, .915)])
    t.plate(f, 0, .366)
    r.poly([(-.163, .362), (.163, .362), (.163, .462), (-.163, .462)], (236, 236, 230), t.LAMP)
    for s in (1, -1):
        r.poly([(s * .163, .362), (s * .140, .362), (s * .140, .462), (s * .163, .462)], (20, 60, 160), t.LAMP)
    r.text(0, .412, "MB-058-FR", .052, (15, 15, 15), name="arialbd.ttf")


CAR = dict(shape=lambda b: (SHELL.body(b), cabin(b)), details=details, paint=paint, rally=False, realiste=True)
