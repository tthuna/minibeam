"""Mazda Savanna RX-7 (FC3S), 1985-1991 : carrosserie modélisée sur mesure, sans les profils de build_cars.

src/lamps.rs découpe et anime les phares escamotables (rectangle PHARE)."""
import math

import numpy as np

import interior as I
import rx7_interieur as X
from car_shape import Shell, above, along, band, coons, lift, pchip, skin, sweep
from cars.skyline_r32 import inset
from rx7_interieur import round_poly

# --- formes relevées sur la voiture : (x, y) du bas de caisse à l'axe du toit, par section z
KEEL = [  # bas, bas saillant, ressaut du bas de caisse, bas de porte, flanc bas, moulure, flanc haut, arête de flanc, épaule, bord du capot, axe
    (2.243, [(.70, .160), (.790, .150), (.785, .225), (.772, .245), (.788, .350), (.810, .430), (.815, .500), (.800, .575), (.755, .606), (.690, .614), (0, .627)]),
    (1.95, [(.72, .155), (.785, .148), (.775, .225), (.764, .240), (.785, .340), (.800, .430), (.803, .500), (.785, .604), (.742, .634), (.694, .650), (0, .695)]),
    (1.70, [(.74, .150), (.843, .148), (.828, .225), (.824, .240), (.840, .340), (.850, .440), (.851, .530), (.838, .650), (.785, .690), (.710, .706), (0, .757)]),
    (1.50, [(.77, .250), (.845, .260), (.850, .300), (.855, .330), (.870, .400), (.878, .470), (.879, .550), (.856, .682), (.798, .726), (.724, .744), (0, .802)]),
    (1.30, [(.77, .250), (.850, .260), (.858, .300), (.862, .330), (.878, .400), (.885, .470), (.887, .560), (.864, .702), (.806, .749), (.731, .771), (0, .822)]),
    (1.10, [(.77, .220), (.835, .225), (.845, .260), (.845, .290), (.870, .380), (.880, .470), (.878, .560), (.856, .698), (.803, .756), (.735, .797), (0, .838)]),
    (0.90, [(.74, .205), (.822, .207), (.826, .240), (.815, .262), (.853, .360), (.869, .460), (.868, .560), (.850, .692), (.804, .768), (.736, .820), (0, .852)]),
    (0.62, [(.74, .205), (.822, .207), (.826, .240), (.809, .262), (.838, .355), (.852, .460), (.855, .560), (.842, .690), (.812, .775), (.758, .844), (0, .866)]),
    (0.00, [(.74, .205), (.822, .207), (.826, .240), (.806, .262), (.838, .360), (.851, .460), (.853, .560), (.833, .712), (.807, .780), (.772, .845), (0, .830)]),
    (-.90, [(.74, .205), (.822, .207), (.826, .240), (.808, .264), (.830, .360), (.838, .460), (.842, .560), (.824, .737), (.800, .797), (.763, .857), (0, .830)]),
    (-1.1, [(.76, .220), (.830, .225), (.838, .260), (.835, .290), (.845, .380), (.850, .470), (.850, .560), (.827, .740), (.797, .808), (.752, .870), (0, .840)]),
    (-1.3, [(.77, .260), (.845, .262), (.846, .285), (.846, .310), (.852, .390), (.856, .470), (.857, .560), (.832, .744), (.790, .822), (.716, .895), (0, .860)]),
    (-1.6, [(.75, .280), (.822, .280), (.826, .300), (.828, .320), (.840, .390), (.847, .470), (.849, .545), (.830, .750), (.785, .824), (.712, .894), (0, .870)]),
    (-1.9, [(.72, .310), (.788, .312), (.792, .325), (.795, .340), (.804, .390), (.816, .470), (.826, .545), (.800, .742), (.760, .812), (.706, .890), (0, .893)]),
    (-2.22, [(.64, .335), (.725, .338), (.738, .350), (.748, .365), (.768, .410), (.785, .470), (.790, .545), (.772, .745), (.735, .812), (.684, .880), (0, .902)]),
]
CREASES = (3, 7, 9)
# Bouts de caisse : z de la tôle dans l'axe selon la hauteur, puis arrondi en plan
NOSE = [(.13, 2.186), (.148, 2.214), (.166, 2.221), (.182, 2.219), (.194, 2.198), (.215, 2.174), (.240, 2.167), (.262, 2.169), (.320, 2.198), (.388, 2.234), (.427, 2.243), (.485, 2.241),
        (.533, 2.219), (.565, 2.192), (.591, 2.159), (.610, 2.126), (.625, 2.105)]
TAIL = [(.33, -2.122), (.345, -2.143), (.379, -2.200), (.446, -2.220), (.545, -2.213), (.562, -2.208), (.572, -2.195), (.592, -2.160), (.612, -2.147), (.777, -2.137), (.800, -2.126),
        (.850, -2.113), (.881, -2.104), (.898, -2.083)]

# --- habitacle : lignes du côté gauche en (x, y, z), triangulées sur dix images
MONTANT = [(.771, .844, .572), (.740, .890, .489), (.712, .935, .408), (.683, .977, .325), (.654, 1.020, .242), (.624, 1.062, .158), (.594, 1.104, .074), (.564, 1.147, -.011), (.531, 1.189, -.096)]
PORTE_HAUT = [(.776, .846, .545), (.757, .885, .468), (.731, .930, .385), (.703, .972, .302), (.674, 1.016, .217), (.643, 1.060, .132), (.612, 1.103, .045), (.582, 1.146, -.040), (.552, 1.183, -.130)]
GOUTTIERE = [(.552, 1.183, -.130), (.538, 1.200, -.240), (.531, 1.208, -.400), (.531, 1.212, -.550), (.533, 1.213, -.700), (.532, 1.209, -.820), (.527, 1.196, -.942)]
BORD = [(.524, 1.195, -.942), (.540, 1.174, -.967), (.575, 1.132, -1.011), (.610, 1.087, -1.057), (.642, 1.041, -1.103), (.671, .997, -1.155), (.698, .952, -1.209), (.714, .915, -1.265),
        (.717, .899, -1.340), (.714, .895, -1.460), (.712, .896, -1.600), (.710, .898, -1.690), (.704, .896, -1.900), (.690, .886, -2.050)]  # bord de la bulle
CEINTURE = [(.776, .846, .545), (.777, .844, .300), (.775, .845, .000), (.768, .850, -.300), (.758, .857, -.700), (.763, .859, -.900), (.752, .872, -1.100), (.734, .890, -1.220), (.716, .900, -1.330)]
RAIL = [(.531, 1.189, -.096), (.516, 1.211, -.200), (.506, 1.224, -.400), (.503, 1.229, -.600), (.497, 1.225, -.780), (.470, 1.214, -.941)]  # arrondi du toit
PB_BAS = [(0, .865, .740), (.150, .864, .742), (.290, .862, .743), (.420, .859, .732), (.560, .854, .705), (.670, .848, .663), (.740, .845, .615), (.771, .844, .572)]
PB_HAUT = [(0, 1.231, .030), (.100, 1.2305, .030), (.200, 1.228, .025), (.300, 1.2225, .012), (.400, 1.213, -.010), (.470, 1.203, -.045), (.531, 1.189, -.096)]
LU_HAUT = [(0, 1.262, -.940), (.150, 1.2585, -.940), (.300, 1.246, -.940), (.400, 1.229, -.941), (.470, 1.214, -.941)]
AXE_PB = [(0, .865, .740), (0, .960, .565), (0, 1.056, .385), (0, 1.147, .205), (0, 1.231, .030)]
AXE_TOIT = [(0, 1.231, .030), (0, 1.256, -.110), (0, 1.270, -.336), (0, 1.2755, -.567), (0, 1.274, -.776), (0, 1.262, -.940)]
AXE_LU = [(-.940, 1.262), (-1.075, 1.236), (-1.225, 1.187), (-1.400, 1.137), (-1.612, 1.070), (-1.840, .990), (-1.910, .960), (-2.021, .908), (-2.050, .890)]
FENETRE_BAS = [(.250, .845), (-.100, .846), (-.450, .853), (-.771, .859)]  # contour noir de la vitre de porte, en (z, y)
FENETRE_HAUT = [(.250, .976), (.173, 1.015), (.097, 1.054), (.019, 1.091), (-.059, 1.126), (-.140, 1.157), (-.225, 1.179), (-.312, 1.191), (-.450, 1.196), (-.663, 1.200)]


def plan(x, front):
    """Galbe de la face avant ou arrière en plan ; les coins viennent de CORNERS."""
    return .24 * x * x if front else .065 * x * x


CORNERS = ((lambda y: float(np.interp(y, [.15, .25, .35, .50, .60], [.26, .31, .25, .21, .19])), .818),
           (lambda y: float(np.interp(y, [.35, .45, .55, .62, .80, .88], [.42, .37, .28, .20, .19, .17])), .795))
SHELL = Shell(KEEL, CREASES, (6, 5, 5, 6, 8, 8, 8, 12, 10, 14), NOSE, TAIL, ((.13, .625), (.33, .898)), plan, ((1.86, 1.38), (-1.98, -1.45)), arch=.352, corners=CORNERS)
front_z, rear_z = SHELL.front_z, SHELL.rear_z


def body(b):
    """Caisse, puis passages de roue élargis vers le bas comme sur la voiture."""
    SHELL.body(b)
    ob = b.bpy.data.objects["caisse"]
    for z in (b.WHEEL_Z, -b.WHEEL_Z):
        for s in (1, -1):
            b.bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=1, depth=.42, location=b.to_bl((s * .80, .270 - b.RIDE, z)), rotation=(0, np.pi / 2, 0))
            cut = b.bpy.context.object
            cut.scale = (.405, .384, 1)
            b.bpy.context.view_layer.update()
            b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
            b.bpy.data.objects.remove(cut)
            b.outward(ob)
    b.shade(ob, 24)


def bubble(rows=58, cols=33):
    """Grande bulle arrière : chaque rang va de l'axe au bord relevé, le verre s'enroulant sur les côtés."""
    edge, axis = np.array(BORD), np.array(AXE_LU)
    side = pchip(-edge[:, 2], edge[:, :2])
    top = np.polynomial.Polynomial.fit(axis[:, 0], axis[:, 1], 4)  # courbe tendue, sans ondulation
    u = np.linspace(0, 1, cols)
    out = []
    for z in -.942 - 1.108 * np.linspace(0, 1, rows):
        (xe, ye), ya = side(-z), float(top(min(z, -.940)))
        out.append(np.stack([xe * u, ye + (ya - ye) * (1 - u ** 2.6), np.full(cols, z)], 1))
    return np.array(out)


def side_line():
    """Haut du flanc vitré : montant, gouttière, puis bord de la bulle jusqu'à la ceinture."""
    edge = np.array(BORD)
    return np.r_[along(PORTE_HAUT, 27), along(GOUTTIERE, 31)[1:], along(edge[edge[:, 2] > -1.35], 24)[1:]]


def cabin(b):
    """Habitacle tendu entre les lignes relevées : montants et toit en tôle, vitres transparentes et leur entourage noir."""
    M, A, T, K = 25, 27, 31, 9
    wind = coons(along(PB_BAS, M), along(PB_HAUT, M), along(AXE_PB, A), along(MONTANT, A))
    roof = coons(along(PB_HAUT, M), along(LU_HAUT, M), along(AXE_TOIT, T), along(RAIL, T))
    back = bubble()
    front = band(along(MONTANT, A), along(PORTE_HAUT, A), .005, K)
    rail = band(along(RAIL, T), along(GOUTTIERE, T), .005 * np.minimum(1, 6 * np.linspace(0, 1, T)), K)
    top, belt = side_line(), along(CEINTURE, 80)[::-1]
    low = np.stack([np.interp(top[:, 2], belt[:, 2], belt[:, k]) for k in (0, 1)] + [top[:, 2]], 1)
    low[:, 1] = np.minimum(low[:, 1], top[:, 1])

    sunk = lambda g, row, d: np.stack([g[row] + d, g[row]])  # bord prolongé sous la tôle
    ob = skin(b, "habitacle", [roof, front, rail, sunk(wind, 0, [0, -.05, .02]), sunk(back, -1, [0, -.05, -.02]), sunk(np.swapaxes(back, 0, 1), -1, [-.01, -.05, 0]),
                               np.stack([low + [-.005, -.05, 0], low])], b.BODY)
    ob["tex"] = b.CARTEX

    order = np.argsort(top[:, 2])
    at = lambda z, line, k: np.interp(z, line[order, 2], line[order, k])

    def flank_x(z, y):
        """Demi-largeur du flanc vitré."""
        yt, yb = at(z, top, 1), at(z, low, 1)
        v = (yt - y) / np.maximum(yt - yb, .02)
        return float(at(z, top, 0) * (1 - v) + at(z, low, 0) * v + .012 * ((yt - yb) / .37) ** 2 * 4 * v * (1 - v))

    outer = [(z, y) for _, y, z in top] + [(z, y) for (_, y, z), q in zip(low[::-1], top[::-1]) if q[1] - y > .003]
    hole = round_poly(FENETRE_BAS + FENETRE_HAUT[::-1] + [(.250, .910)], [.004, 0, 0, .018, .020, *[0] * 8, .004, 0])
    X.side_panel(b, outer, [(hole, X.shrink(hole, .017))], flank_x, GARNITURE)
    # Joint de porte, à travers le montant arrière
    p = [(z, y) for z, y in X.dense(PORTE, .012) if y > .850 and z < 0]
    e = .002
    pts = [(flank_x(z, y), y, z) for z, y in p]
    n = [np.cross((flank_x(z, y + e) - flank_x(z, y - e), 2 * e, 0), (flank_x(z + e, y) - flank_x(z - e, y), 0, 2 * e)) for z, y in p]
    n = [q / np.linalg.norm(q) * np.sign(q[0]) for q in n]
    v, f = X.rail(pts, n, [(-.0016, .0004), (.0016, .0004), (.0016, -.001), (-.0016, -.001)])
    X.merge(b, "joint", [([(s * x, y, z) for x, y, z in v], f) for s in (1, -1)], b.PLASTIC, X.NOIR)

    frames = X.glazing(b, wind, inset(wind, .040, .030, .024), X.NOIR) + X.glazing(b, back, inset(back, .042, .030, .034), X.NOIR)
    I.headliner(b, [roof, front, rail, *frames], GARNITURE)
    X.jonc(b, [MONTANT, PORTE_HAUT + GOUTTIERE[1:], [q for q in BORD if q[2] > -1.30]], GARNITURE)
    X.auvent(b, PB_BAS, NOIRE)
    # Fils dégivrants de la lunette
    glass = inset(back, .042, .030, .034)
    lines = []
    for r in range(8, 52, 4):
        row = lift(glass, -.0012)[r]
        lines.append(np.stack([row + [0, 0, .0007], row - [0, 0, .0007]]))
    skin(b, "degivrage", lines, b.PLASTIC, (.10, .055, .03))


# --- contours relevés, côté gauche, en (z, y) pour le flanc et (x, y) pour les bouts
PHARE = (1.815, 2.016, .400, .660)  # couvercle escamotable : z puis x, minimum et maximum
PORTE = [(.568, .846), (.580, .750), (.586, .652), (.582, .553), (.576, .453), (.565, .352), (.545, .295), (.505, .266), (-.650, .266), (-.695, .290), (-.741, .385), (-.781, .478),
         (-.815, .573), (-.848, .668), (-.868, .762), (-.872, .858), (-.862, .953), (-.828, 1.042), (-.780, 1.125), (-.724, 1.206)]
POIGNEE = [(-.592, .814), (-.748, .814), (-.757, .805), (-.757, .748), (-.748, .738), (-.592, .738), (-.583, .748), (-.583, .805)]
CAPOT = [(.605, .764), (.719, .738), (.898, .735), (1.074, .736), (1.241, .732), (1.402, .727), (1.558, .721), (1.705, .713), (1.840, .702), (2.000, .688)]  # joint capot-aile, (z, x)
NEZ = [(2.010, -.687), (2.026, -.645), (2.062, -.500), (2.092, -.250), (2.104, 0), (2.092, .250), (2.062, .500), (2.026, .645), (2.010, .687)]
JOINT_AV = [(2.026, .588), (2.007, .548), (1.994, .504), (1.984, .455), (1.971, .403), (1.960, .348), (1.950, .291), (1.944, .262)]
TRAPPE = [(-1.500, .690), (-1.512, .678), (-1.640, .678), (-1.652, .690), (-1.652, .800), (-1.640, .812), (-1.512, .812), (-1.500, .800)]  # trappe à essence
VEILLEUSE = [(.418, .584), (.652, .586), (.640, .545), (.625, .526), (.590, .516), (.424, .516)]
BANDEAU = [(.560, .797), (.640, .797), (.690, .792), (.725, .779), (.748, .755), (.760, .722), (.768, .665), (.772, .604), (.560, .604)]  # fond noir des feux
ORANGE = [(.607, .772), (.650, .772), (.690, .767), (.714, .755), (.732, .732), (.742, .700), (.747, .665), (.750, .628), (.607, .628)]
BOUCHE = [(0, .370), (.300, .370), (.372, .366), (.396, .350), (.392, .318), (.374, .284), (.345, .267), (.280, .264), (0, .264)]
FENTE = [(.446, .318), (.590, .325), (.634, .320), (.632, .280), (.610, .267), (.470, .266), (.440, .285)]  # logement de l'antibrouillard
NOIRE, GARNITURE, TISSU = (.026, .026, .029), (.060, .060, .064), (.075, .078, .086)
rect = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def flank(y, z):
    """Demi-largeur de la caisse à cette hauteur, au-dessus du bas de caisse."""
    p = SHELL.net(-z)
    return float(np.interp(y, p[3:10, 1], p[3:10, 0]))


def scoop(b):
    """Prise d'air de l'échangeur, décalée à gauche : plateau qui sort du capot, façade inclinée et bouche."""
    mid, rings = .072, []
    keys = [(.79, .198, .195, .000), (.90, .203, .197, .017), (1.10, .212, .205, .031), (1.30, .222, .215, .042), (1.440, .230, .223, .050), (1.447, .230, .223, .049), (1.605, .236, .232, .001)]
    for z, base, high, tall in keys:
        ring = []
        for x, k in ((-base, None), (-high, 1), (-high + .012, 1), (0, 1), (high - .012, 1), (high, 1), (base, None)):
            floor = above(b, mid + x, z)
            ring.append((mid + x, floor - .012 if k is None else above(b, mid + x * .98, z) + tall - (.004 if abs(x) == high else 0), z))
        rings.append(ring)
    sweep(b, "prise_air", rings, b.PAINT, (1, 1, 1), 28)
    ob = b.bpy.data.objects["prise_air"]
    cut = b.rbox("creux", (mid + .003, .811, 1.500), (.372, .036, .200), b.PLASTIC, b.DARK, 0)
    b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
    b.bpy.data.objects.remove(cut)
    b.shade(ob, 28)
    b.rbox("prise_air_fond", (mid + .003, .811, 1.440), (.374, .040, .060), b.PLASTIC, (.010, .010, .012), 0)


def mirror(b, s):
    """Rétroviseur en obus : pointe devant, coupé net à l'aplomb de la vitre."""
    path = [(.452, .757, .848, .004, .004), (.430, .768, .856, .016, .014), (.400, .776, .868, .030, .026), (.360, .783, .885, .044, .042), (.320, .787, .900, .053, .054),
            (.285, .789, .910, .057, .062), (.262, .789, .913, .056, .064), (.256, .789, .913, .050, .058)]
    rings = []
    for z, x, y, w, h in path:
        a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        rings.append([(s * (x + w * np.sign(np.cos(q)) * abs(np.cos(q)) ** .8 - .16 * h * np.sin(q)), y + h * np.sign(np.sin(q)) * abs(np.sin(q)) ** .8, z) for q in a])
    sweep(b, "retro", rings, b.PAINT, (1, 1, 1), 50)
    glass = [(s * (.789 + .046 * np.cos(q) - .009 * np.sin(q)), .913 + .052 * np.sin(q)) for q in np.linspace(0, 2 * np.pi, 28, endpoint=False)]
    sweep(b, "retro_glace", [[(x, y, z) for x, y in glass] for z in (.258, .2545)], b.CHROME, (.70, .75, .80))
    # Platine noire dans l'angle de la vitre
    rings = [[(s * (x + d), y, z) for d, y in ((-.020, .850), (.004, .850), (.004 - .72 * (t - .850), t), (-.030 - .72 * (t - .850), t))] for z, x, t in ((.262, .776, .968), (.330, .777, .925), (.420, .777, .880))]
    sweep(b, "retro_platine", rings, b.PLASTIC, (.030, .030, .033))


def wing(b):
    """Aileron d'une pièce : lame basse et deux bras qui filent le long de la bulle."""
    half = [  # (x, y, z) : bord avant dessus, bord arrière dessus, bord arrière dessous, bord avant dessous
        ((.708, .903, -1.690), (.722, .903, -1.690), (.722, .886, -1.690), (.708, .886, -1.690)),
        ((.678, .922, -1.800), (.709, .918, -1.820), (.714, .884, -1.820), (.684, .884, -1.800)),
        ((.640, .940, -1.920), (.685, .942, -1.970), (.697, .884, -1.970), (.655, .884, -1.920)),
        ((.603, .952, -1.985), (.655, .962, -2.085), (.668, .902, -2.075), (.625, .900, -2.000)),
        ((.570, .957, -2.018), (.622, .970, -2.168), (.622, .936, -2.158), (.580, .925, -2.030)),
        ((.500, .960, -2.030), (.560, .973, -2.186), (.555, .946, -2.180), (.505, .938, -2.040)),
        ((.300, .964, -2.034), (.320, .977, -2.194), (.320, .952, -2.188), (.300, .944, -2.044)),
        ((.000, .966, -2.036), (.000, .979, -2.197), (.000, .954, -2.191), (.000, .946, -2.046))]
    keys = pchip(np.arange(8), np.array(half).reshape(8, 12))(np.linspace(0, 7, 57)).reshape(-1, 4, 3)
    rings = []
    for f, t, u, g in np.r_[keys, (keys * [-1, 1, 1])[-2::-1]]:
        mix = lambda p, q, s, h=0: tuple(p + (q - p) * s + [0, h, 0])
        rings.append([mix(f, g, .35), mix(f, t, .03, .0005), mix(f, t, .25, .004), mix(f, t, .60, .004), mix(f, t, .95, .001), mix(t, u, .25), mix(t, u, .75), mix(u, g, .05, -.001), mix(u, g, .5, -.002), mix(u, g, .95), mix(f, g, .75)])
    sweep(b, "aileron", rings, b.PAINT, (1, 1, 1), 40)
    for s in (1, -1):
        b.rbox("aileron_pied", (s * .278, .922, -2.085), (.088, .060, .075), b.PAINT, (1, 1, 1), .006, lambda x, y, z: (x, y, z + .25 * y))


def front(b, ob, tole):
    """Face avant : bouche et son radiateur, antibrouillards, veilleuses et clignotants."""
    half = X.round_poly(BOUCHE, [0, 0, .02, .03, .03, .03, .03, 0, 0])
    mouth = half[1:-1] + [(-x, y) for x, y in half[::-1]]
    m = X.Boitier(b, tole, "face", [q for i, q in enumerate(mouth) if math.dist(q, mouth[i - 1]) > 1e-4], lambda x, y: .125 + .06 * (.37 - y), (1,), .016, 0)
    m.carve(ob)
    m.walls(b.PLASTIC, X.NOIR, -.004)
    m.floor(b.PLASTIC, (.030, .030, .033), lambda x, y: .010 * abs(math.sin(y * 420)), .010, slim=.35)
    for x in np.arange(-.36, .361, .045):  # faisceau du radiateur
        I.rod(b, "radiateur", m.at(x, .272, -.108), m.at(x, .362, -.108), .0022, b.METAL, (.05, .05, .054), 6)
    for y in (.300, .335):
        X.tube(b, "calandre", [m.at(x, y, -.050) for x in np.linspace(-.375, .375, 13)], .0042, b.PLASTIC, (.030, .030, .032), 8, 24)

    f = X.Boitier(b, tole, "face", X.round_poly(FENTE, .016), lambda x, y: .004 + .046 * float(X.smooth(.450, .545, x)), step=.010, soft=0)
    f.carve(ob)
    f.walls(b.PAINT, (1, 1, 1), 0)
    f.floor(b.PAINT, (1, 1, 1))
    lamp = X.round_poly(rect(.536, .280, .624, .314), .007)
    f.block(lamp, b.CHROME, (.50, .51, .52), -.050, -.030, lambda x, y: -.010 * (1 - ((x - .580) / .046) ** 2) * (1 - ((y - .297) / .019) ** 2), .005)
    for s in (1, -1):
        X.turned(b, "ampoule", f.at(.580, .297, -.040, s), (0, 0, 1), [(.0005, .013), (.005, .010), (.006, .004), (.006, 0)], b.GLOW, (1, .97, .86), 16, (1,))
    f.block(lamp, b.VERRE, (.9, .92, .95), -.030, -.022, lambda x, y: .0010 * abs(math.sin(x * 420)), .0035, "optique_glace")

    v = X.Boitier(b, tole, "face", X.round_poly(VEILLEUSE, .007), .042, step=.008, soft=0)
    v.carve(ob)
    v.walls(b.PLASTIC, (.05, .05, .055))
    v.floor(b.CHROME, (.62, .63, .65), lambda x, y: .012 * abs(math.sin(x * 130)) + .010 * ((y - .550) / .035) ** 2, .0045)
    for s in (1, -1):
        for x in (.470, .570):
            X.turned(b, "ampoule", v.at(x, .551, -.036, s), (0, 0, 1), [(.0005, .022), (.006, .019), (.0085, .012), (.007, 0)], b.GLOW, (1, .97, .86), 18, (1,))
    v.lens(h=-.0004)
    v.lens(h=-.004, relief=lambda x, y: .0016 * abs(math.sin(x * 370)) + .0008 * abs(math.sin(y * 300)), step=.0042)

    t = X.Boitier(b, tole, "face", X.round_poly(rect(.409, .440, .632, .488), .004), .020, step=.010, soft=0)
    t.carve(ob)
    t.walls(b.PLASTIC, (.03, .03, .032))
    t.floor(b.PLASTIC, (.03, .03, .032))
    t.block(X.round_poly(rect(.4115, .4425, .6295, .4855), .004), b.OPTIQUE, X.AMBRE, -.018, -.003, lambda x, y: .0022 * abs(math.sin(x * 314)), .0034)

    r = X.Boitier(b, tole, "cote", X.round_poly(rect(1.733, .441, 1.888, .485), .004), .014, step=.010, soft=0)
    r.carve(ob)
    r.walls(b.PLASTIC, (.03, .03, .032))
    r.floor(b.PLASTIC, (.03, .03, .032))
    q = X.round_poly(rect(1.735, .443, 1.886, .483), .004)
    r.block(q, b.OPTIQUE, X.AMBRE, -.012, -.002, lambda z, y: .0018 * abs(math.sin(z * 314)), .0034)


def rear(b, ob, tole):
    """Bandeau noir d'une aile à l'autre, feux rouges et ambre en losanges, recul et troisième feu."""
    half = X.round_poly(BANDEAU, [0, 0, 0, 0, 0, 0, 0, .012, 0])[2:-2]
    loop = [(.19, .797), *half, (.19, .604), (-.19, .604), *((-x, y) for x, y in half[::-1]), (-.19, .797)]
    k = X.Boitier(b, tole, "dos", X.dense(loop, .02, False, True), .006, (1,), .014, 0, True)
    k.carve(ob)
    k.walls(b.PLASTIC, X.NOIR, -.0022)
    k.floor(b.OPTIQUE, (.016, .016, .018))
    k.sides = (1, -1)
    # Losanges moulés dans le plastique
    prism = lambda x, y: .0020 * abs(math.sin((x + .62 * y) * 320)) * abs(math.sin((x - .62 * y) * 320))
    red, amber = X.round_poly(rect(.204, .628, .603, .772), .004), X.dense(ORANGE, .012, False, True)
    white, low = X.round_poly(rect(.268, .660, .312, .752), .003), X.round_poly(rect(.338, .607, .523, .622), .003)
    k.block(red, b.BRAKE, X.ROUGE, -.006, .0005, prism, .0060, holes=(white,))
    k.block(amber, b.OPTIQUE, (.80, .30, .03), -.006, .0005, prism, .0060)
    k.block(white, b.OPTIQUE, (.78, .80, .82), -.006, .0005, lambda x, y: .0022 * abs(math.sin(x * 290)) * abs(math.sin(y * 290)), .0036)
    k.block(low, b.BRAKE, X.ROUGE, -.006, .004, lambda x, y: .0010 * abs(math.sin(x * 260)), .0045)
    n = lambda q: [(i, (i + 1) % len(q), len(q) + (i + 1) % len(q), len(q) + i) for i in range(len(q))]
    for q, rgb in ((red, X.ROUGE), (amber, (.80, .30, .03))):
        X.merge(b, "optique_flanc", [([tuple(k.at(x, y, h, s)) for h in (.0006, -.006) for x, y in q], n(q)) for s in (1, -1)], b.OPTIQUE, rgb)
    b.rbox("feu_stop", (0, .850, rear_z(0, .85) - .004), (.115, .020, .020), b.BRAKE, (.5, .01, .01), .003)
    b.rbox("feu_stop_socle", (0, .850, rear_z(0, .85) - .001), (.125, .028, .012), b.PLASTIC, X.NOIR, .003)
    X.turned(b, "serrure", (0, .824, rear_z(0, .824)), (0, 0, -1), [(.013, -.004), (.013, .003), (.011, .0045), (.0004, .0045)], b.CHROME, (.30, .30, .32), 24, (1,))
    X.boxes(b, "serrure_fente", [((0, .824, rear_z(0, .824) - .0046), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.001, .005, .0004))], b.PLASTIC, X.NOIR)
    b.rbox("plaque_ar", (0, .700, rear_z(0, .70) - .003), (.344, .124, .012), b.PLASTIC, X.NOIR, .003)
    X.plaque(b, lambda u, v, h: (-u, .700 + v, rear_z(0, .70) - .0085 - h), .330, .112, .052)


def seams(b, ob, tole):
    """Moulures filées des flancs et des boucliers, puis joints des ouvrants."""
    trace = []
    for y, y1 in ((.491, .491), (.460, .460), (.433, .433)):  # le filet contourne le bouclier avant
        z = tole.at("face", .715, y)[0][2]
        q = [("face", x, y) for x in np.linspace(0, .715, 50)] + [("cote", k, y) for k in np.arange(z - .012, 1.66, -.014)]
        trace.append((None, q, True, False, (1, -1)))
    for av, mi, ar, q in ((.507, .517, .527, .553), (.480, .488, .497, .517), (.446, .455, .460, .480)):
        trace.append(("cote", [(.88, av), (0, mi), (-.885, ar)], True, False, (1, -1)))
        y = lambda z: q + .020 * (-1.70 - z) / .5 - .006
        z = tole.at("dos", .72, y(-2.15))[0][2]
        w = [("dos", x, y(-2.20)) for x in np.linspace(0, .72, 46)] + [("cote", k, float(np.interp(k, [z, -1.70], [y(-2.20), y(-1.70)]))) for k in np.arange(z + .012, -1.71, .014)]
        trace.append((None, w, True, False, (1, -1)))
    X.joints(b, tole, trace, .0034, .0030, dark=False)
    door = [(z, y) for z, y in X.dense(PORTE, .012) if y < (.836 if z > 0 else .848)]
    X.joints(b, tole, [("cote", door, False, False, (1, -1)), ("cote", POIGNEE, False, True, (1, -1)), ("cote", TRAPPE, False, True, (1,)), ("cote", JOINT_AV, True, False, (1, -1)),
                       ("cote", [(-1.985, .590), (-1.985, .345)], False, False, (1, -1)), ("dessus", NEZ, True, False, (1,)), ("dessus", [(-1.36, .728), (-1.69, .724), (-2.03, .702), (-2.075, .675)], True, False, (1, -1))])
    X.joints(b, tole, [("dessus", CAPOT, True, False, (1, -1))])
    # Poignée encastrée : palette et serrure
    for s in (1, -1):
        p = tole.at("cote", -.650, .772, s)[0]
        b.rbox("poignee", p + (s * .001, 0, 0), (.006, .042, .105), b.PAINT, (1, 1, 1), .003)
        X.turned(b, "serrure", tole.at("cote", -.732, .757, s)[0], (s, 0, 0), [(.0095, -.003), (.0095, .0015), (.008, .003), (.0004, .003)], b.CHROME, (.40, .40, .42), 20, (1,))


def interior(b, ob, tole, on):
    """Habitacle noir de la FC : planche à casquette carrée, console verticale, volant à droite, sièges à appuie-tête ajouré, coffre moquetté."""
    front_ = [(0, .705), (.28, .708), (.42, .696), (.56, .668), (.66, .625), (.705, .575), (.738, .500), (.742, -.86)]
    carpet = (.030, .030, .033)
    X.cuve(b, ob, tole, [(front_, .245, carpet, NOIRE), ([(0, -.84), (.45, -.84), (.45, -1.02), (0, -1.02)], .40, carpet, NOIRE), ([(0, -1.0), (.44, -1.0), (.44, -1.96), (0, -1.985)], .61, carpet, NOIRE),
                         ([(0, -.845), (.735, -.845), (.728, -1.0), (.708, -1.15), (.688, -1.3), (.684, -1.65), (.676, -1.90), (.640, -2.0), (0, -2.020)], .775, carpet, NOIRE)])
    # Planche de bord : (y, z) du pied de pare-brise à la casquette, puis la face et le bas
    def section(zf, top, cowl, zr, face, zface, low, zlow):
        return [(low, zf), (top - .02, zf), (top, zf - .012), ((top + cowl) / 2 + .006, (zf + zr) / 2), (cowl, zr + .050), (cowl - .003, zr + .014), (cowl - .012, zr), (cowl - .024, zr + .003), (cowl - .034, zr + .030),
                (face, zface), ((face + low) / 2, zface - .006), (low + .025, zlow), (low, zlow + .012), (low - .002, zlow + .06)]
    flat = section(.690, .846, .862, .435, .770, .445, .555, .425)
    hood = section(.690, .848, .918, .345, .765, .440, .580, .420)
    hood[8] = (.886, .440)  # la planche s'enfonce sous la casquette pour découvrir les cadrans
    edge = section(.545, .838, .850, .400, .770, .415, .560, .400)
    X.shaped(b, "planche", [(-.725, edge), (-.655, [(y, z + .02) for y, z in edge]), (-.560, [(y, z) for y, z in hood]), (-.360, hood), (-.165, hood), (-.085, flat), (.300, flat), (.520, [(y, z - .035 * (z > .6)) for y, z in flat]), (.655, [(y, z + .02) for y, z in edge]), (.725, edge)],
             b.HABITACLE, NOIRE, 90)
    # Combiné : compte-tours au centre, vitesse, jauges
    tilt = .30
    b.rbox("combine", (-.360, .822, .428), (.350, .112, .020), b.PLASTIC, (.010, .010, .011), .004, rot=tilt)
    for x, r, kind in ((-.345, .046, "regime"), (-.443, .043, "vitesse"), (-.262, .029, "turbo"), (-.209, .017, "temp")):
        I.gauge(b, x, .826, .416, r, tilt, kind, rim=(.10, .10, .11))
    for s in (1, -1):  # boîtiers de commandes de part et d'autre
        b.rbox("satellite", (-.360 + s * .190, .826, .372), (.040, .070, .085), b.HABITACLE, GARNITURE, .010)
        for k in range(3):
            b.rbox("satellite_touche", (-.360 + s * .190, .848 - .021 * k, .3285), (.030, .014, .006), b.PLASTIC, (.045, .045, .048), .002)
    X.wheel(b, -.360, .775, .205, mark="mazda")
    # Console : aérateurs, climatisation, autoradio, montre
    b.rbox("console_haute", (0, .690, .432), (.250, .330, .050), b.HABITACLE, GARNITURE, .012, rot=-.10)
    for s in (1, -1):
        X.vent(b, (s * .060, .808, .400), (.050, .026), .10, GARNITURE)
        X.vent(b, (s * .640, .795, .392), (.044, .026), .10, GARNITURE)
    b.rbox("clim", (0, .742, .404), (.205, .052, .010), b.PLASTIC, (.018, .018, .020), .003, rot=-.10)
    b.rbox("clim_ecran", (0, .750, .3985), (.080, .022, .004), b.OPTIQUE, (.02, .10, .09), .001, rot=-.10)
    X.boxes(b, "clim_touches", [((x, .728, .4005), (1, 0, 0), (0, 1, .1), (0, -.1, 1), (.009, .0045, .003)) for x in np.linspace(-.085, .085, 8)], b.PLASTIC, (.12, .12, .125))
    b.rbox("autoradio", (0, .678, .409), (.182, .052, .012), b.PLASTIC, (.012, .012, .013), .002, rot=-.10)
    b.rbox("autoradio_fente", (0, .684, .4025), (.105, .010, .003), b.PLASTIC, (.003, .003, .003), .001, rot=-.10)
    b.rbox("autoradio_ecran", (.052, .667, .4035), (.055, .012, .003), b.OPTIQUE, (.10, .22, .06), .001, rot=-.10)
    X.knobs(b, [((s * .074, .678, .401), .013) for s in (1, -1)], (0, .1, -1), b.PLASTIC, (.05, .05, .053))
    b.rbox("cendrier", (0, .622, .414), (.182, .042, .012), b.PLASTIC, (.03, .03, .032), .004, rot=-.10)
    X.slab(b, "tunnel_garni", [(.445, 0, .420, .125, .180), (.330, 0, .375, .118, .135), (.200, 0, .352, .110, .110), (-.050, 0, .345, .105, .103), (-.300, 0, .350, .102, .108), (-.560, 0, .365, .100, .122), (-.800, 0, .375, .098, .130)], b.HABITACLE, NOIRE, 50, .22)
    X.shifter(b, .130, .462, NOIRE)
    X.handbrake(b, .055, .452, -.180, NOIRE)
    b.rbox("rangement", (-.030, .458, -.120), (.075, .010, .17), b.PLASTIC, (.012, .012, .013), .004)
    X.slab(b, "accoudoir", [(-.300, 0, .470, .075, .018), (-.340, 0, .490, .082, .030), (-.500, 0, .492, .082, .032), (-.560, 0, .484, .076, .024)], b.HABITACLE, GARNITURE, 24)
    b.rbox("boite_gants", (.400, .665, .424), (.340, .150, .016), b.HABITACLE, GARNITURE, .008, rot=.06)
    b.rbox("boite_gants_serrure", (.400, .722, .412), (.050, .016, .006), b.PLASTIC, (.05, .05, .053), .002)
    X.pedals(b, -.360)
    X.door_card(b, .738, -.835, .440, .285, .842, NOIRE, TISSU)
    for s in (1, -1):  # dessus de contre-porte
        X.slab(b, "contre_porte_dessus", [(.500, s * .735, .834, .016, .008), (.400, s * .735, .834, .022, .012), (-.30, s * .728, .838, .022, .012), (-.800, s * .720, .842, .022, .012)], b.HABITACLE, NOIRE, 40)
    # Sièges : dossier d'une pièce, deux ajours sous l'appuie-tête
    for s in (1, -1):
        I.seat(b, s * .370, .440, -.330, NOIRE, TISSU, .36, .245, .56, .046, "integre")
        out, up = np.array([0, math.sin(.36), math.cos(.36)]), np.array([0, math.cos(.36), -math.sin(.36)])
        for k in (1, -1):
            c = np.array([s * .370 + k * .052, .440, -.330]) + up * .585
            X.boxes(b, "ajour", [(c, (1, 0, 0), up, out, (.026, .022, .052))], b.PLASTIC, (.004, .004, .004))
        for z in (-.10, .10):
            I.rod(b, "glissiere", (s * .370 - .16, .262, z), (s * .370 + .16, .262, z), .010, b.METAL, (.12, .12, .13), 8)
        b.rbox("siege_molette", (s * .628, .420, -.300), (.018, .050, .050), b.PLASTIC, (.03, .03, .032), .012)
    # Petits sièges arrière
    for s in (1, -1):
        I.cushion(b, "banquette", [((s * .235, .415, -.700), (1, 0), .185, .050, .014), ((s * .235, .430, -.820), (1, 0), .195, .055, .018), ((s * .235, .425, -.930), (1, 0), .190, .045, .008)], NOIRE)
        I.cushion(b, "dossier_ar", [((s * .235, .470, -.955), (.26, .97), .190, .035, .008), ((s * .235, .600, -.985), (.24, .97), .195, .040, .014), ((s * .235, .745, -1.020), (.22, .98), .180, .030, .006)], NOIRE)
        I.cushion(b, "banquette_milieu", [((s * .235, .462, -.740), (1, 0), .110, .012, 0), ((s * .235, .474, -.880), (1, 0), .115, .012, 0)], TISSU)
    X.belts(b, (.583, 1.050, -.690), (.705, .30, -.640), (.112, .470, -.380))
    # Coffre : dos de banquette, tapis, bacs latéraux, haut-parleurs, cache-bagages roulé, sangles
    b.rbox("dossier_dos", (0, .690, -1.055), (.850, .165, .030), b.HABITACLE, (.036, .036, .039), .010, rot=-.20)
    b.rbox("tapis", (0, .619, -1.520), (.840, .010, .840), b.HABITACLE, (.038, .038, .041), .004)
    X.boxes(b, "tapis_filet", [((x, .625, -1.52), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.0015, .001, .40)) for x in np.linspace(-.36, .36, 9)], b.HABITACLE, (.022, .022, .024))
    I.rod(b, "cache_bagages", (-.62, .800, -1.075), (.62, .800, -1.075), .028, b.HABITACLE, (.030, .030, .033), 24)
    for s in (1, -1):
        b.rbox("cache_support", (s * .640, .800, -1.075), (.040, .070, .075), b.PLASTIC, NOIRE, .010)
        X.turned(b, "haut_parleur", (s * .575, .7795, -1.310), (0, 1, 0), [(.095, 0), (.093, .009), (.082, .011), (.078, .005), (.030, .001), (.0004, .005)], b.PLASTIC, (.022, .022, .024), 40, (1,))
        X.turned(b, "haut_parleur_grille", (s * .575, .7795, -1.310), (0, 1, 0), [(r + d, h) for r in np.linspace(.074, .012, 8) for d, h in ((.003, .007), (0, .0095), (-.003, .007))], b.PLASTIC, (.034, .034, .036), 40, (1,))
        b.rbox("bac", (s * .565, .784, -1.640), (.210, .012, .340), b.HABITACLE, (.036, .036, .039), .006)
        b.rbox("bac_poignee", (s * .500, .792, -1.640), (.030, .006, .080), b.PLASTIC, (.02, .02, .022), .002)
        for z in (-1.16, -1.90):
            X.tube(b, "anneau", [(s * .415, .622, z - .02), (s * .415, .650, z - .014), (s * .415, .650, z + .014), (s * .415, .622, z + .02)], .004, b.CHROME, (.5, .5, .52), 8, 16)
        X.strap(b, "sangle", [(s * .30, .627, -1.12), (s * .30, .628, -1.5), (s * .30, .627, -1.92)], (1, 0, 0), .025, b.HABITACLE, (.018, .018, .020))
    X.room_mirror(b, 1.135, -.030, (0, 1.200, .062))
    X.visors(b, .285, 1.186, -.120, GARNITURE, .10)
    b.rbox("plafonnier", (0, 1.236, -.150), (.110, .016, .075), b.PLASTIC, GARNITURE, .005)
    b.rbox("plafonnier_verre", (0, 1.227, -.150), (.080, .004, .048), b.OPTIQUE, (.70, .70, .66), .001)


def details(b, c):
    ob = b.bpy.data.objects["caisse"]
    tole = X.Tole(b)
    scoop(b)
    wing(b)
    front(b, ob, tole)
    rear(b, ob, tole)
    seams(b, ob, tole)
    glass = X.Tole(b, "caisse", "habitacle", "vitres", "vitre_bord")
    on = lambda x, z: glass.at("dessus", z, x)[0][1]
    X.wiper(b, on, (-.420, .740), (-.360, .725), (-.385, .690), (.080, .672))
    X.wiper(b, on, (.120, .755), (.180, .740), (.120, .690), (.610, .600))
    X.wiper(b, on, (.430, -1.985), (.425, -1.900), (.405, -1.840), (.355, -1.230))
    X.wells(b, ob)
    interior(b, ob, tole, on)
    bas = lambda z: SHELL.net(-z)[1] if abs(z) < 2 else SHELL.net(-z)[0]
    X.chassis(b, ob, bas, [(.030, .200, .900), (0, .196, .420), (0, .196, -.550), (-.050, .196, -.950), (-.250, .172, -1.250), (-.400, .230, -1.480), (-.500, .305, -1.590)])
    X.suspension(b)
    tole.polish(ob)

    X.plaque(b, lambda u, v, h: (.234 + u, .322 + v, front_z(.234, .40) + .007 + h))
    b.rbox("plaque_support", (.234, .322, front_z(.234, .40) + .004), (.342, .112, .006), b.PLASTIC, X.NOIR, .002)
    face = lambda x0, y0: (lambda u, v, h: (x0 + u, y0 + v, front_z(x0 + u, y0 + v) + h))
    dos = lambda x0, y0: (lambda u, v, h: (x0 - u, y0 + v, rear_z(x0 - u, y0 + v) - h))
    X.letters(b, "mazda", .052, face(.300, .550), b.CHROME, (.50, .50, .52), .004, "ariblk.ttf", space=1.02)
    X.letters(b, "mazda", .034, dos(-.560, .848), b.CHROME, (.35, .35, .37), .003, "ariblk.ttf")
    X.letters(b, "RX-7", .038, dos(.560, .848), b.CHROME, (.35, .35, .37), .003, "arialbd.ttf", .15)
    for s in (1, -1):
        mirror(b, s)
        x = s * .30 + .05
        b.rbox("gicleur", (x, tole.at("dessus", .92, x)[0][1] + .003, .92), (.020, .008, .014), b.PLASTIC, b.DARK, .002)
        for k in (.004, -.004):
            b.rbox("gicleur_buse", (x + k, tole.at("dessus", .92, x)[0][1] + .0055, .9125), (.003, .003, .002), b.CHROME, (.4, .4, .42), 0)
    tip = (-.535, .322, -2.150)
    b.lathe("silencieux", [(0, .52), (.075, .50), (.082, .46), (.082, .14), (.070, .10), (0, .10)], (-.500, .310, -2.060), "z", b.METAL, (.30, .30, .31), 40)
    b.lathe("echappement", [(.042, .14), (.053, .14), (.053, -.030), (.049, -.034), (.045, -.028), (.043, .12)], tip, "z", b.CHROME, (.72, .72, .74), 48)
    b.lathe("echappement_fond", [(.0435, -.024), (.0425, .030), (0, .030)], tip, "z", b.PLASTIC, (.01, .01, .012), 30)
    b.rbox("dessous_ar", (.05, .345, -1.980), (1.05, .050, .200), b.PLASTIC, b.DARK, .010)
    for s in (1, -1):
        X.strap(b, "silencieux_attache", [(-.500 + s * .088, .36, -1.75), (-.500 + s * .075, .30, -1.75), (-.500, .222, -1.75)], (0, 0, 1), .025, b.METAL, (.12, .12, .13), .002)


def paint(t, v, c):
    """Dessin de la caisse : couvercles de phares ; tout le reste est en relief."""
    top = v["top"]
    for s in (1, -1):
        top.line(rect(PHARE[0], s * PHARE[2], PHARE[1], s * PHARE[3]), .004, (96, 95, 94), close=True)


CAR = dict(shape=lambda b: (body(b), cabin(b)), details=details, paint=paint, rally=False, realiste=True)
