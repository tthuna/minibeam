"""Nissan Skyline GT-R (BNR32), 1989-1994 : carrosserie modélisée sur mesure, sans les profils de build_cars."""
import numpy as np

from car_shape import Shell, above, along, band, coons, hollow, inside, lift, lining, pchip, rib, rounded, skin, slat, stick, sweep

# --- formes relevées sur la voiture : (x, y) du bas de caisse à l'axe du toit, par section z
KEEL = [  # bas, bas saillant, joint de jupe, bas de porte, pli bas, flanc, flanc haut, pli haut, épaule, arête, axe
    (2.18, [(.70, .175), (.775, .190), (.782, .262), (.782, .285), (.800, .420), (.815, .530), (.812, .600), (.795, .640), (.750, .675), (.655, .697), (0, .722)]),
    (1.90, [(.76, .180), (.800, .195), (.808, .262), (.808, .285), (.825, .420), (.845, .530), (.845, .610), (.826, .678), (.775, .722), (.676, .752), (0, .787)]),
    (1.60, [(.80, .190), (.828, .205), (.836, .270), (.842, .300), (.862, .450), (.872, .560), (.867, .645), (.842, .712), (.782, .762), (.688, .796), (0, .838)]),
    (1.30, [(.79, .215), (.815, .240), (.822, .320), (.832, .345), (.868, .480), (.880, .595), (.873, .690), (.843, .765), (.782, .812), (.696, .838), (0, .882)]),
    (0.95, [(.79, .228), (.815, .262), (.812, .320), (.800, .336), (.842, .490), (.855, .585), (.849, .700), (.822, .810), (.770, .860), (.698, .880), (0, .918)]),
    (0.65, [(.775, .242), (.805, .275), (.800, .326), (.770, .336), (.830, .492), (.842, .570), (.832, .700), (.808, .822), (.762, .890), (.716, .903), (0, .870)]),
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

# --- habitacle : lignes du côté gauche en (x, y, z), triangulées sur huit images, à 3 mm près
MONTANT = [(.711, .906, .683), (.693, .973, .586), (.670, 1.034, .493), (.643, 1.092, .400), (.611, 1.149, .307), (.575, 1.202, .215), (.528, 1.252, .126)]  # bord du pare-brise
PORTE_HAUT = [(.748, .886, .632), (.725, .943, .548), (.700, 1.001, .463), (.673, 1.058, .378), (.645, 1.114, .294), (.616, 1.168, .208), (.591, 1.212, .118)]  # joint de porte, montant
GOUTTIERE = [(.591, 1.212, .118), (.578, 1.241, .030), (.570, 1.260, -.080), (.567, 1.272, -.200), (.566, 1.280, -.320), (.564, 1.2835, -.430), (.558, 1.282, -.540), (.546, 1.277, -.630), (.532, 1.266, -.700)]
CUSTODE_AR = [(.532, 1.266, -.700), (.541, 1.245, -.737), (.578, 1.179, -.807), (.621, 1.100, -.889), (.664, 1.021, -.970), (.708, .938, -1.056)]
CEINTURE = [(.748, .886, .632), (.763, .897, .440), (.758, .900, .280), (.749, .904, .112), (.740, .907, -.056), (.731, .909, -.223), (.724, .912, -.391), (.720, .915, -.558), (.716, .919, -.726), (.712, .926, -.894), (.708, .938, -1.056)]
RAIL = [(.528, 1.252, .126), (.529, 1.281, .000), (.529, 1.298, -.180), (.526, 1.305, -.400), (.516, 1.301, -.620), (.495, 1.287, -.800), (.466, 1.269, -.921)]  # arrondi du toit
LUNETTE_BORD = [(.466, 1.269, -.921), (.512, 1.232, -.972), (.544, 1.186, -1.040), (.570, 1.145, -1.103), (.593, 1.106, -1.168), (.614, 1.069, -1.234), (.633, 1.031, -1.301), (.645, .992, -1.370), (.643, .966, -1.445)]
EPAULE = [(.708, .938, -1.056), (.705, .936, -1.200), (.690, .940, -1.350), (.662, .950, -1.480)]  # pied du montant arrière, posé sur l'aile
PB_BAS = [(0, .933, .873), (.130, .933, .877), (.260, .932, .879), (.387, .929, .873), (.511, .924, .843), (.621, .915, .779), (.711, .906, .683)]
PB_HAUT = [(0, 1.276, .187), (.090, 1.275, .185), (.180, 1.273, .180), (.266, 1.270, .172), (.353, 1.266, .160), (.440, 1.261, .146), (.528, 1.252, .126)]
LU_HAUT = [(0, 1.291, -1.010), (.087, 1.291, -1.011), (.171, 1.290, -1.013), (.255, 1.288, -1.011), (.338, 1.284, -.998), (.410, 1.277, -.967), (.466, 1.269, -.921)]
LU_BAS = [(0, .986, -1.690), (.150, .985, -1.680), (.300, .981, -1.650), (.450, .974, -1.598), (.570, .968, -1.530), (.643, .966, -1.445)]
AXE_PB = [(0, .933, .873), (0, 1.020, .706), (0, 1.1095, .532), (0, 1.196, .358), (0, 1.276, .187)]
AXE_TOIT = [(0, 1.276, .187), (0, 1.294, .130), (0, 1.315, -.020), (0, 1.331, -.200), (0, 1.338, -.420), (0, 1.334, -.650), (0, 1.317, -.850), (0, 1.291, -1.010)]
AXE_LU = [(0, 1.291, -1.010), (0, 1.232, -1.170), (0, 1.160, -1.325), (0, 1.070, -1.520), (0, .986, -1.690)]
PIED = ((-.428, 1.283), (-.539, .912)), ((-.494, 1.283), (-.612, .912))  # montant central noir : bord avant et arrière, (z, y) en haut et en bas


def plan(x, front):
    """Galbe de la face avant ou arrière en plan ; les coins sont des quarts de cercle (voir corners)."""
    return .33 * x * x if front else .10 * x * x


# Rayon des coins selon la hauteur : large au pare-chocs, serré à l'arête d'épaule, comme sur la vidéo
CORNERS = ((lambda y: float(np.interp(y, [.30, .55, .68, .80], [.21, .19, .13, .10])), .826),
           (lambda y: float(np.interp(y, [.35, .60, .78, .86, 1.0], [.26, .24, .16, .09, .08])), .822))
SHELL = Shell(KEEL, CREASES, (6, 5, 5, 9, 8, 16, 9, 12, 8, 14), NOSE, TAIL, ((.10, .745), (.30, .945)), plan, ((1.82, 1.38), (-1.98, -1.45)),
              corners=CORNERS)
front_z, rear_z = SHELL.front_z, SHELL.rear_z


def cabin(b):
    """Habitacle tendu entre les lignes relevées : montants, toit et vitrages se touchent exactement."""
    M, A, T, L, K = 25, 27, 31, 27, 9  # points en travers, et en long : pare-brise, toit, lunette ; bandes
    wind = coons(along(PB_BAS, M), along(PB_HAUT, M), along(AXE_PB, A), along(MONTANT, A))
    roof = coons(along(PB_HAUT, M), along(LU_HAUT, M), along(AXE_TOIT, T), along(RAIL, T))
    v = np.linspace(0, 1, T)[:, None]
    back = coons(along(LU_HAUT, M), along(LU_BAS, M), along(AXE_LU, L), along(LUNETTE_BORD, L))
    # Montants : avant, au ras du toit, puis arrière jusqu'à l'aile
    front = band(along(MONTANT, A), along(PORTE_HAUT, A), .007, K)
    rail = band(along(RAIL, T), along(GOUTTIERE, T), .007 * (1 - v[:, 0] ** 3), K)
    edge = along(LUNETTE_BORD, L)
    foot = np.r_[along(CUSTODE_AR, L * 3 // 5), along(EPAULE, L - L * 3 // 5 + 1)[1:]]
    rear = band(edge, foot, .020 * np.sin(np.pi * np.linspace(0, 1, L) ** .8) ** .8, K + 4)
    # Vitres latérales : de la ligne du toit à la ceinture, à peine galbées
    top = np.r_[along(PORTE_HAUT, A), along(GOUTTIERE, T)[1:], along(CUSTODE_AR, 24)[1:]]
    belt = np.array(CEINTURE)[::-1]
    low = np.stack([np.interp(top[:, 2], belt[:, 2], belt[:, k]) for k in (0, 1)] + [top[:, 2]], 1)
    side = window(top, low, np.linspace(0, 1, 13))

    sunk = lambda g, row, d: np.stack([g[row] + d, g[row]])  # bord prolongé sous la tôle
    ob = skin(b, "habitacle", [wind, roof, back, front, rail, rear, side, sunk(wind, 0, [0, -.05, .02]), sunk(back, -1, [0, -.05, -.02]),
                               sunk(np.swapaxes(side, 0, 1), -1, [0, -.05, 0]), sunk(np.swapaxes(rear, 0, 1), -1, [-.01, -.05, 0])], b.BODY)
    ob["tex"] = b.CARTEX

    # Vitrages rapportés : fond noir, puis verre en retrait du bord
    black = dict(mat=b.PLASTIC, color=(.012, .012, .014), angle=50)
    skin(b, "vitres_fond", [lift(g, .0012) for g in (wind, back)] + [lift(side, .0012)], **black)
    panes = [lift(inset(wind, .030, .075, .032), .0026), lift(inset(back, .034, .030, .050), .0026)]
    for z0, z1 in ((None, PIED[0]), (PIED[1], None)):
        panes.append(lift(pane(top, belt, z0, z1), .0030))
    glass = skin(b, "vitres", panes, b.BODY, angle=50)
    glass["tex"], glass["patch"] = b.CARTEX, VERRE


def window(top, low, v):
    """Vitre latérale : colonnes de la ligne haute `top` à la ceinture `low`, avec un léger galbe vers l'extérieur."""
    v = np.asarray(v)[None, :, None]
    g = top[:, None] * (1 - v) + low[:, None] * v
    tall = (top[:, 1] - low[:, 1])[:, None]
    g[..., 0] += .012 * (tall / .37) ** 2 * (4 * v * (1 - v))[..., 0]
    return g


def inset(grid, start, end, side):
    """Partie d'une vitre en retrait de ses bords, en mètres : en bas, en haut et sur le côté ; l'axe reste ouvert."""
    a, c = grid.shape[:2]
    long = np.linalg.norm(np.diff(grid, axis=0), axis=2).sum(0).mean()
    wide = np.linalg.norm(np.diff(grid, axis=1), axis=2).sum(1)
    i = np.linspace(start / long, 1 - end / long, a) * (a - 1)
    out = np.empty_like(grid)
    for r, at in enumerate(i):
        k = min(int(at), a - 2)
        row = grid[k] * (1 - at + k) + grid[k + 1] * (at - k)
        j = np.linspace(0, 1 - side / np.interp(at, np.arange(a), wide), c) * (c - 1)
        out[r] = np.stack([np.interp(j, np.arange(c), row[:, q]) for q in range(3)], 1)
    return out


def pane(top, belt, z0, z1, gap=.020, sill=.016):
    """Verre d'une porte ou d'une custode, rang par rang ; z0, z1 : bords inclinés, ou la ligne du toit."""
    order = np.argsort(top[:, 2])
    roof_y = lambda z: np.interp(z, top[order, 2], top[order, 1])
    belt_y = lambda z: np.interp(z, belt[:, 2], belt[:, 1])
    zs = np.linspace(-1.05, .63, 1200)
    slope = np.gradient(roof_y(zs), zs)
    line = roof_y(zs) - gap * np.sqrt(1 + slope ** 2)  # ligne du toit, en retrait
    peak = zs[line.argmax()]
    lean = lambda e, y: np.interp(y, [e[1][1], e[0][1]], [e[1][0], e[0][0]])
    front = (lambda y: np.interp(y, line[zs >= peak][::-1], zs[zs >= peak][::-1])) if z0 is None else lambda y: lean(z0, y)
    rear = (lambda y: np.interp(y, line[zs <= peak], zs[zs <= peak])) if z1 is None else lambda y: lean(z1, y)
    edge = z1 or z0
    high = min(line.max(), np.interp(lean(edge, 1.26), zs, line)) - .0005
    rows = []
    for t in np.linspace(0, 1, 34):
        y = .905 + (high - .905) * (1 - (1 - t) ** 1.5)
        zf, zr = front(y), rear(y)
        z = np.linspace(zf, zr, 30)
        yy = np.maximum(y, belt_y(z) + sill) if t < .12 else np.full(30, y)
        tz, bz = roof_y(z), belt_y(z)
        v = (tz - yy) / np.maximum(tz - bz, 1e-6)
        xt, xb = np.interp(z, top[order, 2], top[order, 0]), np.interp(z, belt[:, 2], belt[:, 0])
        rows.append(np.stack([xt * (1 - v) + xb * v + .012 * ((tz - bz) / .37) ** 2 * 4 * v * (1 - v), yy, z], 1))
    return np.array(rows)


# --- dessin : contours relevés, côté gauche, en (x, y, z)
PHARE = [(.329, .684, 2.108), (.389, .691, 2.091), (.506, .699, 2.052), (.623, .697, 2.002), (.677, .693, 1.971), (.709, .689, 1.946), (.736, .683, 1.917),
         (.758, .673, 1.898), (.774, .662, 1.874), (.787, .650, 1.861), (.799, .637, 1.846), (.806, .620, 1.839), (.812, .603, 1.831), (.799, .601, 1.860),
         (.784, .597, 1.886), (.760, .597, 1.923), (.731, .594, 1.956), (.693, .595, 1.989), (.650, .594, 2.017), (.530, .591, 2.080), (.408, .590, 2.122),
         (.309, .589, 2.149), (.311, .634, 2.121)]
AMBRE = PHARE[4:19] + [(.652, .617, 2.003), (.658, .641, 1.994), (.668, .667, 1.983)]
VERRE = (.935, .925)  # coin libre du dessin, peint couleur vitre
PORTE = [(.651, .887), (.673, .825), (.706, .773), (.707, .668), (.702, .493), (.690, .405), (.664, .329), (.605, .327), (.053, .335), (-.491, .340), (-.531, .389),
         (-.579, .472), (-.583, .650), (-.577, .818), (-.558, .896), (-.544, .920)]
CAPOT = [(1.960, .662), (1.845, .671), (1.732, .679), (1.615, .685), (1.492, .691), (1.366, .695), (1.237, .697), (1.109, .698), (.983, .698), (.862, .697), (.742, .694)]
PANNEAU = [(.764, .661), (.764, .695), (.761, .725), (.751, .760), (.738, .797), (.726, .815), (.713, .834), (.665, .839), (.615, .841), (.540, .842), (.460, .841), (.421, .837),
           (.385, .832), (.360, .815), (.338, .797), (.328, .773), (.319, .750), (.325, .728), (.331, .707), (.351, .692), (.372, .677), (.432, .669), (.500, .666), (.602, .664)]
FEUX = [(.636, .753), (.417, .757)]
CALANDRE = (0, .6470, .304, .0485)
BOUCHE = (0, .363, .345, .0745)  # milieu x, milieu y, demi-largeur, demi-hauteur
FENTES = [(.575, .390, .098, .019), (.582, .337, .088, .019), (.510, .230, .112, .017)]
SILVER, RED, WHITE = (190, 193, 198), (205, 54, 50), (208, 210, 214)


def mirror(b, s):
    """Rétroviseur arrondi et son pied, qui prolongent la ligne de la porte."""
    rounded(b, "retro", s, [(.925, .981, .300, .030, .024), (.920, .981, .304, .044, .036), (.908, .980, .311, .050, .046), (.880, .979, .326, .053, .054), (.845, .977, .345, .054, .058),
                   (.812, .974, .363, .052, .058), (.790, .970, .376, .046, .050), (.780, .967, .382, .034, .038), (.775, .965, .385, .016, .018)], .45, b.PAINT, (1, 1, 1))
    # Bras en coin, du bas du boîtier jusqu'au pied du montant
    rounded(b, "retro_pied", s, [(.846, .938, .372, .016, .034), (.815, .934, .392, .022, .050), (.790, .926, .425, .025, .070), (.768, .914, .475, .020, .076), (.754, .901, .530, .010, .060),
                   (.746, .892, .570, .004, .030)], .55, b.PAINT, (1, 1, 1))
    glass = [[(s * x, .980 - h, z + .003), (s * x, .980 + h, z + .003), (s * x, .980 + h, z - .004), (s * x, .980 - h, z - .004)]
             for x, h, z in ((.790, .032, .3185), (.798, .039, .3145), (.895, .037, .2685), (.903, .030, .2645))]
    sweep(b, "retro_glace", glass, b.CHROME, (.70, .75, .80))


def grip(b, s):
    """Poignée encastrée : palette bombée au-dessus d'une fente, dans un creux aux coins arrondis."""
    rings = []
    for z in np.linspace(-.333, -.505, 23):
        t = abs(z + .419) / .086
        tall = .021 * (1 - .55 * max(t - .72, 0) / .28)  # bouts arrondis
        x = flank(.824, z)
        rings.append([(s * (x + o), .824 + tall * k, z) for k, o in ((-1, -.006), (-1, .004), (-.6, .0075), (.2, .0070), (.8, .0045), (1, .0005), (1, -.006))])
    sweep(b, "poignee", rings, b.PAINT, (1, 1, 1), 40)


def flank(y, z):
    """Demi-largeur de la caisse à cette hauteur, au-dessus du pli bas."""
    p = SHELL.net(-z)
    return float(np.interp(y, p[4:9, 1], p[4:9, 0]))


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
    skin = b.bpy.data.objects["caisse"]

    hollow(b, skin, *BOUCHE, 2.085)
    hollow(b, skin, *CALANDRE, 2.085)  # calandre
    for x, y, w, h in FENTES:
        for s in (1, -1):
            hollow(b, skin, s * x, y, w, h, 1.955)
    b.shade(skin, 24)
    lining(b, front_z, *BOUCHE, .050)
    lining(b, front_z, *CALANDRE, .026)
    for x, y, w, h in FENTES:
        for s in (1, -1):
            lining(b, front_z, s * x, y, w, h, .022)
    # Lames à fleur de tôle, plus larges que l'ouverture : elles rejoignent les optiques
    flush = lambda x, y: front_z(x, y) + .0025
    slat(b, flush, .659, .688, .318, b.PAINT, (1, 1, 1))
    slat(b, flush, .623, .651, .312, b.PAINT, (1, 1, 1))
    plate = b.rbox("plaque", (0, .412, 2.226), (.52, .110, .010), b.BODY, (1, 1, 1), .002)
    plate["tex"] = b.CARTEX

    for s in (1, -1):
        mirror(b, s)
        grip(b, s)
        rib(b, s, [(.260, 1.045), (.255, 1.250), (.256, 1.400), (.262, 1.600)], [(-.040, -.0012), (-.024, .0012), (-.008, .0038), (.002, .0042), (.010, .0030), (.020, .0008), (.030, -.0012)])
        b.rbox("gicleur", (s * .255, above(b, s * .255, 1.06) + .003, 1.06), (.022, .008, .014), b.PLASTIC, b.DARK, .002)
        b.rbox("crochet", (s * .485, .440, rear_z(.485, .44) - .012), (.012, .052, .044), b.PLASTIC, b.DARK, .004)
        for x, y in FEUX:
            round_light(b, s * x, y)
    # Essuie-glaces posés au bas du pare-brise et de la lunette
    for p, q in (((.10, .905), (.56, .770)), ((-.44, .825), (.02, .900)), ((0, -1.600), (-.470, -1.500))):
        (x0, z0), (x1, z1) = p, q
        stick(b, "essuie_glace", (x0, above(b, x0, z0) + .010, z0), (x1, above(b, x1, z1) + .012, z1), .016, .012)
    b.rbox("essuie_glace_ar", (0, above(b, 0, -1.625) + .012, -1.625), (.040, .035, .050), b.PLASTIC, b.DARK, .008)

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

    # Couleur des vitres, hors de toute projection
    r.poly([(-1.16, -.2), (-1.46, -.2), (-1.46, .6), (-1.16, .6)], (22, 28, 32), t.GLASS)
    for s in sides:
        # Joints de tôle
        seam(s, PORTE)
        seam(s, [(1.86, .606), (1.64, .606), (1.50, .606)])
        seam(s, [(-.583, .828), (-1.157, .831), (-1.645, .840), (-2.10, .844)], .003)
        seam(s, [(.95, .285), (.661, .322), (.053, .330), (-.511, .334), (-.95, .342)], .003)
        seam(s, [(-2.085, .669), (-2.060, .667), (-2.032, .559), (-2.012, .417), (-1.997, .335)])
        seam(s, [(2.10, .262), (1.95, .264), (1.64, .262)], .003)
        # Creux de la poignée : contour arrondi et fente sombre
        s.line([(-.345, .776), (-.490, .776), (-.506, .788), (-.508, .812), (-.498, .838), (-.478, .849), (-.350, .849), (-.332, .836), (-.330, .790)], .003, (60, 60, 64), close=True)
        s.poly([(-.352, .787), (-.484, .787), (-.490, .802), (-.346, .802)], t.BLACK, t.MATTE)
        s.poly([(.838, .548), (.872, .548), (.874, .586), (.836, .586)], SILVER, t.LAMP)  # écusson GT-R
        s.poly([(.842, .553), (.868, .553), (.869, .568), (.841, .568)], RED, t.LAMP)
    # Trappe à essence : un joint fin, aux coins arrondis
    v["right"].line([(-1.612, .650), (-1.600, .662), (-1.598, .761), (-1.610, .773), (-1.752, .773), (-1.764, .761), (-1.768, .662), (-1.756, .650)], .002, JOINT, close=True)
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
    block(*CALANDRE)
    block(*BOUCHE)
    for x, y, w, h in FENTES:
        block(x, y, w, h)
        block(-x, y, w, h)
    for y in np.arange(.300, .436, .013):  # grillage
        f.line([(-.33, y), (.33, y)], .0025, (40, 41, 45), t.MATTE)
    f.line([(-.80, .262), (.80, .262)], .004, JOINT)
    t.plate(f, 0, .412)
    top.disc(2.050, 0, .012, SILVER, t.LAMP)
    top.disc(2.050, 0, .007, (90, 92, 96), t.LAMP)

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


CAR = dict(shape=lambda b: (SHELL.body(b), cabin(b)), details=details, paint=paint, rally=False)
