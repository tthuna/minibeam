"""Nissan Skyline GT-R (BNR34), 1999-2002 : carrosserie modélisée sur mesure, sans les profils de build_cars."""
import numpy as np

import nissan_interieur as N
from car_shape import Shell, above, along, band, coons, rib, rounded, skin, sweep
from cars.skyline_r32 import inset, window
from interior import frame, rod

# --- formes relevées sur la voiture : (x, y) du bas de caisse à l'axe du toit, par section z
KEEL = [  # bas, bas saillant, joint de jupe, bas de porte, pli, flanc, flanc haut, hanche, épaule, arête, axe
    (2.20, [(.70, .262), (.780, .268), (.800, .320), (.806, .400), (.804, .500), (.803, .562), (.780, .606), (.745, .665), (.706, .700), (.640, .718), (0, .738)]),
    (1.90, [(.76, .262), (.828, .268), (.830, .330), (.824, .420), (.819, .520), (.817, .572), (.800, .630), (.766, .700), (.720, .737), (.645, .755), (0, .815)]),
    (1.60, [(.78, .262), (.835, .272), (.842, .340), (.846, .430), (.850, .540), (.853, .610), (.838, .690), (.796, .755), (.738, .799), (.664, .822), (0, .885)]),
    (1.30, [(.78, .255), (.825, .270), (.835, .340), (.843, .430), (.852, .560), (.853, .650), (.841, .725), (.804, .795), (.750, .841), (.680, .868), (0, .932)]),
    (0.95, [(.765, .225), (.792, .238), (.794, .355), (.798, .372), (.832, .530), (.834, .620), (.826, .710), (.803, .800), (.760, .868), (.692, .912), (0, .955)]),
    (0.62, [(.765, .224), (.792, .238), (.794, .358), (.799, .376), (.836, .538), (.8325, .566), (.828, .720), (.805, .820), (.775, .885), (.735, .925), (0, .930)]),
    (0.00, [(.765, .224), (.792, .238), (.796, .362), (.802, .380), (.8425, .550), (.8380, .580), (.832, .740), (.803, .845), (.772, .900), (.730, .930), (0, .940)]),
    (-.50, [(.765, .226), (.795, .240), (.800, .366), (.807, .384), (.8455, .557), (.8415, .586), (.836, .745), (.806, .850), (.770, .912), (.715, .948), (0, .960)]),
    (-.95, [(.775, .230), (.815, .245), (.820, .325), (.822, .345), (.850, .550), (.858, .650), (.856, .762), (.820, .860), (.768, .938), (.690, .985), (0, .990)]),
    (-1.3, [(.78, .260), (.820, .275), (.840, .350), (.850, .430), (.864, .560), (.868, .660), (.858, .788), (.815, .880), (.755, .955), (.655, 1.006), (0, 1.020)]),
    (-1.65, [(.77, .262), (.812, .272), (.835, .350), (.845, .430), (.860, .560), (.866, .650), (.846, .815), (.805, .890), (.735, .970), (.620, 1.018), (0, 1.040)]),
    (-1.95, [(.76, .318), (.800, .328), (.826, .368), (.832, .430), (.838, .560), (.840, .640), (.795, .838), (.772, .892), (.705, .972), (.590, 1.012), (0, 1.030)]),
    (-2.18, [(.74, .338), (.780, .346), (.800, .380), (.806, .430), (.812, .560), (.812, .640), (.768, .835), (.742, .885), (.680, .960), (.570, .998), (0, 1.012)]),
]
CREASES = (4, 5, 6, 9)  # arêtes vives du flanc
# Bouts de caisse : z de la tôle dans l'axe selon la hauteur, puis arrondi en plan
NOSE = [(.26, 2.205), (.30, 2.210), (.40, 2.212), (.545, 2.216), (.572, 2.212), (.606, 2.191), (.66, 2.190), (.70, 2.170), (.738, 2.135)]
TAIL = [(.33, -2.190), (.36, -2.205), (.40, -2.222), (.55, -2.235), (.622, -2.234), (.654, -2.221), (.688, -2.187), (.866, -2.165), (.985, -2.130), (1.012, -2.100)]

# --- habitacle : lignes du côté gauche en (x, y, z), triangulées sur dix images
MONTANT = [(.706, .936, .698), (.673, 1.011, .590), (.638, 1.083, .480), (.602, 1.155, .371), (.561, 1.220, .259), (.512, 1.284, .152)]  # bord du pare-brise
PORTE_HAUT = [(.744, .929, .619), (.695, 1.019, .489), (.647, 1.111, .363), (.605, 1.200, .235)]  # bord noir de la vitre, montant
GOUTTIERE = [(.605, 1.200, .235), (.579, 1.261, .093), (.563, 1.289, -.063), (.553, 1.298, -.224), (.546, 1.302, -.387), (.546, 1.296, -.547), (.564, 1.260, -.698)]
CUSTODE_AR = [(.564, 1.260, -.698), (.608, 1.180, -.831), (.656, 1.089, -.953), (.702, 1.010, -1.027), (.710, .985, -1.030)]
CEINTURE = [(.744, .929, .619), (.744, .911, .277), (.742, .920, -.065), (.730, .939, -.407), (.718, .957, -.749), (.710, .985, -1.030)]
RAIL = [(.512, 1.284, .152), (.505, 1.322, -.080), (.500, 1.336, -.320), (.496, 1.325, -.620), (.491, 1.276, -.912)]  # joint du toit
LUNETTE_BORD = [(.491, 1.276, -.912), (.525, 1.228, -.999), (.549, 1.184, -1.093), (.574, 1.139, -1.187), (.595, 1.095, -1.284), (.610, 1.056, -1.383), (.612, 1.024, -1.487)]
EPAULE = [(.710, .985, -1.030), (.690, 1.004, -1.200), (.660, 1.014, -1.350), (.628, 1.018, -1.505)]
PB_BAS = [(0, .966, .897), (.155, .969, .908), (.308, .969, .897), (.453, .962, .860), (.584, .947, .790), (.706, .936, .698)]
PB_HAUT = [(0, 1.313, .242), (.127, 1.312, .236), (.254, 1.307, .219), (.383, 1.297, .191), (.512, 1.284, .152)]
LU_HAUT = [(0, 1.300, -.940), (.120, 1.303, -.938), (.242, 1.300, -.933), (.367, 1.294, -.925), (.491, 1.276, -.912)]
LU_BAS = [(0, 1.037, -1.668), (.171, 1.037, -1.660), (.339, 1.039, -1.642), (.491, 1.036, -1.590), (.612, 1.024, -1.487)]
AXE_PB = [(0, .966, .897), (0, 1.145, .573), (0, 1.313, .242)]
AXE_TOIT = [(0, 1.313, .242), (0, 1.345, .060), (0, 1.360, -.200), (0, 1.358, -.480), (0, 1.335, -.740), (0, 1.300, -.940)]
AXE_LU = [(0, 1.300, -.940), (0, 1.180, -1.280), (0, 1.037, -1.668)]


def plan(x, front):
    """Galbe de la face avant ou arrière en plan ; les coins sont arrondis à part (voir corners)."""
    return .50 * x * x if front else .16 * x * x


CORNERS = ((lambda y: float(np.interp(y, [.28, .38, .57, .63, .74], [.12, .12, .13, .17, .10])), .835),
           (lambda y: float(np.interp(y, [.30, .60, .75, .95], [.22, .22, .16, .10])), .815))


class Caisse(Shell):
    """Shell dont le pare-chocs avant avance encore vers les coins, en tablette sous les optiques."""

    def joue(self, x, y):
        s = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
        return .050 * float(s(.38, .76, abs(x)) * s(.28, .50, y) * (1 - s(.570, .604, y)))

    def front_z(self, x, y):
        return super().front_z(x, y) + self.joue(x, y)

    def bend(self, b, x, y, z):
        return super().bend(b, x, y, z) + (float(b.smooth(1.55, 2.0, z)) * self.joue(x, y) if z > 1.55 else 0)


SHELL = Caisse(KEEL, CREASES, (4, 4, 4, 6, 9, 8, 10, 10, 8, 10), NOSE, TAIL, ((.26, .738), (.33, 1.012)), plan, ((1.80, 1.50), (-1.95, -1.55)),
              arch=.363, corners=CORNERS)


# --- détails relevés, côté gauche
PIED = ((-.410, 1.278), (-.470, .947)), ((-.508, 1.278), (-.556, .952))  # montant central noir : bords avant et arrière, (z, y)
VOILE = [(.668, 1.066, .392), (.751, .913, .423), (.744, .928, .610), (.705, 1.000, .500)]
PORTE_AV = [(.741, .932, .622), (.782, .846, .682), (.815, .744, .709), (.829, .631, .718), (.834, .517, .711), (.820, .420, .690), (.804, .352, .650), (.798, .333, .600)]
PORTE_AR = [(.750, .957, -.558), (.818, .814, -.599), (.834, .650, -.583), (.828, .485, -.537), (.805, .385, -.470), (.803, .345, -.390), (.803, .333, -.300)]
CAPOT = [(.647, .748, 1.864), (.660, .802, 1.681), (.670, .838, 1.497), (.680, .866, 1.311), (.687, .889, 1.125), (.692, .913, .939), (.694, .943, .753)]
CAPOT_AV = [(-.400, .709, 2.070), (-.316, .732, 2.118), (-.215, .733, 2.130), (0, .737, 2.136), (.215, .733, 2.130), (.316, .732, 2.118), (.400, .709, 2.070)]
AILE_AR = [(.607, 1.011, -2.010), (.706, .978, -1.992), (.764, .887, -1.990), (.793, .777, -1.992), (.795, .727, -1.994)]
PC_AR = [(.795, .727, -1.994), (.811, .690, -1.972), (.829, .674, -1.923), (.861, .654, -1.720), (.866, .628, -1.535)]
PANNEAU = [(.795, .729, -1.992), (.763, .723, -2.050), (.668, .724, -2.102), (.500, .726, -2.142), (.360, .729, -2.160), (.336, .742, -2.160), (.332, .764, -2.158), (.336, .823, -2.153),
           (.349, .891, -2.141), (.366, .917, -2.133), (.410, .940, -2.121), (.500, .982, -2.091), (.516, 1.002, -2.045)]
COFFRE = [(.516, 1.002, -2.045), (.607, 1.001, -1.990), (.655, .992, -1.900), (.668, .997, -1.738), (.660, 1.004, -1.542), (.620, 1.014, -1.500)]
PHARE = [(.378, .607, 2.123), (.393, .658, 2.112), (.405, .712, 2.079), (.503, .725, 2.010), (.600, .733, 1.880), (.655, .733, 1.820), (.693, .723, 1.810), (.735, .697, 1.830),
         (.751, .657, 1.850), (.751, .616, 1.870), (.697, .609, 1.940), (.580, .606, 2.030), (.477, .606, 2.080)]
PROJECTEURS = ((.492, .664, 2.062), .055), ((.654, .669, 1.945), .057)  # centre, rayon
FEUX = ((.636, .863, -2.100), .087), ((.449, .843, -2.137), .073)
CALANDRE = [(0, .558), (.200, .557), (.325, .556), (.343, .575), (.345, .630), (.325, .660), (.270, .675), (.130, .686), (0, .690)]
GRILLE = [(0, .598), (.180, .597), (.285, .595), (.303, .604), (.306, .630), (.292, .650), (.245, .664), (.120, .675), (0, .679)]
BOUCHE = [(0, .288), (.150, .288), (.260, .286), (.312, .300), (.333, .335), (.337, .420), (.318, .462), (.270, .482), (0, .484)]
BOUCHE_FOND = [(0, .322), (.150, .321), (.250, .320), (.292, .330), (.306, .350), (.310, .420), (.294, .452), (.255, .468), (0, .470)]
OUIE = [(.368, .376), (.378, .312), (.420, .299), (.640, .297), (.668, .312), (.672, .345), (.655, .384), (.625, .399), (.400, .401)]
OUIE_FOND = [(.478, .386), (.482, .352), (.500, .345), (.630, .343), (.655, .350), (.660, .368), (.648, .386), (.622, .394), (.500, .396)]
LAME = [  # lame avant : bas du bouclier, puis bord bas de la lame
    ((0, .280, 2.215), (0, .181, 2.238)), ((.136, .272, 2.207), (.145, .181, 2.224)), ((.270, .268, 2.180), (.289, .178, 2.195)), ((.404, .263, 2.140), (.431, .177, 2.155)),
    ((.533, .261, 2.085), (.568, .178, 2.105)), ((.663, .262, 2.010), (.687, .176, 2.030)), ((.771, .265, 1.925), (.771, .172, 1.925)), ((.829, .268, 1.811), (.822, .170, 1.800)),
    ((.835, .264, 1.664), (.831, .168, 1.655))]
CUIR, DRAP, CIEL = (.036, .038, .042), (.075, .082, .092), (.42, .42, .41)
SOL = [(0, .74), (.40, .74), (.62, .64), (.69, .34), (.69, -.86), (.56, -.91), (.56, -1.08), (0, -1.08)]  # cuve de l'habitacle, (x, z)
AMENAGEMENT = dict(
    wide=.668, lip=.40, hood=.040, mid=.034, color=(.026, .027, .030), dials=((.053, .049, "regime"), (-.053, .049, "vitesse"), (.135, .029, "turbo"), (-.131, .024, "temp")), vents=(-.60, .60, -.058, .058),
    seat=(.425, -.42), wheel=(.835, .205), spokes=((.12, .046), (np.pi - .12, .046), (-np.pi / 2, .040)), side=.69, leather=CUIR, cloth=DRAP, liner=CIEL, bolster=.052, back=.61, arm=.655,
    anchor=(.628, 1.120, -.590), bench=(.465, -1.000), bench_top=.975, visor=(.33, 1.268, .165), mirror=(0, 1.236, .235), tunnel=.485, knob=(.62, .63, .65), screen=(.45, .16, .04),
    ground=.224, floor=((-.92, .92, lambda z: .765), (.92, 1.68, lambda z: .355), (-1.68, -.92, lambda z: .355), (1.68, 1.96, lambda z: .70 * SHELL.narrow(z, .27)), (-2.02, -1.68, lambda z: .72 * SHELL.narrow(z, .33))),
    pipes=((.036, [(-.10, .215, 1.10), (-.12, .186, .75), (-.12, .186, -.90), (-.22, .230, -1.12), (-.30, .262, -1.36), (-.30, .285, -1.62), (-.34, .330, -1.86)]),
           (.028, [(-.30, .335, -1.92), (0, .322, -1.95), (.30, .335, -1.92)])),
    mufflers=(((-.12, .188, .10), (.210, .100, .42), .045), ((.395, .345, -1.955), (.230, .115, .200), .045), ((-.395, .345, -1.955), (.230, .115, .200), .045)),
    damper=(.42, .30, .06), spring=(.055, .055, .06))


def surfaces():
    """Grilles de l'habitacle, tendues entre les lignes relevées, et contour des vitres latérales."""
    M, A, T, L, K = 25, 27, 31, 27, 9  # points en travers, et en long : pare-brise, toit, lunette ; bandes
    g = dict(wind=coons(along(PB_BAS, M), along(PB_HAUT, M), along(AXE_PB, A), along(MONTANT, A)), roof=coons(along(PB_HAUT, M), along(LU_HAUT, M), along(AXE_TOIT, T), along(RAIL, T)),
             back=coons(along(LU_HAUT, M), along(LU_BAS, M), along(AXE_LU, L), along(LUNETTE_BORD, L)), front=band(along(MONTANT, A), along(PORTE_HAUT, A), .007, K),
             rail=band(along(RAIL, T), along(GOUTTIERE, T), .007 * (1 - np.linspace(0, 1, T) ** 3), K))
    n = L * 2 // 3
    foot = np.r_[along(CUSTODE_AR, n), along(EPAULE, L - n + 1)[1:]]
    g["rear"] = band(along(LUNETTE_BORD, L), foot, .020 * np.sin(np.pi * np.linspace(0, 1, L) ** .8) ** .8, K + 4)
    top = np.r_[along(PORTE_HAUT, A), along(GOUTTIERE, T)[1:], along(CUSTODE_AR, 24)[1:]]
    return g, top, np.array(CEINTURE)[::-1]


def cabin(b):
    """Habitacle plein, qui sert d'appui aux pièces posées ; vitres() le remplace à la fin par les montants et le toit."""
    g, top, belt = surfaces()
    low = np.stack([np.interp(top[:, 2], belt[:, 2], belt[:, k]) for k in (0, 1)] + [top[:, 2]], 1)
    skin(b, "habitacle", [*g.values(), window(top, low, np.linspace(0, 1, 13))], b.BODY)


def vitres(b):
    """Montants et toit en tôle, vitres transparentes et leur tour noir."""
    b.bpy.data.objects.remove(b.bpy.data.objects["habitacle"])
    g, top, belt = surfaces()
    sunk = np.stack([g["rear"][:, -1], g["rear"][:, -1] - [.01, .05, 0]])  # bord prolongé sous la tôle
    ob = skin(b, "habitacle", [g[k] for k in ("roof", "front", "rail", "rear")] + [sunk], b.BODY)
    ob["tex"] = b.CARTEX
    wind, back = inset(g["wind"], .070, .030, .022), inset(g["back"], .034, .045, .040)
    panes, trim = N.verriere(top, belt, PIED, .017, .020)
    foot = [np.stack([e, e - [0, .04, d]]) for e, d in ((g["wind"][0], -.012), (g["back"][-1], .012))]
    N.vitrage(b, [wind, back, *panes], [*trim, *frame(g["wind"], wind), *frame(g["back"], back), *foot], [g[k] for k in ("roof", "front", "rail", "rear")], CIEL)


def mirror(b, s):
    """Rétroviseur en goutte, sur son pied large au coin de la vitre."""
    rounded(b, "retro", s, [(.920, 1.008, .356, .022, .026), (.917, 1.008, .358, .036, .042), (.906, 1.008, .363, .047, .058), (.885, 1.007, .370, .053, .072), (.860, 1.005, .380, .056, .082),
                   (.820, 1.001, .392, .052, .082), (.790, .995, .405, .043, .072), (.772, .989, .415, .030, .056), (.764, .985, .420, .014, .030)], .62, b.PAINT, (1, 1, 1))
    rounded(b, "retro_pied", s, [(.840, .962, .415, .014, .040), (.800, .960, .430, .022, .062), (.765, .955, .455, .028, .085), (.735, .950, .480, .030, .100), (.690, .945, .490, .026, .090)], .7, b.PAINT, (1, 1, 1))
    rounded(b, "retro_glace", s, [(.911, 1.008, .3055, .028, .004), (.902, 1.008, .3020, .038, .004), (.880, 1.006, .2960, .044, .004), (.830, 1.002, .3040, .041, .004), (.800, .998, .3160, .032, .004)], .6,
            b.CHROME, (.70, .75, .80))


def grip(b):
    """Poignée affleurante : palette, contour et creux de prise dessous."""
    edge = [(.808, .836, -.279), (.802, .855, -.294), (.798, .867, -.499), (.801, .860, -.511), (.813, .829, -.507), (.815, .822, -.480), (.814, .817, -.300), (.812, .822, -.282)]
    cup = [(.815, .819, -.322), (.816, .821, -.468), (.822, .799, -.455), (.825, .789, -.430), (.825, .788, -.365), (.823, .795, -.335)]
    N.lens(b, "poignee_creux", N.path(cup + cup[:1], .008)[:-1], b.PAINT, (.45, .45, .46), .0015)
    N.lens(b, "poignee", N.path(edge + edge[:1], .008)[:-1], b.PAINT, out=.0022, bulge=.004)
    N.joint(b, N.path(edge + edge[:1], .008), .0030, soft=False, out=.0030)
    N.joint(b, [(.805, .850, -.332), (.804, .853, -.458), (.813, .823, -.460)], .0022, soft=False, out=.0068)
    for s in (1, -1):
        b.lathe("serrure", [(.0085, -.002), (.0085, .003), (.006, .0045), (0, .0040)], (s * .8055, .838, -.300), "x", b.CHROME, (.55, .55, .57), 20)


def wing(b):
    """Aileron : deux lames séparées par une fente, joues arrondies, deux pieds évasés."""
    chord = lambda s: (1.150 + .053 * s + .004 * np.sin(np.pi * s), -1.868 - .262 * s)  # dessus de la lame : hauteur et z
    for name, a, c, thick in (("aileron", 0, .60, .024), ("aileron_volet", .67, 1, .030)):
        rings = []
        for x in np.linspace(-.652, .652, 27):
            u = np.r_[0, .03, .10, .25, .5, .75, .95, 1]
            up = [chord(a + (c - a) * q) for q in u]
            down = [(y - thick * np.sqrt(np.sin(np.pi * min(max(q, .04), .5) if a == 0 else np.pi / 2 * (.35 + .65 * q))), z) for (y, z), q in zip(up, u)]
            rings.append([(x, y, z) for y, z in up + down[::-1]])
        sweep(b, name, rings, b.PAINT, (1, 1, 1), 40)
    a = np.linspace(0, np.pi, 22)
    side = [(*reversed(chord(s)),) for s in np.linspace(-.05, 1.02, 14)]
    y0, z0, y1, z1 = side[0][1], side[0][0], side[-1][1], side[-1][0]
    under = [((z0 + z1) / 2 - (z1 - z0) / 2 * -np.cos(q), (y0 + y1) / 2 + (y1 - y0) / 2 * np.cos(q) - .084 * np.sin(q) ** .8) for q in a][1:-1]
    outline = np.array(side + under)
    mid = outline.mean(0)
    for s in (1, -1):
        rings = [[(s * x, y, z) for z, y in mid + (outline - mid) * k] for x, k in ((.640, .95), (.643, .99), (.650, 1), (.660, 1), (.668, .985), (.672, .95))]
        sweep(b, "aileron_joue", rings, b.PAINT, (1, 1, 1), 50)
        rings = []
        for t in np.linspace(0, 1, 16) ** 1.6:  # pied évasé vers le bas
            flare = (1 - t) ** 4
            x0, x1 = .434 + .008 * flare, .408 - .010 * flare
            z0, z1 = -1.905 + .020 * (1 - t) + .012 * flare, -2.052 - .012 * (1 - t)
            row = [(x1, z0 - .02), (x1 + .006, z0), (x0 - .006, z0), (x0, z0 - .02), (x0, z1 + .02), (x0 - .006, z1), (x1 + .006, z1), (x1, z1 + .02)]
            rings.append([(s * x, above(b, s * x, z) * (1 - t) + 1.155 * t - .006 * (1 - t), z) for x, z in row])
        sweep(b, "aileron_pied", rings, b.PAINT, (1, 1, 1), 40)


def splitter(b):
    """Lame avant noire à deux étages, d'une roue à l'autre."""
    n = 40
    up, low = (along([q[k] for q in LAME], n) for k in (0, 1))
    rings = []
    for (x, y, z), (u, v, w) in zip(up, low):
        d = np.array([u, w]) / np.hypot(u, w) if u else np.array([0, 1])
        d = np.array([d[0], 1.4 * d[1]]) / np.hypot(d[0], 1.4 * d[1])
        put = lambda k, h, back: (x + (u - x) * k - d[0] * back, h, z + (w - z) * k - d[1] * back)
        rings.append([put(0, y + .012, .040), put(0, y + .006, .006), put(.2, y - .030, .004), put(.45, v + .036, .006), put(.7, v + .031, -.004), put(1, v + .022, 0), put(1, v + .003, 0), put(1, v, .006),
                      put(1, v, .10), put(0, y - .02, .10)])
    rings = [[(-x, y, z) for x, y, z in r] for r in rings[:0:-1]] + rings
    sweep(b, "lame_avant", rings, b.PLASTIC, (.022, .022, .025), 35)


def optiques(b):
    """Blocs optiques avant et clignotants du bouclier : boîtiers creusés, paraboles, ampoules et glaces."""
    edge = N.adouci([p[:2] for p in PHARE])
    glass = N.nappe(b, edge, 1, 60, 14)
    amber = N.nappe(b, N.adouci([(.712, .626), (.738, .630), (.740, .655), (.727, .692), (.708, .704)]), 1, 14, 10)
    N.joint(b, N.front(b, edge + edge[:1]), .004, soft=False, mat=b.PLASTIC)
    N.alveole(b, edge, .112, shrink=.95, wall=(.008, .008, .009), back=(.008, .008, .009))
    N.pose(b, "phare_glace", glass, b.VERRE, (.20, .21, .22), out=.0015, both=True)
    N.pose(b, "phare_veilleuse", amber, b.CHROME, (.74, .75, .78), out=-.030, ribs=.006, pitch=.010, both=True)
    for (p, r), dip in zip(PROJECTEURS, (False, True)):
        c = np.array(p) - [0, 0, .020]
        if dip:  # code à lentille, dans sa collerette
            N.reflecteur(b, c, r * .92, .040, bulb=.34)
            for s in (1, -1):
                q = (s * c[0], c[1], c[2])
                b.lathe("phare_collerette", [(r * .62, -.030), (r * .64, -.004), (r * .58, .002), (r * .54, -.006)], q, "z", b.CHROME, (.70, .72, .75), 36)
                b.lathe("phare_lentille", [(r * .57, -.006), (r * .48, .008), (r * .28, .017), (0, .020)], q, "z", b.VERRE, (.30, .32, .35), 36, 60)
        else:
            N.reflecteur(b, c, r * .92, .046, bulb=.20)
        for s in (1, -1):
            b.lathe("phare_cerclage", [(r * .96, -.050), (r * 1.00, -.010), (r * 1.02, -.001), (r * .98, .001), (r * .93, -.006)], (s * c[0], c[1], c[2]), "z", b.PLASTIC, (.055, .057, .062), 48)
    fog = N.rounds(.548, .449, .670, .512, .016)
    glass, back = N.nappe(b, fog, 1, 42, 6), N.nappe(b, N.serre(fog, .007), 1, 42, 6)
    N.alveole(b, fog, .040)
    N.pose(b, "clignotant_fond", back, b.CHROME, (.62, .63, .66), out=-.030, ribs=.008, pitch=.016, both=True)
    for s in (1, -1):
        b.lathe("clignotant_ampoule", [(.012, -.012), (.012, .006), (.007, .013), (0, .014)], (s * .609, .481, back[21, 3, 2] - .022), "z", b.OPTIQUE, (.85, .38, .05), 18, 60)
    N.pose(b, "clignotant_glace", glass, b.VERRE, (.20, .21, .22), out=.0010, ribs=.0014, pitch=.008, both=True)


def feux(b):
    """Quatre feux ronds et bandeau de recul : alvéoles, plastiques à facettes et glaces."""
    tri = lambda q: np.abs((q % 1) * 2 - 1) - .5
    for k, (p, r) in enumerate(FEUX):
        glass, inner, edge = N.rond(b, p, r * .97, -1), N.rond(b, p, r * .94, -1, 13, 97), N.rond(b, p, r * 1.02, -1, 2, 49)[-1]
        a, q = np.meshgrid(np.linspace(0, 1, 97), np.linspace(0, 1, 13))
        N.alveole(b, [(p[0] + r * np.cos(t), p[1] + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 48, endpoint=False)], .040, -1, wall=(.02, .02, .022))
        relief = lambda deep, n, m, h: np.dstack([0 * a, 0 * a, deep + h * tri(a * n) * tri(q * m)])
        N.pose(b, "feu", (inner + relief(.013, 24, 3, .010))[6:], b.BRAKE, (.55, .01, .01), -1, both=True, angle=15)
        heart, color = (b.OPTIQUE, (.78, .30, .02)) if k else (b.BRAKE, (.55, .01, .01))
        N.pose(b, "feu_coeur", (inner + relief(.022, 12, 4, .010))[:7], heart, color, -1, both=True, angle=15)
        for s in (1, -1):
            c = (s * p[0], p[1], inner[0, 0, 2])
            b.lathe("feu_cloison", [(r * .47, .024), (r * .47, .004), (r * .43, .004), (r * .43, .024)], c, "z", b.PLASTIC, (.05, .006, .008), 40)
        dome = np.dstack([0 * glass[..., 0], 0 * glass[..., 0], -.007 * (1 - np.linspace(0, 1, 9)[:, None] ** 2) * np.ones((1, 61))])
        N.pose(b, "feu_glace", glass + dome, b.VERRE, (.22, .10, .10), -1, out=.0010, both=True)
        N.joint(b, edge, .006, soft=False, mat=b.PLASTIC)
    # Bandeau au-dessus de la plaque : brouillard rouge à gauche, recul à droite
    for box, mat, color, tint in (((.192, .531, .327, .597), b.OPTIQUE, (.50, .012, .012), (.22, .10, .10)), ((-.327, .531, -.170, .597), b.OPTIQUE, (.80, .80, .78), (.20, .21, .22))):
        q = N.rounds(*box, .014)
        glass, back = N.nappe(b, q, -1, 40, 6), N.nappe(b, N.serre(q, .006), -1, 40, 8)
        N.alveole(b, q, .032, -1, both=False)
        N.pose(b, "feu_bas", back, mat, color, -1, out=-.020, ribs=.007, pitch=.014)
        N.pose(b, "feu_bas_glace", glass, b.VERRE, tint, -1, out=.0010, ribs=.0012, pitch=.007)


def details(b, c):
    # Ouvertures : calandre, bouche, ouïes, échancrure du bouclier arrière
    haut = N.well(b, N.ring(CALANDRE), N.ring(GRILLE), .055)
    bas = N.well(b, N.ring(BOUCHE), N.ring(BOUCHE_FOND), .075)
    for s in (1, -1):
        loop = lambda q: [(s * p[0], p[1]) for p in along([(x, y, 0) for x, y in q + q[:1]], 40)[:-1]]
        N.well(b, loop(OUIE), loop(OUIE_FOND), .045)
    half = [(.646, .20), (.644, .385), (.634, .420), (.606, .441), (.500, .446), (.250, .452)]
    N.carve(b, half + [(-x, y) for x, y in half[::-1]], -2.40, -2.02)
    # Grillages : nid d'abeilles de la calandre, mailles de la bouche et échangeur derrière
    N.grillage(b, "calandre_maille", GRILLE, haut, .0140, (1.25, np.pi - 1.25), .0016, (.030, .030, .033))
    N.grillage(b, "bouche_maille", BOUCHE_FOND, bas, .020, (0, np.pi / 2), .0017, (.028, .028, .030))
    splitter(b)
    for s in (1, -1):
        b.rbox("calandre_nervure", (s * .125, .580, 2.168), (.010, .014, .070), b.PAINT, (1, 1, 1), .003, rot=.55)
    b.rbox("ecusson", (0, .640, 2.155), (.092, .072, .010), b.PLASTIC, (.012, .012, .014), .006)
    N.lettres(b, "GT", 0, .660, .030, 1, b.CHROME, (.72, .73, .76), .005, z=2.160)
    N.lettres(b, "R", 0, .627, .050, 1, b.CHROME, (.72, .73, .76), .005, z=2.160)
    # Plaques ; derrière, un cache peint masque le dessin que la tôle reçoit aussi
    for y, z, low, high in ((.502, 2.234, .4885, .5535), (.484, -2.246, .456, .545)):
        rows = np.array([N.front(b, [(x, h) for x in np.linspace(-.272, .272, 24)], np.sign(z)) + [0, 0, .002 * np.sign(z)] for h in (low, .5 * (low + high), high)])
        skin(b, "plaque_cache", [np.stack([rows[0] - [0, .003, 0], *rows, rows[-1] + [0, .006, 0]])], b.PAINT, both=False)
        b.rbox("plaque", (0, y, z), (.52, .110, .010), b.BODY, (1, 1, 1), .002)["tex"] = b.CARTEX

    # Joints de tôle
    for line in (PORTE_AV, PORTE_AR, CAPOT, AILE_AR, PC_AR, PANNEAU, COFFRE, RAIL):
        N.joint(b, line)
    N.joint(b, [(.798, .333, .600), (.796, .333, .300), (.797, .333, 0), (.803, .333, -.300)])
    N.joint(b, CAPOT_AV, .006, both=False)
    N.joint(b, [(-.336, .762, -2.158), (0, .766, -2.176), (.336, .762, -2.158)], .005, both=False)
    N.joint(b, [(.755, .611, 1.862), (.800, .620, 1.720), (.853, .619, 1.530)])
    for line in ([(.791, .353, .930), (.791, .366, .700)], [(.799, .380, -.480), (.825, .378, -.945)]):
        N.joint(b, line, .003)
    flap = [(-.86, y, z) for z, y in N.rounds(-1.640, .690, -1.500, .815, .020)]  # trappe à essence
    N.joint(b, flap + flap[:1], .0035, both=False, soft=False)
    N.lens(b, "voile", N.path(VOILE + VOILE[:1], .02, False)[:-1], b.PAINT, out=.0060)
    rep = np.array([(.822, .737, .851), (.823, .735, .795), (.827, .711, .795), (.826, .712, .850)])
    N.lens(b, "repetiteur", rep, b.PLASTIC, N.NOIR, .002, rings=3)
    N.lens(b, "repetiteur", rep.mean(0) + (rep - rep.mean(0)) * .84, b.OPTIQUE, (.72, .66, .55), .004, .003, rings=5)

    # Sculpture du bouclier devant la roue, et lèvres des ailes
    N.lens(b, "bouclier_creux", [(.819, .490, 1.739), (.831, .508, 1.671), (.837, .513, 1.654), (.823, .481, 1.706)], b.PAINT, out=.0015, rings=3)
    N.lens(b, "bouclier_aileron", N.path([(.795, .314, 1.830), (.816, .338, 1.765), (.822, .326, 1.725), (.830, .304, 1.690), (.795, .314, 1.830)], .012, False)[:-1], b.PAINT, bulge=.008, out=-.0005, rings=8)
    N.levre(b, 0.86, 0.3715, 0.0045)
    grip(b)
    for s in (1, -1):
        mirror(b, s)
        rib(b, s, [(.374, 2.060), (.436, 1.847), (.483, 1.601), (.521, 1.353), (.573, 1.107), (.603, .880)],
            [(-.075, -.0012), (-.050, .0014), (-.022, .0040), (-.004, .0050), (.006, .0042), (.022, .0008), (.030, -.0012)], .10, .22)
        b.rbox("gicleur", (s * .330, above(b, .330, .985) + .004, .985), (.028, .010, .018), b.PLASTIC, (.02, .02, .022), .004)
        # Échappement : deux sorties jumelées de chaque côté
        for x in (.352, .437):
            b.lathe("echappement", [(.030, .20), (.035, .16), (.035, -.040), (.032, -.043), (.029, -.038), (.028, .10)], (s * x, .352, -2.150), "z", b.CHROME, (.75, .75, .77), 40)
            b.lathe("echappement_fond", [(.029, .03), (0, .03)], (s * x, .352, -2.150), "z", b.PLASTIC, (.01, .01, .012), 24)
        b.rbox("bouclier_ailette", (s * .215, .412, -2.110), (.020, .080, .150), b.PAINT, (1, 1, 1), .006)
    b.rbox("diffuseur", (0, .385, -2.045), (1.230, .130, .060), b.PLASTIC, (.022, .022, .025), .006)
    b.rbox("diffuseur_lame", (0, .305, -2.040), (.560, .016, .220), b.PLASTIC, b.DARK, .006)
    for x in (-.14, -.05, .05, .14):
        b.rbox("diffuseur_ailette", (x, .330, -2.060), (.010, .050, .180), b.PLASTIC, b.DARK, .002)
    for pivot, p, q in (((.030, .900), (-.055, .860), (-.579, .720)), ((.560, .800), (.499, .790), (-.148, .855)), ((.010, -1.640), (.060, -1.610), (.545, -1.480))):
        N.essuie(b, pivot, p, q)
    wing(b)
    # Malle : écusson, inscriptions d'origine et troisième feu stop
    z = N.front(b, [(0, .866)], -1)[0, 2]
    b.lathe("ecusson_bague", [(.032, .004), (.032, -.004), (.028, -.007), (.024, -.004), (.024, .002)], (0, .866, z), "z", b.CHROME, (.66, .67, .70), 40)
    b.rbox("ecusson_barre", (0, .866, z - .003), (.072, .013, .006), b.CHROME, (.66, .67, .70), .002)
    for text, x, y, size in [("GT", -.270, .829, .040), ("R", -.270, .795, .064)] + [(letter, .264 - .0905 * k, .732, .054) for k, letter in enumerate("SKYLINE")]:
        N.lettres(b, text, x, y, size, -1, b.CHROME, *(((.24, .24, .255), .005, "arialbd.ttf") if len(text) == 1 and text != "R" else ((.16, .16, .175), .005)))
    N.lens(b, "feu_stop_cadre", N.front(b, N.rounds(-.092, .973, .092, .999, .008), -1), b.PLASTIC, N.NOIR, .002, both=False)
    N.lens(b, "feu_stop", N.front(b, N.rounds(-.087, .977, .087, .995, .007), -1), b.BRAKE, (.5, .02, .03), .003, .002, False)
    optiques(b)
    feux(b)

    # Vitres, dessous puis habitacle : la caisse est creusée en dernier
    N.dessous(b, AMENAGEMENT)
    N.logements(b)
    base = PB_BAS + CEINTURE[1:] + EPAULE[1:] + LU_BAS[-2::-1]
    N.tablier(b, base)
    vitres(b)
    N.cuve(b, [(N.retrait(N.path(base, .03)[:, [0, 2]], .045), .80), (SOL, .27)], (.024, .025, .027))
    b.shade(b.bpy.data.objects["caisse"], 24)
    N.habitacle(b, PB_BAS, CEINTURE, AMENAGEMENT)
    b.rbox("ecran", (0, .966, .448), (.168, .078, .040), b.PLASTIC, (.014, .014, .016), .010, rot=-.12)
    b.rbox("ecran_dalle", (0, .967, .4270), (.128, .056, .003), b.OPTIQUE, (.03, .10, .20), 0, rot=-.12)
    # Plage arrière et appuis-tête de la banquette
    line = N.path(LU_BAS[:-1], .04)
    skin(b, "plage", [np.stack([line - [0, .012, .004], np.c_[line[:, 0], np.full(len(line), .982), np.full(len(line), -1.13)], np.c_[line[:, 0], np.full(len(line), .88), np.full(len(line), -1.125)]])], b.HABITACLE, N.TISSU, 50)


def paint(t, v, c):
    f, r = v["front"], v["rear"]
    t.plate(f, 0, .502)
    t.plate(r, 0, .484)
    r.line([(-.325, .909), (0, .913), (.325, .909)], .004, (225, 223, 220))  # pli de malle


CAR = dict(shape=lambda b: (SHELL.body(b), cabin(b)), details=details, paint=paint, rally=False, realiste=True)
