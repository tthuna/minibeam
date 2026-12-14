"""Toyota Sprinter Trueno AE86 GT-APEX, livrée panda du magasin de tofu : carrosserie modélisée sur mesure.

src/lamps.rs découpe et anime les phares escamotables."""
import numpy as np

from car_shape import Shell, above, greenhouse, hollow, lining, pchip, rib, rounded, slat, stick, sweep

# --- formes relevées sur la voiture : (x, y) du bas de caisse à l'axe du toit, par section z
KEEL = [  # bas, bas saillant, flanc bas, flanc, pli du pare-chocs, retour, flanc haut, flanc, crête, arête, axe
    (2.17, [(.70, .278), (.745, .300), (.765, .400), (.785, .480), (.790, .592), (.742, .628), (.738, .655), (.732, .680), (.708, .706), (.62, .720), (0, .720)]),
    (2.08, [(.72, .275), (.765, .296), (.780, .400), (.800, .480), (.803, .593), (.748, .629), (.745, .660), (.741, .692), (.712, .739), (.62, .750), (0, .750)]),
    (1.95, [(.74, .270), (.785, .292), (.797, .400), (.810, .480), (.812, .594), (.757, .630), (.755, .665), (.750, .708), (.718, .766), (.63, .778), (0, .778)]),
    (1.65, [(.76, .285), (.800, .308), (.812, .400), (.820, .480), (.822, .596), (.790, .632), (.791, .680), (.785, .758), (.724, .833), (.66, .849), (0, .849)]),
    (1.30, [(.77, .300), (.805, .330), (.812, .420), (.815, .500), (.816, .596), (.812, .626), (.811, .690), (.804, .800), (.728, .891), (.67, .913), (0, .913)]),
    (0.90, [(.76, .250), (.800, .268), (.812, .360), (.818, .480), (.819, .596), (.816, .626), (.813, .700), (.802, .820), (.737, .941), (.69, .966), (0, .966)]),
    (0.65, [(.76, .246), (.800, .264), (.812, .360), (.818, .480), (.819, .596), (.817, .626), (.814, .700), (.804, .820), (.767, .930), (.70, .977), (0, .977)]),
    (0.00, [(.76, .245), (.798, .262), (.812, .360), (.818, .480), (.819, .596), (.817, .626), (.814, .700), (.803, .820), (.769, .929), (.70, .950), (0, .950)]),
    (-.60, [(.76, .246), (.798, .263), (.812, .360), (.817, .480), (.818, .596), (.816, .626), (.812, .700), (.800, .825), (.764, .933), (.70, .960), (0, .960)]),
    (-.95, [(.76, .250), (.798, .268), (.810, .360), (.814, .480), (.815, .596), (.812, .626), (.808, .700), (.796, .830), (.758, .940), (.69, .975), (0, .975)]),
    (-1.3, [(.77, .310), (.800, .335), (.807, .420), (.811, .500), (.813, .596), (.808, .626), (.804, .700), (.793, .835), (.750, .948), (.69, .995), (0, .995)]),
    (-1.65, [(.775, .280), (.800, .315), (.816, .390), (.828, .470), (.829, .593), (.796, .622), (.793, .700), (.784, .835), (.726, .965), (.69, 1.031), (0, 1.031)]),
    (-1.90, [(.768, .285), (.792, .320), (.812, .395), (.826, .470), (.827, .593), (.790, .620), (.787, .700), (.777, .825), (.694, 1.002), (.66, 1.048), (0, 1.048)]),
    (-2.08, [(.758, .300), (.782, .334), (.800, .400), (.817, .472), (.818, .592), (.783, .619), (.780, .700), (.770, .805), (.674, 1.019), (.64, 1.034), (0, 1.034)]),
    (-2.17, [(.742, .308), (.767, .342), (.786, .405), (.802, .474), (.804, .591), (.777, .618), (.774, .700), (.765, .800), (.670, 1.020), (.64, 1.032), (0, 1.032)]),
]
# Bouts de caisse : z de la tôle dans l'axe selon la hauteur, puis arrondi en plan
NOSE = [(.20, 2.075), (.262, 2.108), (.290, 2.115), (.326, 2.112), (.370, 2.126), (.395, 2.138), (.458, 2.188), (.521, 2.194), (.585, 2.195), (.600, 2.188),
        (.616, 2.140), (.630, 2.108), (.645, 2.108), (.690, 2.104), (.715, 2.088), (.760, 2.078)]
TAIL = [(.24, -2.065), (.330, -2.135), (.385, -2.165), (.482, -2.235), (.553, -2.256), (.585, -2.238), (.603, -2.182),
        (.703, -2.175), (.749, -2.172), (.818, -2.157), (.887, -2.131), (.950, -2.113), (.985, -2.103), (1.03, -2.090)]
ROOF = [(.83, .930), (.790, .962), (.752, .985), (.48, 1.161), (.17, 1.330), (.08, 1.357), (-.15, 1.371), (-.55, 1.371), (-.90, 1.359), (-1.10, 1.346), (-1.20, 1.326),
        (-1.35, 1.277), (-1.529, 1.219), (-1.75, 1.132), (-1.95, 1.047), (-1.99, 1.030), (-2.02, .99), (-2.04, .92)]


def plan(x, front):
    """Recul de la tôle du nez ou de la poupe en s'éloignant de l'axe : bouts presque plats, coins serrés."""
    if front:
        return .030 * x * x + .22 * (1 - (1 - min(abs(x) / .815, 1) ** 8) ** .5)
    return .040 * x * x + .17 * (1 - (1 - min(abs(x) / .820, 1) ** 12) ** .5)


SHELL = Shell(KEEL, (4, 5, 8), (6, 6, 6, 8, 4, 5, 8, 14, 8, 14), NOSE, TAIL, ((.20, .760), (.24, 1.03)), plan, ((1.88, 1.50), (-1.98, -1.60)))
front_z, rear_z = SHELL.front_z, SHELL.rear_z


def flank(y, z):
    """Demi-largeur de la caisse à cette hauteur, entre les roues."""
    p = SHELL.net(-z)
    return float(np.interp(y, p[1:9, 1], p[1:9, 0]))


def cabin(b):
    def wall(y, z):
        tuck = .014 * float(b.smooth(-1.25, -1.80, z)) + .042 * float(b.smooth(-1.74, -1.97, z)) + .030 * float(b.smooth(.35, .75, z))
        return .765 - .500 * (y - .931) + .010 * np.sin(np.pi * np.clip((y - .931) / .40, 0, 1)) - tuck
    greenhouse(b, ROOF, .900, wall, .028, .045,
               lambda z, w: z - .100 * w * float(b.smooth(-.05, .60, z)) + .075 * w * float(b.smooth(-1.0, -1.9, z)))


# --- dessin : contours relevés, en (z, y) pour les flancs et (x, y) pour les bouts
VITRE_AV = [(.644, .921), (.420, 1.067), (.231, 1.190), (.067, 1.288), (.008, 1.309), (-.097, 1.316), (-.309, 1.320), (-.553, 1.320), (-.623, .933), (-.094, .929)]
VITRE_AR = [(-.637, 1.320), (-.928, 1.310), (-1.036, 1.292), (-1.334, 1.190), (-1.553, 1.103), (-1.796, 1.012), (-1.781, .986), (-1.743, .955), (-1.206, .949), (-.767, .935)]
PARE_BRISE = [(.775, 0), (.765, .30), (.715, .58), (.668, .712), (.350, .617), (.045, .517), (.070, .30), (.085, 0)]  # (z, x), moitié gauche
LUNETTE = [(-1.965, 0), (-1.952, .30), (-1.905, .56), (-1.870, .612), (-1.800, .606), (-1.500, .552), (-1.225, .500), (-1.195, .470), (-1.205, .25), (-1.210, 0)]
PORTE_AV = [(.640, .915), (.676, .905), (.700, .820), (.717, .724), (.720, .533), (.704, .454), (.671, .341), (.640, .262)]
PORTE_AR = [(-.576, 1.362), (-.643, 1.118), (-.693, .917), (-.717, .657), (-.716, .262)]
BAS, HAUT = .530, .588  # baguette latérale
BANDE = .655  # bas de la teinte claire
ANTI = (.4575, .376, .0680, .044)  # antibrouillards : milieu x, milieu y, demi-largeur, demi-hauteur
GRILLE = (0, .5425, .398, .0285)
CALANDRE = (0, .660, .368, .031)
FEUX = (.270, .634, .795)  # bord intérieur, séparation rouge et orange, bord extérieur
BLACK, TRIM, GOLD = (16, 16, 18), (34, 34, 37), (214, 168, 52)
WHITE, RED, AMBER, YELLOW = (238, 240, 240), (196, 12, 20), (158, 112, 14), (236, 214, 34)
FONT = "YuGothB.ttc"


def arch_trim(b, s, wz):
    """Élargisseur noir autour du passage de roue."""
    rings = []
    for a in np.radians(np.linspace(-9, 189, 45)):
        ring = []
        for r, out in ((.366, -.020), (.366, .018), (.372, .024), (.400, .021), (.424, .010), (.430, -.006)):
            y, z = b.WHEEL_R + .008 + r * np.sin(a), wz + r * np.cos(a)
            ring.append((s * (max(flank(min(max(y, .30), .80), wz), .806) + out), y, z))
        rings.append(ring)
    sweep(b, "elargisseur", rings, b.PLASTIC, (.030, .030, .032), 40)


def strip(b, s, z0, z1, y0, y1, out, mat, color):
    """Baguette qui suit le flanc."""
    rings = []
    for z in np.linspace(z0, z1, 24):
        a, c = flank(y0, z), flank(y1, z)
        rings.append([(s * x, y, z) for x, y in ((a - .006, y0), (a + out * .7, y0), (a + out, y0 + .006), (c + out, y1 - .006), (c + out * .7, y1), (c - .006, y1))])
    sweep(b, "baguette", rings, mat, color, 30)


def outline(b, y, out):
    """Contour de la caisse à cette hauteur, d'un passage de roue arrière à l'autre ; `out` : écart à la tôle."""
    half = [(flank(y, z), SHELL.bend(b, flank(y, z), y, z)) for z in np.linspace(-1.60, SHELL.z0, 34)]
    half += [(x, SHELL.bend(b, x, y, SHELL.z0)) for x in half[-1][0] * np.cos(np.linspace(0, np.pi / 2, 40))[1:]]
    p = np.array(half + [(-x, z) for x, z in half[-2::-1]])
    d = np.gradient(p, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    return p + n * out


def bumper(b):
    """Dessus du pare-chocs arrière, d'une seule pièce : découpée avec la caisse, sa surface paraissait cabossée."""
    levels = [(.628, -.012), (.625, .003), (.602, .004), (.592, .006), (.574, .006), (.571, .002), (.565, .002), (.562, .006), (.548, .006), (.545, -.012)]
    edges = [outline(b, y, out) for y, out in levels]
    sweep(b, "pare_chocs_ar", [[(*e[k][:1], y, e[k][1]) for e, (y, _) in zip(edges, levels)] for k in range(len(edges[0]))], b.PAINT, (1, 1, 1), 32)


def mirror(b, s):
    black = (b.PLASTIC, (.022, .022, .024))
    rounded(b, "retro", s, [(.972, .990, .440, .022, .022), (.968, .990, .442, .038, .036), (.955, .990, .445, .049, .046), (.920, .989, .452, .054, .052), (.860, .988, .462, .054, .054),
                            (.810, .986, .472, .050, .050), (.790, .984, .478, .040, .040), (.782, .983, .480, .022, .022)], .55, *black)
    rounded(b, "retro_pied", s, [(.815, .952, .470, .020, .034), (.780, .948, .490, .026, .050), (.745, .955, .520, .034, .075), (.715, .960, .530, .040, .085)], .7, *black)
    glass = [[(s * x, .990 - h, z + .003), (s * x, .990 + h, z + .003), (s * x, .990 + h, z - .004), (s * x, .990 - h, z - .004)]
             for x, h, z in ((.808, .030, .424), (.820, .041, .418), (.945, .041, .397), (.958, .030, .399))]
    sweep(b, "retro_glace", glass, b.CHROME, (.70, .75, .80))


def details(b, c):
    body = b.bpy.data.objects["caisse"]
    black = dict(mat=b.PLASTIC, color=b.DARK)
    hollow(b, body, *CALANDRE, 2.052)
    hollow(b, body, *GRILLE, 2.135)
    hollow(b, body, -.005, .716, .270, .062, -2.140)  # logement de la plaque arrière
    b.shade(body, 24)
    lining(b, front_z, *CALANDRE, .034)
    lining(b, front_z, *GRILLE, .040)
    lining(b, rear_z, -.005, .716, .270, .062, .022)
    bumper(b)
    for y in (.634, .654, .674):
        slat(b, front_z, y, y + .010, .366, b.PLASTIC, (.028, .028, .030))
    for x in np.linspace(-.34, .34, 7):
        b.rbox("barreau", (x, .5425, front_z(x, .54) - .020), (.008, .056, .020), b.PLASTIC, (.030, .030, .032), 0)
    b.rbox("support_plaque", (0, .390, 2.138), (.550, .132, .088), bevel=.004, **black)  # cache le dessin de la plaque sur la caisse
    front = b.rbox("plaque", (0, .390, 2.188), (.52, .110, .010), b.BODY, (1, 1, 1), .002)
    name = b.rbox("nom", (0, .5425, front_z(0, .54) - .012), (.290, .050, .006), b.BODY, (1, 1, 1), 0)
    rear = b.rbox("plaque_ar", (0, .716, -2.166), (.52, .110, .010), b.BODY, (1, 1, 1), .002)
    name["tex"] = front["tex"] = rear["tex"] = b.CARTEX

    for s in (1, -1):
        mirror(b, s)
        arch_trim(b, s, b.WHEEL_Z)
        arch_trim(b, s, -b.WHEEL_Z)
        strip(b, s, .895, -.905, BAS, HAUT, .016, b.PAINT, (1, 1, 1))
        strip(b, s, .880, -.890, BAS + .016, HAUT - .014, .0185, b.PLASTIC, (.30, .30, .31))
        x, y, w, h = ANTI
        b.rbox("antibrouillard", (s * x, y, front_z(x, y) + .012), (2 * w + .012, 2 * h + .012, .060), bevel=.016, **black)
        b.rbox("antibrouillard_verre", (s * x, y, front_z(x, y) + .042), (2 * w, 2 * h, .012), b.GLOW, (1, .74, .05), .005)
        b.rbox("poignee", (s * (flank(.845, -.52) + .003), .851, -.521), (.016, .030, .166), bevel=.005, **black)
        rib(b, s, [(.420, .965), (.460, 1.665)], [(-.075, -.0012), (-.050, .0010), (-.022, .0030), (-.005, .0040), (.001, .0036), (.008, .0010), (.014, -.0012)], .12, .45)
        b.rbox("gicleur", (s * .280, above(b, s * .280, 1.058) + .003, 1.058), (.016, .008, .016), bevel=.002, **black)
        b.rbox("bavette_ar", (s * .718, .250, -1.690), (.190, .150, .012), bevel=0, **black)
        b.rbox("bavette_av", (s * .735, .232, .905), (.150, .130, .012), bevel=0, **black)
    for p, q in (((-.10, .755), (.50, .690)), ((-.64, .655), (-.06, .745)), ((.262, -1.965), (-.456, -1.915))):
        (x0, z0), (x1, z1) = p, q
        stick(b, "essuie_glace", (x0, above(b, x0, z0) + .012, z0), (x1, above(b, x1, z1) + .014, z1), .016, .012)
    b.rbox("essuie_glace_ar", (.262, above(b, .262, -1.975) + .012, -1.975), (.034, .030, .034), bevel=.008, **black)
    b.lathe("serrure", [(0, .006), (.012, .004), (.013, 0), (.013, -.01)], (0, above(b, 0, -2.04) - .002, -2.04), "y", b.CHROME, (.6, .6, .62), 20)

    tip = (.537, .312, -2.150)
    b.lathe("silencieux", [(0, .42), (.066, .40), (.072, .36), (.072, .13), (.060, .10), (0, .10)], (.42, .300, -2.130), "z", b.METAL, (.06, .06, .062), 30)
    b.lathe("echappement", [(.024, .16), (.032, .16), (.032, -.050), (.028, -.052), (.026, -.040), (.024, .10)], tip, "z", b.METAL, (.10, .10, .105), 30)
    b.lathe("echappement_fond", [(.025, .02), (0, .02)], tip, "z", b.PLASTIC, (.01, .01, .012), 24)
    b.rbox("jupe_ar", (0, .330, -1.990), (1.30, .080, .22), bevel=.010, **black)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def paint(t, v, c):
    f, r, top = v["front"], v["rear"], v["top"]
    sides = v["left"], v["right"]
    whole = lambda half: half + [(z, -x) for z, x in half[::-1]]
    JOINT = (212, 208, 203)
    ink = lambda view, pts: view.poly(pts, BLACK, t.PAINT)

    # --- vitres
    for half in (PARE_BRISE, LUNETTE):
        q = whole(half)
        top.poly(q, t.BLACK, t.MATTE)
        mid = np.mean([z for z, _ in half])
        top.poly([(mid + (z - mid) * .93, x * .965) for z, x in q], (22, 28, 32), t.GLASS)
    for k in np.linspace(.12, .88, 10):  # dégivrage
        z = -1.93 + .68 * k
        top.line([(z + .07 * (x / .6) ** 2, x * (.585 - .085 * k) / .6) for x in np.linspace(-.6, .6, 9)], .002, (60, 45, 35), t.GLASS)
    for s in sides:
        for q in (VITRE_AV, VITRE_AR):
            s.poly(t.grow(q, .004), t.BLACK, t.MATTE)
            c0 = np.mean(q, 0)
            inner = [c0 + (np.array(p) - c0) * (.955, .915) for p in q]
            # Le verre s'arrête sous l'arrondi du toit, qui renverrait le plafond en pointillés
            s.poly([(z, min(y, 1.294)) for z, y in inner], (22, 28, 32), t.GLASS)

    # Joint au pied des vitres : le pli de caisse passe d'une vue à l'autre, la bande noire est dans les deux
    for a in (1, -1):
        top.line([(z, a * (SHELL.net(-z)[8][0] - .001)) for z in np.linspace(.650, -1.760, 30)], .020, t.BLACK, t.MATTE)

    for a in (1, -1):  # et au ras du toit
        top.line([(.010, a * .574), (-.31, a * .572), (-.93, a * .574), (-1.03, a * .580)], .018, t.BLACK, t.MATTE)

    # --- livrée : bas noir, pare-chocs rehaussés de blanc
    for s in sides:
        ink(s, rect(-1.60, 0, 1.62, BANDE))
        ink(s, [(1.60, 0), (2.25, 0), (2.25, .628), (1.88, .630), (1.60, .642)])
        ink(s, [(-1.50, 0), (-2.25, 0), (-2.25, .672), (-2.06, .670), (-1.50, .660)])
        # Pare-chocs : bandeau blanc sous la lèvre devant, dessus blanc derrière
        s.poly(rect(1.585, .532, 2.25, .576), (255, 255, 255), t.PAINT)
        s.poly([(-1.60, .546), (-2.25, .548), (-2.25, .612), (-1.60, .604)], (255, 255, 255), t.PAINT)
        s.line([(-1.60, .560), (-2.25, .562)], .005, (150, 150, 152))
        s.line([(1.57, .606), (2.25, .606)], .030, TRIM, t.MATTE)  # lèvre de caoutchouc
        s.line([(.96, .690), (-.96, .690)], .004, (205, 205, 206))
        s.line([(-1.62, .700), (-2.02, .700)], .004, (205, 205, 206))
        # Joints de tôle
        for q in (PORTE_AV, PORTE_AR):
            s.line([p for p in q if p[1] >= BANDE - .01], .005, JOINT)
            s.line([p for p in q if p[1] <= BANDE + .08], .005, (4, 4, 5))
        s.line([(.640, .258), (-.716, .258)], .004, (4, 4, 5))
        s.line([(-1.796, 1.020), (-2.001, .935), (-2.041, .877), (-2.041, .672)], .005, JOINT)
        s.line([(2.20, .636), (1.875, .634), (1.875, .700), (1.60, .690)][:3], .005, (30, 30, 33))
        s.poly(rect(-.425, .806, -.617, .874), (186, 186, 190), t.PAINT)  # creux de la poignée
        s.disc(-.616, .785, .010, (205, 206, 208), t.LAMP)
        # Clignotants et feux qui tournent sur l'aile
        s.poly([(1.868, .630), (2.25, .630), (2.25, .706), (1.868, .700)], t.BLACK, t.MATTE)
        s.poly([(1.880, .638), (2.030, .638), (2.030, .694), (1.880, .692)], (78, 50, 8), t.LAMP)
        for z in np.arange(1.89, 2.03, .014):
            s.line([(z, .639), (z, .693)], .003, (64, 40, 6), t.LAMP)
        s.poly([(-2.030, .878), (-2.25, .878), (-2.25, .700), (-2.085, .700), (-2.060, .780)], t.BLACK, t.MATTE)
        s.poly([(-2.058, .830), (-2.25, .830), (-2.25, .735), (-2.086, .735)], YELLOW, t.LAMP)
        s.line([(-2.06, .785), (-2.25, .785)], .006, (150, 120, 12), t.LAMP)
    # Enseigne du magasin, à l'avant de la porte à gauche et à l'arrière à droite : elle se lit dans le sens de la marche de l'œil
    for s, mid, small in ((v["left"], .024, -.440), (v["right"], -.049, .414)):
        s.text(mid, .793, "藤原とうふ店", .106, (14, 14, 16), name=FONT, bold=.0045)
        s.text(small, .772, "（自家用）", .046, (14, 14, 16), name=FONT, bold=.0018)
    v["right"].line(rect(-1.766, .618, -1.623, .762), .004, JOINT, close=True)  # trappe à essence

    # --- avant
    ink(f, rect(-.9, 0, .9, .600))
    f.poly(rect(-.9, .580, .9, .632), TRIM, t.MATTE)
    f.poly(rect(-.9, .628, .9, .700), t.BLACK, t.MATTE)
    for s in (1, -1):
        f.poly(rect(s * .628, .531, s * .9, .576), (255, 255, 255), t.PAINT)
        f.poly(rect(s * .407, .507, s * .608, .577), t.BLACK, t.MATTE)
        f.poly(rect(s * .414, .512, s * .601, .572), AMBER, t.LAMP)
        for x in np.arange(.424, .600, .013):
            f.line([(s * x, .514), (s * x, .570)], .003, (150, 92, 8), t.LAMP)
        f.poly(rect(s * .376, .634, s * .706, .694), (150, 128, 18), t.LAMP)
        f.poly(rect(s * .384, .642, s * .698, .690), YELLOW, t.LAMP)
        for x in np.arange(.392, .698, .012):
            f.line([(s * x, .642), (s * x, .690)], .0025, (246, 230, 92), t.LAMP)
        for x in (.43, .54, .65):
            f.disc(s * x, .655, .006, (120, 100, 16), t.LAMP)
        f.poly(rect(s * .716, .638, s * .9, .694), (78, 50, 8), t.LAMP)
        f.line([(s * .80, .30), (s * .80, .50)], .004, (6, 6, 7))
    f.line([(-.78, .300), (.78, .300)], .005, (6, 6, 7))
    f.line([(-.80, .448), (.80, .448)], .005, (6, 6, 7))
    for q in (CALANDRE, GRILLE):
        f.poly(rect(q[0] - q[2] - .004, q[1] - q[3] - .004, q[0] + q[2] + .004, q[1] + q[3] + .004), t.BLACK, t.MATTE)
    t.plate(f, 0, .390)

    # --- arrière
    ink(r, rect(-.9, 0, .9, .672))
    r.poly(rect(-.9, .546, .9, .624), (255, 255, 255), t.PAINT)
    r.line([(-.9, .562), (.9, .562)], .005, (150, 150, 152))
    r.poly(rect(-.9, .672, .9, .882), (24, 24, 27), t.MATTE)
    x0, x1, x2 = FEUX
    rng = np.random.default_rng(86)
    for s in (1, -1):
        r.poly(rect(s * (x0 - .004), .726, s * .9, .836), t.BLACK, t.MATTE)
        r.poly(rect(s * x0, .794, s * x1, .831), RED, t.LAMP)
        for a, b_ in ((x0, .436), (.530, x1)):
            r.poly(rect(s * a, .731, s * b_, .789), (168, 8, 15), t.LAMP)
        r.poly(rect(s * .442, .731, s * .524, .789), (222, 224, 226), t.LAMP)
        r.poly(rect(s * .462, .742, s * .504, .778), (172, 176, 180), t.LAMP)
        r.poly(rect(s * (x1 + .005), .794, s * .9, .831), (250, 232, 40), t.LAMP)
        r.poly(rect(s * (x1 + .005), .731, s * .9, .789), (216, 192, 32), t.LAMP)
        for x in np.arange(x0 + .008, x1, .0125):
            if not .436 < x < .530:
                k = rng.uniform(.72, 1.18)
                r.line([(s * x, .733), (s * x, .787)], .003, (int(min(168 * k, 250)), 8, 14), t.LAMP)
            r.line([(s * x, .796), (s * x, .829)], .003, (int(min(196 * rng.uniform(.8, 1.2), 250)), 14, 20), t.LAMP)
        for x in (.385, .500):
            r.line([(s * x, .794), (s * x, .831)], .004, (110, 6, 10), t.LAMP)
        r.line([(s * .262, .650), (s * .262, .884)], .004, (8, 8, 9), t.MATTE)
        r.line([(s * .80, .33), (s * .80, .44)], .004, (6, 6, 7))
    r.poly(rect(-.277, .650, .267, .782), t.BLACK, t.MATTE)
    t.plate(r, 0, .716)
    r.text(0, .856, "TOYOTA", .036, (206, 208, 210), name="arialbd.ttf")
    r.text(-.512, .858, "SPRINTER", .017, (150, 18, 28), name="arialbi.ttf")
    r.text(.556, .907, "APEX", .042, (30, 30, 33), name="ariblk.ttf")
    r.text(.394, .902, "TWINCAM 16", .020, (30, 30, 33), name="arialbi.ttf")
    r.text(-.512, .918, "TRUENO", .044, (62, 62, 66), name="ariblk.ttf")

    # --- dessus : capot, phares escamotés et retour des teintes sur les arrondis
    for s in (1, -1):
        # Joint du capot, qui contourne la trappe du phare (voir LAMPS dans src/lamps.rs)
        top.line([(.80, s * .690), (1.04, s * .684), (1.50, s * .678), (1.905, s * .672)], .004, JOINT)
        top.line([(2.10, s * .366), (1.905, s * .366), (1.905, s * .672), (2.10, s * .672)], .004, (186, 184, 182))
        top.line([(-1.796, s * .690), (-2.00, s * .700), (-2.06, s * .722)], .004, JOINT)
        # Dessus des pare-chocs
        top.poly([(1.50, s * .785), (1.95, s * .752), (2.02, s * .730), (2.25, s * .730), (2.25, s * .9), (1.50, s * .9)], TRIM, t.MATTE)
        top.poly([(-1.50, s * .785), (-2.00, s * .778), (-2.25, s * .770), (-2.25, s * .9), (-1.50, s * .9)], (255, 255, 255), t.PAINT)
        top.poly([(1.58, s * .774), (-1.57, s * .774), (-1.57, s * .9), (1.58, s * .9)], BLACK, t.PAINT)  # bas de caisse
    xs = np.linspace(-.9, .9, 49)
    top.poly([(front_z(x, .688) + .006, x) for x in xs] + [(2.25, .9), (2.25, -.9)], TRIM, t.MATTE)
    # Nom en relief dans la grille basse
    f.text(0, .5425, "TRUENO", .046, (216, 218, 220), name="ariblk.ttf")


CAR = dict(shape=lambda b: (SHELL.body(b), cabin(b)), details=details, paint=paint, rally=False)
