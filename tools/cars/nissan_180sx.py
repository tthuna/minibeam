"""Nissan 180SX (RPS13), 1991-1995 : carrosserie modélisée sur mesure, phares escamotables fermés."""
import numpy as np

import nissan_interieur as N
from car_shape import Shell, above, along, band, coons, rib, rounded, skin, sweep
from cars.skyline_r32 import inset, window
from interior import frame, rod

# --- formes relevées sur la voiture ; les porte-à-faux sont raccourcis de 8 % pour tenir dans la texture
KEEL = [  # bas, bas saillant, bas de caisse, baguette basse, ventre, ligne, flanc haut, épaule, arête, axe
    (2.12, [(.72, .195), (.775, .212), (.795, .285), (.815, .420), (.822, .500), (.818, .545), (.765, .575), (.700, .595), (.600, .608), (0, .625)]),
    (1.85, [(.76, .195), (.812, .215), (.820, .285), (.826, .420), (.824, .500), (.820, .545), (.798, .610), (.750, .665), (.672, .700), (0, .722)]),
    (1.62, [(.79, .197), (.818, .222), (.822, .300), (.826, .420), (.830, .520), (.838, .605), (.825, .680), (.780, .735), (.704, .770), (0, .790)]),
    (1.30, [(.79, .206), (.820, .235), (.822, .300), (.835, .420), (.845, .550), (.853, .660), (.846, .735), (.810, .785), (.725, .822), (0, .846)]),
    (0.95, [(.78, .222), (.808, .238), (.818, .275), (.846, .430), (.862, .570), (.866, .688), (.848, .765), (.805, .820), (.732, .848), (0, .900)]),
    (0.62, [(.78, .224), (.806, .238), (.820, .281), (.852, .440), (.868, .580), (.876, .694), (.858, .780), (.812, .838), (.752, .866), (0, .900)]),
    (0.00, [(.78, .226), (.806, .240), (.828, .296), (.860, .450), (.874, .590), (.876, .708), (.858, .800), (.812, .870), (.766, .893), (0, .910)]),
    (-.50, [(.78, .228), (.806, .242), (.834, .306), (.858, .450), (.869, .580), (.866, .712), (.842, .815), (.805, .882), (.764, .906), (0, .930)]),
    (-.95, [(.78, .228), (.806, .242), (.832, .310), (.854, .455), (.862, .590), (.856, .724), (.828, .828), (.785, .895), (.738, .917), (0, .950)]),
    (-1.3, [(.78, .240), (.810, .255), (.828, .320), (.845, .460), (.850, .600), (.845, .730), (.815, .845), (.760, .915), (.688, .941), (0, .985)]),
    (-1.62, [(.77, .250), (.805, .270), (.822, .330), (.832, .460), (.838, .605), (.834, .737), (.802, .860), (.735, .940), (.600, .984), (0, 1.008)]),
    (-1.85, [(.76, .260), (.796, .280), (.815, .340), (.823, .460), (.828, .615), (.814, .742), (.785, .866), (.728, .945), (.600, .990), (0, 1.008)]),
    (-2.05, [(.74, .290), (.785, .300), (.805, .350), (.812, .460), (.815, .628), (.785, .735), (.772, .850), (.735, .935), (.630, .972), (0, .985)]),
]
CREASES = (2, 8)  # arêtes vives du flanc
# Bouts de caisse : z de la tôle dans l'axe selon la hauteur, puis arrondi en plan
NOSE = [(.195, 2.100), (.220, 2.142), (.285, 2.170), (.330, 2.186), (.420, 2.208), (.500, 2.219), (.548, 2.225), (.562, 2.205), (.612, 2.110), (.625, 2.085)]
TAIL = [(.290, -2.060), (.314, -2.078), (.360, -2.100), (.440, -2.150), (.500, -2.215), (.570, -2.234), (.625, -2.235), (.642, -2.205), (.680, -2.075), (.700, -2.066), (.862, -2.062),
        (.930, -2.058), (.965, -2.050), (.985, -2.020)]

# --- habitacle : lignes du côté gauche en (x, y, z), triangulées sur huit images
MONTANT = [(.733, .866, .671), (.688, .977, .534), (.635, 1.078, .392), (.579, 1.174, .249), (.517, 1.242, .096)]  # bord du pare-brise
PORTE_HAUT = [(.754, .866, .569), (.715, .986, .418), (.660, 1.100, .268), (.607, 1.204, .112)]
GOUTTIERE = [(.607, 1.204, .112), (.570, 1.270, -.059), (.568, 1.288, -.249), (.567, 1.294, -.446), (.547, 1.291, -.643), (.509, 1.270, -.835)]
RAIL = [(.517, 1.242, .096), (.510, 1.292, -.060), (.506, 1.312, -.249), (.504, 1.317, -.446), (.502, 1.306, -.643), (.509, 1.270, -.835)]
LUNETTE_BORD = [(.509, 1.270, -.835), (.521, 1.222, -1.072), (.535, 1.158, -1.308), (.549, 1.079, -1.509), (.562, .997, -1.708)]
CEINTURE = [(.754, .866, .569), (.766, .890, .096), (.769, .903, -.379), (.749, .914, -.852), (.687, .939, -1.316), (.562, .997, -1.708)]
PB_BAS = [(0, .914, .900), (.208, .911, .890), (.412, .904, .858), (.597, .892, .795), (.733, .866, .671)]
PB_HAUT = [(0, 1.256, .115), (.176, 1.254, .113), (.350, 1.249, .107), (.517, 1.242, .096)]
LU_HAUT = [(0, 1.312, -.890), (.170, 1.308, -.882), (.340, 1.294, -.860), (.509, 1.270, -.835)]
LU_BAS = [(0, 1.021, -1.806), (.148, 1.020, -1.802), (.295, 1.017, -1.786), (.435, 1.011, -1.757), (.562, .997, -1.708)]
AXE_PB = [(0, .914, .900), (0, 1.100, .505), (0, 1.256, .115)]
AXE_TOIT = [(0, 1.256, .115), (0, 1.302, -.050), (0, 1.331, -.250), (0, 1.339, -.450), (0, 1.332, -.680), (0, 1.312, -.890)]
AXE_LU = [(0, 1.312, -.890), (0, 1.190, -1.330), (0, 1.021, -1.806)]


def plan(x, front):
    """Galbe de la face avant ou arrière en plan ; les coins sont arrondis à part (voir corners)."""
    return .20 * x * x if front else .08 * x * x


CORNERS = ((lambda y: float(np.interp(y, [.25, .40, .55, .62], [.30, .34, .36, .30])), .835),
           (lambda y: float(np.interp(y, [.30, .62, .69, .95], [.28, .30, .16, .12])), .822))
SHELL = Shell(KEEL, CREASES, (4, 4, 6, 8, 10, 10, 10, 9, 10), NOSE, TAIL, ((.195, .625), (.290, .985)), plan, ((1.80, 1.50), (-1.88, -1.50)), arch=.360, corners=CORNERS)


# --- détails relevés, côté gauche
COUVERCLE = (1.770, .380, 2.040, .655)  # rectangle levé par le jeu : z arrière, x intérieur, z avant, x extérieur
CAPOT = [(.733, .866, .671), (.731, .834, 1.190), (.708, .778, 1.580), (.656, .714, 1.770)]
CAPOT_AV = [(-.380, .645, 1.990), (-.200, .651, 2.006), (0, .653, 2.016), (.200, .651, 2.006), (.380, .645, 1.990)]
NEZ_COTE = [(.656, .600, 1.985), (.700, .612, 1.920), (.750, .618, 1.850), (.785, .606, 1.820), (.800, .575, 1.812), (.818, .500, 1.808), (.821, .410, 1.804), (.818, .310, 1.799), (.806, .222, 1.794)]
PORTE_AV = [(.765, .872, .610), (.829, .790, .681), (.865, .688, .732), (.857, .525, .725), (.833, .372, .703), (.806, .230, .671)]
PORTE_AR = [(.770, .912, -.612), (.842, .803, -.602), (.867, .679, -.592), (.867, .550, -.573), (.855, .424, -.549), (.838, .335, -.515), (.833, .308, -.470), (.833, .301, -.388)]
PC_COTE = [(.808, .661, -1.905), (.804, .640, -1.917), (.791, .500, -1.920), (.768, .330, -1.920), (.762, .275, -1.918)]
PC_ARRIERE = [(-.808, .661, -1.905), (-.730, .678, -2.012), (-.400, .682, -2.058), (0, .682, -2.070), (.400, .682, -2.058), (.730, .678, -2.012), (.808, .661, -1.905)]
LEVRE = [(-.700, .945, -1.987), (-.571, .961, -2.025), (-.263, .974, -2.034), (0, .976, -2.036), (.263, .974, -2.034), (.571, .961, -2.025), (.700, .945, -1.987)]
MALLE = [(.571, .961, -2.025), (.567, .915, -2.034), (.565, .860, -2.036)]
MALLE_COTE = [(.571, .961, -2.025), (.590, .985, -1.900), (.562, .997, -1.712)]
LIGNE = [(.863, .686, 1.016), (.881, .698, .517), (.876, .709, .017), (.862, .717, -.483), (.843, .723, -.983), (.830, .731, -1.460), (.814, .740, -1.890)]
BAGUETTE = [(.846, .424, .938), (.857, .442, .566), (.861, .450, .194), (.859, .449, -.178), (.852, .452, -.551), (.852, .455, -.923)]
SEUIL = [(.804, .280, .675), (.816, .286, .389), (.826, .293, .084), (.837, .303, -.221), (.845, .311, -.515)]
RAINURE = [(.687, .406, 2.067), (.758, .421, 1.982), (.812, .424, 1.842), (.826, .415, 1.655)]
PIED = ((-.566, 1.241), (-.503, .923)), ((-.650, 1.241), (-.622, .926))  # montant central : bords avant et arrière, (z, y)
BOUCHE = [(0, .222), (.200, .222), (.345, .224), (.362, .236), (.357, .290), (.345, .350), (.325, .378), (.240, .384), (0, .386)]
BOUCHE_FOND = [(0, .240), (.200, .240), (.320, .242), (.334, .250), (.330, .290), (.318, .344), (.302, .364), (.230, .370), (0, .372)]
OUIE = [(.424, .362), (.520, .368), (.650, .364), (.676, .350), (.672, .285), (.655, .274), (.560, .278), (.440, .290), (.426, .304)]
CLIGNOTANT = N.adouci([(.392, .452), (.418, .482), (.470, .505), (.560, .518), (.655, .514), (.690, .498), (.698, .460), (.680, .434), (.570, .432), (.450, .430), (.408, .440)])
AMBRE = N.adouci([(.446, .468), (.474, .498), (.530, .509), (.584, .512), (.577, .438), (.500, .441)], 1)
BLANC = N.adouci([(.590, .512), (.652, .508), (.676, .492), (.680, .462), (.668, .443), (.583, .438)], 1)
FEU = N.adouci([(.744, .760), (.741, .800), (.716, .834), (.690, .847), (.600, .853), (.374, .847), (.374, .765)], k=.10)  # rouge ; bande ambre dessous
FEU_BAS = N.adouci([(.747, .748), (.744, .712), (.700, .704), (.436, .704), (.404, .730), (.386, .748)], k=.10)
FEUX = N.adouci([(.752, .756), (.750, .806), (.722, .842), (.692, .856), (.600, .862), (.364, .856), (.364, .750), (.378, .742), (.398, .722), (.432, .696), (.702, .696), (.752, .706)], k=.13)  # tour du bloc
NICHE = [(-.272, .420), (.272, .420), (.272, .567), (-.272, .567)]
CUIR, DRAP, CIEL = (.030, .031, .033), (.058, .062, .068), (.30, .30, .295)
SOL = [(0, .74), (.40, .74), (.62, .64), (.69, .34), (.69, -.86), (.56, -.91), (.56, -1.08), (0, -1.08)]  # cuve de l'habitacle, (x, z)
COFFRE = [(0, -1.06), (.54, -1.06), (.50, -1.58), (.30, -1.66), (0, -1.68)]
AMENAGEMENT = dict(
    wide=.672, lip=.40, hood=.044, mid=0, color=(.022, .023, .025), dials=((.052, .048, "vitesse"), (-.052, .048, "regime"), (.133, .029, "turbo"), (-.129, .024, "temp")), vents=(-.60, .60, -.058, .058),
    seat=(.385, -.42), wheel=(.795, .215), spokes=((.35, .040), (np.pi - .35, .040), (-np.pi / 2 - .45, .030), (-np.pi / 2 + .45, .030)), side=.69, leather=CUIR, cloth=DRAP, liner=CIEL, back=.59, arm=.610,
    anchor=(.632, 1.060, -.600), bench=(.415, -1.000), bench_top=.850, visor=(.33, 1.206, .055), mirror=(0, 1.172, .125), tunnel=.450, screen=(.04, .30, .16),
    ground=.216, floor=((-.92, .92, lambda z: .765), (.92, 1.68, lambda z: .355), (-1.68, -.92, lambda z: .355), (1.68, 2.08, lambda z: .69 * SHELL.narrow(z, .25)), (-2.00, -1.68, lambda z: .73 * SHELL.narrow(z, .30))),
    pipes=((.030, [(-.10, .208, 1.10), (-.12, .182, .75), (-.12, .182, -.88), (.10, .185, -1.05), (.245, .235, -1.22), (.30, .272, -1.50), (.50, .300, -1.80)]),),
    mufflers=(((-.12, .184, .10), (.190, .092, .40), .042), ((.558, .306, -1.880), (.230, .105, .180), .042)), damper=(.05, .05, .055), spring=(.10, .10, .11))


def surfaces():
    """Grilles de l'habitacle, tendues entre les lignes relevées, et contour des vitres latérales."""
    M, A, T, L, K = 25, 27, 31, 31, 9  # points en travers, et en long : pare-brise, toit, lunette ; bandes
    t = np.linspace(0, 1, T)[:-1]
    g = dict(wind=coons(along(PB_BAS, M), along(PB_HAUT, M), along(AXE_PB, A), along(MONTANT, A)), roof=coons(along(PB_HAUT, M), along(LU_HAUT, M), along(AXE_TOIT, T), along(RAIL, T)),
             back=coons(along(LU_HAUT, M), along(LU_BAS, M), along(AXE_LU, L), along(LUNETTE_BORD, L)), front=band(along(MONTANT, A), along(PORTE_HAUT, A), .006, K),
             rail=band(along(RAIL, T)[:-1], along(GOUTTIERE, T)[:-1], .007 * (1 - t ** 3), K))
    return g, np.r_[along(PORTE_HAUT, A), along(GOUTTIERE, T)[1:], along(LUNETTE_BORD, L)[1:]], np.array(CEINTURE)[::-1]


def cabin(b):
    """Habitacle plein, qui sert d'appui aux pièces posées ; vitres() le remplace à la fin par les montants et le toit."""
    g, top, belt = surfaces()
    low = np.stack([np.interp(top[:, 2], belt[:, 2], belt[:, k]) for k in (0, 1)] + [top[:, 2]], 1)
    skin(b, "habitacle", [*g.values(), window(top, low, np.linspace(0, 1, 13))], b.BODY)


def vitres(b):
    """Montants et toit en tôle, vitres transparentes et leur tour noir."""
    b.bpy.data.objects.remove(b.bpy.data.objects["habitacle"])
    g, top, belt = surfaces()
    sheet = [g[k] for k in ("roof", "front", "rail")]
    skin(b, "habitacle", sheet, b.BODY)["tex"] = b.CARTEX
    wind, back = inset(g["wind"], .055, .028, .020), inset(g["back"], .050, .040, .035)
    panes, trim = N.verriere(top, belt, PIED, .020, .012)
    foot = [np.stack([e, e - [0, .04, d]]) for e, d in ((g["wind"][0], -.012), (g["back"][-1], .012))]
    N.vitrage(b, [wind, back, *panes], [*trim, *frame(g["wind"], wind), *frame(g["back"], back), *foot], sheet, CIEL)


def jonc(b, pts, w=.010, h=.0035):
    """Baguette saillante couleur caisse, soulignée d'un trait sombre."""
    for s in (1, -1):
        line = N.path([(s * x, y, z) for x, y, z in pts])
        p, n = N.snap(b, line, 0)
        d = np.cross(np.gradient(p, axis=0), n)
        d /= np.linalg.norm(d, axis=1)[:, None]
        d *= np.where(d[:, 1] < 0, -1, 1)[:, None]
        skin(b, "baguette", [np.stack([p + d * w * u + n * h * v for u, v in ((-.55, -.3), (-.45, .7), (-.15, 1), (.15, 1), (.45, .7), (.55, -.3))], 1)], b.PAINT, (1, 1, 1), 40, False)
        N.joint(b, line - d * w * .80, .0035, both=False, mat=b.PLASTIC)


def mirror(b, s):
    """Rétroviseur : coque anguleuse sur un pied court, au coin de la vitre."""
    rounded(b, "retro", s, [(.984, .950, .262, .022, .026), (.978, .950, .262, .042, .046), (.956, .950, .270, .058, .066), (.920, .948, .290, .065, .078), (.870, .943, .320, .061, .078),
                   (.830, .938, .350, .050, .066), (.800, .931, .378, .034, .048), (.784, .926, .398, .014, .026)], .42, b.PAINT, (1, 1, 1))
    rounded(b, "retro_pied", s, [(.812, .914, .372, .012, .040), (.790, .908, .395, .022, .062), (.765, .900, .425, .030, .080), (.735, .892, .450, .034, .090), (.712, .886, .470, .036, .096)], .7, b.PAINT, (1, 1, 1))
    rounded(b, "retro_glace", s, [(.966, .950, .2010, .032, .004), (.950, .950, .2020, .046, .004), (.910, .948, .2180, .053, .004), (.865, .943, .2420, .050, .004), (.835, .939, .2840, .038, .004)], .6,
            b.CHROME, (.70, .75, .80))


def optiques(b):
    """Clignotants avant et feux arrière : alvéoles, plastiques striés, ampoules et glaces."""
    tri = lambda q: np.abs((q % 1) * 2 - 1) - .5
    glass, amber, clear = (N.nappe(b, q, 1, n, 8) for q, n in ((N.serre(CLIGNOTANT, .004), 60), (AMBRE, 50), (BLANC, 40)))
    N.alveole(b, CLIGNOTANT, .042)
    N.pose(b, "clignotant", amber, b.OPTIQUE, (.80, .16, .015), out=-.010, ribs=.003, pitch=.009, both=True)
    N.pose(b, "position", clear, b.CHROME, (.70, .71, .73), out=-.026, ribs=.008, pitch=.013, both=True)
    for s in (1, -1):
        b.lathe("position_ampoule", [(.011, -.012), (.011, .004), (.007, .011), (0, .012)], (s * .632, .476, clear[20, 4, 2] - .018), "z", b.GLOW, (.5, .47, .40), 18, 60)
    N.pose(b, "clignotant_glace", glass, b.VERRE, (.20, .21, .22), out=.0005, ribs=.0012, pitch=.008, both=True)
    # Blocs arrière : rouge à prismes en haut, ambre en bas, cloison entre les deux
    glass, red, low = (N.nappe(b, q, -1, n, m) for q, n, m in ((N.serre(FEUX, .004), 90, 12), (FEU, 110, 25), (FEU_BAS, 110, 7)))
    N.alveole(b, FEUX, .045, -1, wall=(.02, .02, .022))
    relief = np.zeros(red.shape)
    relief[..., 2] = .015 + .007 * tri(red[..., 0] / .0183) * tri(red[..., 1] / .0165) + .006 * (red[..., 0] < .606)
    N.pose(b, "feu", red + relief, b.BRAKE, (.55, .01, .01), -1, both=True, angle=12)
    N.pose(b, "feu_bas", low, b.OPTIQUE, (.72, .20, .02), -1, out=-.014, ribs=.0035, pitch=.011, both=True)
    for line in ([(.362, .7565), (.752, .7565)], [(.606, .757), (.606, .860)], [(.516, .698), (.516, .756)]):
        q = np.array([glass.reshape(-1, 3)[np.hypot(*(glass[..., :2].reshape(-1, 2) - e).T).argmin()] for e in np.linspace(*line, 20)])
        q[:, :2] = np.linspace(*line, 20)
        d = np.array([.0022, 0, 0]) if line[0][0] == line[1][0] else np.array([0, .0040, 0])
        rows = [q - d + [0, 0, .030], q - d + [0, 0, .003], q + d + [0, 0, .003], q + d + [0, 0, .030]]
        skin(b, "feu_cloison", [np.array(rows)], b.PLASTIC, (.05, .008, .010), 30)
    N.pose(b, "feu_glace", glass, b.VERRE, (.22, .10, .10), -1, out=.0008, ribs=.0012, pitch=.009, both=True)
    # Bandeau rouge sombre entre les feux, feux de recul et serrure
    box = N.rounds(-.360, .749, .360, .857, .006)
    glass, back = N.nappe(b, N.serre(box, .003), -1, 90, 6), N.nappe(b, N.serre(box, .005), -1, 150, 6)
    recul = [N.nappe(b, N.rounds(s * .262 - .046, .788, s * .262 + .046, .823, .006), -1, 40, 8) for s in (1, -1)]
    rims = [N.nappe(b, N.rounds(s * .262 - .052, .782, s * .262 + .052, .829, .008), -1, 20, 5) for s in (1, -1)]
    N.alveole(b, box, .030, -1, wall=(.02, .02, .022), both=False)
    N.pose(b, "bandeau", back, b.OPTIQUE, (.20, .004, .008), -1, out=-.012, ribs=.004, pitch=.012)
    N.pose(b, "bandeau_glace", glass, b.VERRE, (.20, .06, .06), -1, out=-.0008)
    for g, r in zip(recul, rims):
        N.pose(b, "recul_cadre", r, b.PLASTIC, (.03, .03, .032), -1, out=.0006)
        N.pose(b, "recul", g, b.OPTIQUE, (.72, .73, .72), -1, out=.0030, ribs=.0028, pitch=.010)
    z = glass[60, 2, 2]
    b.lathe("serrure", [(.0085, 0), (.0085, -.003), (.006, -.0045), (0, -.004)], (.120, .776, z), "z", b.CHROME, (.62, .62, .64), 20)


def embleme(b, p, r):
    """Écusson rond couché sur le nez : bague et barre chromées."""
    top, nor = N.snap(b, [p], 0)
    at = lambda q, h: N.disc(b, p, q, 41) + nor[0] * h
    skin(b, "ecusson", [np.array([at(r, -.004), at(r, .003), at(r * .90, .0050), at(r * .78, .0045), at(r * .74, -.001)])], b.CHROME, (.62, .63, .66), 40, False)
    d = np.array([0, nor[0][2], -nor[0][1]])
    bar = [top[0] + np.array([x, 0, 0]) + d * v + nor[0] * h for x in (-r * 1.12, r * 1.12) for v, h in ((-.007, -.002), (-.007, .0055), (.007, .0055), (.007, -.002))]
    sweep(b, "ecusson_barre", [[tuple(q) for q in bar[:4]], [tuple(q) for q in bar[4:]]], b.CHROME, (.62, .63, .66), 30)


def details(b, c):
    # Bouche, ouïes sous les clignotants et niche de la plaque arrière
    fond = N.well(b, N.ring(BOUCHE), N.ring(BOUCHE_FOND), .080)
    for s in (1, -1):
        loop = np.array([(s * p[0], p[1]) for p in along([(x, y, 0) for x, y in OUIE + OUIE[:1]], 34)[:-1]])
        N.well(b, [tuple(p) for p in loop], loop.mean(0) + (loop - loop.mean(0)) * .93, .035)
        for y in (.300, .320, .340):  # grille
            rod(b, "ouie_grille", (s * .432, y, 2.132), (s * .668, y, 2.042), .0028, b.PLASTIC, (.03, .03, .032), 8)
        for x, z in ((.480, 2.124), (.550, 2.097), (.620, 2.070)):
            rod(b, "ouie_grille", (s * x, .284, z - .010), (s * x, .362, z - .004), .0028, b.PLASTIC, (.03, .03, .032), 8)
    N.grillage(b, "bouche_lamelle", BOUCHE_FOND, fond, .022, (0,), .003, (.028, .028, .030))
    N.carve(b, NICHE, -2.40, -2.135)
    b.shade(b.bpy.data.objects["caisse"], 24)
    b.rbox("niche", (0, .494, -2.133), (.550, .150, .004), b.PAINT, (1, 1, 1), 0)

    # Plaques ; à l'avant, un cache peint masque le dessin que la tôle reçoit aussi
    rows = np.array([N.front(b, [(x, h) for x in np.linspace(-.272, .272, 24)]) + [0, 0, .002] for h in (.3885, .425, .465)])
    skin(b, "plaque_cache", [np.stack([rows[0] - [0, .003, 0], *rows, rows[-1] + [0, .006, 0]])], b.PAINT, both=False)
    b.rbox("plaque", (0, .400, 2.222), (.52, .110, .010), b.BODY, (1, 1, 1), .002)["tex"] = b.CARTEX
    b.rbox("plaque", (0, .486, -2.182), (.52, .110, .010), b.BODY, (1, 1, 1), .002)["tex"] = b.CARTEX

    embleme(b, (0, .612, 2.110), .036)
    mark = np.array([(.819, .499, 1.790), (.827, .497, 1.692), (.827, .461, 1.692), (.820, .463, 1.790)])
    mark = N.path(np.r_[mark, mark[:1]], .010, False)[:-1]
    N.lens(b, "repere_cadre", mark, b.PLASTIC, N.NOIR, .0012, rings=4)
    N.lens(b, "repere", mark.mean(0) + (mark - mark.mean(0)) * .90, b.OPTIQUE, (.34, .012, .014), .0035, .003, rings=6)
    N.lens(b, "feu_stop_cadre", N.front(b, N.path([(-.184, .918, 0), (.184, .918, 0), (.184, .950, 0), (-.184, .950, 0), (-.184, .918, 0)], .02, False)[:-1, :2], -1), b.PLASTIC, (.10, .10, .105), .002, both=False)
    N.lens(b, "feu_stop", N.front(b, N.path([(-.137, .922, 0), (.137, .922, 0), (.137, .946, 0), (-.137, .946, 0), (-.137, .922, 0)], .02, False)[:-1, :2], -1), b.BRAKE, (.5, .02, .03), .004, .002, False)
    optiques(b)

    # Joints de tôle
    for line in (CAPOT, NEZ_COTE, PORTE_AV, PORTE_AR, PC_COTE, MALLE, MALLE_COTE):
        N.joint(b, line)
    for line in (CAPOT_AV, PC_ARRIERE, LEVRE, LU_HAUT):
        N.joint(b, line, both=line is LU_HAUT)
    N.joint(b, [(.833, .301, -.388), (.831, .260, -.386), (.812, .243, -.384)], .004)
    # Baguettes du flanc, gorges des boucliers
    for line, w in ((LIGNE, .007), (BAGUETTE, .012), (SEUIL, .012), (RAINURE, .008)):
        jonc(b, line, w)
    jonc(b, [(.810, .462, -1.700), (.822, .461, -1.880)], .006, .002)
    side = [(.783, .506, -1.943), (.760, .508, -2.018), (.700, .520, -2.110), (.610, .531, -2.187), (.450, .534, -2.205), (.285, .535, -2.224)]
    N.joint(b, side, .004)
    N.joint(b, [(.768, .414, -1.940), (.722, .412, -2.027), (.616, .416, -2.092), (.444, .420, -2.119), (.285, .419, -2.132)], .009)
    N.joint(b, [(-.480, .354, -2.075), (0, .356, -2.097), (.480, .354, -2.075)], .005, both=False)
    # Trappe à essence, à droite
    flap = [(-.84, y, z) for z, y in N.rounds(-1.695, .652, -1.550, .774, .014)]
    N.joint(b, flap + flap[:1], .004, both=False, soft=False)
    # Poignée encastrée sur la baguette
    grip = [(.867, y, z) for z, y in N.rounds(-.474, .690, -.276, .756, .012)]
    N.lens(b, "poignee", grip, b.PAINT, out=.0045, bulge=.003)
    N.joint(b, grip + grip[:1], .004, soft=False, out=.0050)
    N.lens(b, "poignee_creux", [(.868, .720, -.294), (.866, .722, -.440), (.867, .700, -.436), (.870, .698, -.300)], b.PLASTIC, N.NOIR, .0085)

    N.levre(b, 0.87, 0.3685, 0.0042)

    for s in (1, -1):
        mirror(b, s)
        rib(b, s, [(.318, 1.745), (.340, 1.560), (.355, 1.330), (.366, 1.120), (.368, .985)], [(-.050, -.0012), (-.030, .0012), (-.012, .0040), (.000, .0050), (.010, .0040), (.040, .0012), (.060, -.0012)], .16, .12)
        b.rbox("gicleur", (s * .272, above(b, .272, 1.030) + .005, 1.030), (.030, .012, .018), b.PLASTIC, (.02, .02, .022), .004)
    # Double sortie d'échappement à gauche, crochet d'arrimage à droite
    for x in (.514, .603):
        b.lathe("echappement", [(.032, .22), (.038, .16), (.038, -.030), (.035, -.034), (.031, -.028), (.030, .10)], (x, .308, -2.075), "z", b.CHROME, (.75, .75, .77), 32)
        b.lathe("echappement_fond", [(.031, .03), (0, .03)], (x, .308, -2.075), "z", b.PLASTIC, (.01, .01, .012), 24)
    a = np.linspace(0, 1, 14)
    hook = np.array([(-.582 + .022 * np.cos(np.pi * (1 + t)), .335 - .035 * np.sin(np.pi * t), -2.030 - .050 * np.sin(np.pi * t)) for t in a])
    sweep(b, "crochet", [[(p[0] + .006 * np.cos(q), p[1] + .006 * np.sin(q), p[2]) for q in np.linspace(0, 2 * np.pi, 9)[:-1]] for p in hook], b.CHROME, (.6, .6, .62), 40)
    for pivot, p, q in (((-.500, .800), (-.330, .784), (.109, .849)), ((.100, .890), (.060, .825), (.500, .760)), ((.380, -1.860), (.404, -1.560), (.428, -.985))):
        N.essuie(b, pivot, p, q)

    # Vitres, dessous puis habitacle : la caisse est creusée en dernier
    N.dessous(b, AMENAGEMENT)
    N.logements(b)
    base = PB_BAS + CEINTURE[1:] + LU_BAS[-2::-1]
    N.tablier(b, base)
    vitres(b)
    N.cuve(b, [(N.retrait(N.path(base, .03)[:, [0, 2]], .045), .80), (SOL, .27), (COFFRE, .68)], (.022, .023, .025))
    b.shade(b.bpy.data.objects["caisse"], 24)
    N.habitacle(b, PB_BAS, CEINTURE, AMENAGEMENT)


def paint(t, v, c):
    f, r, top = v["front"], v["rear"], v["top"]
    t.plate(f, 0, .400)
    t.plate(r, 0, .486)
    # Joint des couvercles de phares, sur le rectangle que le jeu lève
    z0, x0, z1, x1 = COUVERCLE
    for s in (1, -1):
        top.line([(z0, s * x0), (z1, s * x0), (z1, s * x1), (z0, s * x1)], .005, (150, 150, 153), close=True)


CAR = dict(shape=lambda b: (SHELL.body(b), cabin(b)), details=details, paint=paint, rally=False, realiste=True)
