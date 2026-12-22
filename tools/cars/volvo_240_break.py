"""Volvo 240 break, 1986-1993 : avant et portes de la berline, arrière, garnitures et galerie relevés sur sa propre vidéo."""
import numpy as np

import volvo_interieur as V
from car_shape import along, hollow, pchip, rounded, skin
from cars.volvo_240 import (AVANT, CALANDRE, CHROMES, COUNTS, CREASES, GOUTTIERE, NOIR, NOSE, RAIL, SEPARATIONS, VERRE, VERRE_AV, Caisse, Tassement, Vue, at, cabin, case, chocs, cord,
                            front, joints, lisse, mudflap, paint_front, piece, plan, plaque, platine, spoiler, tile, trappe)


# --- longueur : nez plus court que celui de la berline, porte-à-faux arrière raccourci ; galerie abaissée sous la limite de hauteur
TASSE = Tassement([(-2.80, .745), (-1.80, .745), (-1.64, 1), (1.62, 1), (1.66, .85), (2.50, .85)],
                  [(-2.80, .919), (-.50, .919), (-.10, 1), (1.62, 1), (1.66, .85), (2.50, .85)], (1.41, .76))

# --- caisse
CEINTURE = [(.757, 1.000, .655), (.757, 1.018, .500), (.757, 1.031, -.200), (.757, 1.043, -1.050), (.747, 1.051, -1.700), (.712, 1.056, -2.207)]
ceinture = pchip([-z for _, _, z in CEINTURE], [y for _, y, _ in CEINTURE])


def monte(z, p):
    """Section dont l'épaule monte jusqu'à la ceinture, plus haute que sur la berline."""
    y = float(ceinture(-z))
    return z, [*p[:8], (p[8][0], y - .026), (p[9][0] + (.012 if z > -1.2 else 0), y - .002), (0, y)]


KEEL = [k if k[0] > .7 else monte(*k) for k in AVANT] + [monte(z, p) for z, p in (
    (-1.50, [(.74, .345), (.768, .350), (.780, .41), (.808, .55), (.827, .67), (.831, .775), (.826, .877), (.811, .950), (.784, 0), (.750, 0)]),
    (-1.85, [(.73, .385), (.757, .389), (.772, .43), (.800, .55), (.820, .67), (.824, .775), (.819, .877), (.804, .952), (.778, 0), (.744, 0)]),
    (-2.10, [(.71, .400), (.735, .404), (.750, .45), (.775, .55), (.788, .67), (.793, .775), (.790, .877), (.780, .954), (.760, 0), (.728, 0)]),
    (-2.33, [(.66, .410), (.690, .415), (.710, .46), (.735, .55), (.745, .67), (.750, .775), (.748, .877), (.742, .955), (.726, 0), (.704, 0)]),
)]
TAIL = [(.41, -2.27), (.60, -2.318), (.65, -2.325), (.83, -2.325), (.95, -2.322), (1.00, -2.311), (1.06, -2.294)]


class Break(Caisse):
    OURLET = .455


SHELL = Break(KEEL, CREASES, COUNTS, NOSE, TAIL, ((.38, .884), (.41, 1.06)), plan, ((1.99, 1.70), (-2.25, -1.95)), corners=((.045, .737), (.055, .750)))

# --- habitacle : lignes du côté gauche en (x, y, z)
GOUTTIERE_LONGUE = GOUTTIERE[:6] + [(.605, 1.443, -.900), (.598, 1.440, -1.400), (.588, 1.436, -1.900), (.583, 1.432, -2.076)]
CUSTODE_AR = [(.583, 1.432, -2.076), (.594, 1.390, -2.092), (.630, 1.280, -2.130), (.673, 1.160, -2.172), (.702, 1.080, -2.201), (.712, 1.056, -2.207)]
AXE_TOIT = [(0, 1.448, .485), (0, 1.462, .360), (0, 1.472, .200), (0, 1.481, 0), (0, 1.488, -.250), (0, 1.492, -.600), (0, 1.494, -1.100), (0, 1.491, -1.600), (0, 1.484, -2.000), (0, 1.474, -2.185)]
POUPE = pchip([.65, .83, .95, 1.00, 1.04, 1.18, 1.33, 1.474], [-2.325, -2.325, -2.322, -2.311, -2.300, -2.268, -2.226, -2.185])  # z du hayon dans l'axe selon y


def hayon(x, y, d=0.0):
    """Point du hayon, à la distance d de la tôle."""
    x, y, d = np.broadcast_arrays(np.asarray(x, float), y, d)
    z = POUPE(y.ravel()).reshape(y.shape) + np.interp(y, [1.04, 1.46], [.045, .118]) * x * x
    return np.stack([x, y + np.interp(y, [.90, 1.10], [0, .28]) * d, z - d], -1)


RAIL_LONG = RAIL[:4] + [(.564, 1.468, -.600), (.566, 1.468, -1.000), (.564, 1.466, -1.500), (.560, 1.463, -1.950), tuple(hayon(.556, 1.458))]
HAYON_HAUT = hayon([0, .10, .20, .30, .40, .48, .556], [1.474, 1.4735, 1.472, 1.470, 1.467, 1.463, 1.458])
HAYON_BORD = hayon([.556, .572, .592, .611, .630, .647, .664], [1.458, 1.410, 1.350, 1.270, 1.190, 1.118, 1.045])
HAYON_BAS = hayon([0, .20, .40, .664], [1.040, 1.040, 1.041, 1.045])
AXE_HAYON = hayon(0, np.linspace(1.474, 1.040, 9))
PIED = [(.712, 1.056, -2.207), (.708, 1.040, -2.216), (.690, 1.030, -2.236)]
LIGNES = GOUTTIERE_LONGUE, CUSTODE_AR, CEINTURE, RAIL_LONG, AXE_TOIT, HAYON_HAUT, HAYON_BORD, HAYON_BAS, AXE_HAYON, PIED
VERRES = [(VERRE_AV[0], [(-.140, 1.046), (-.152, 1.390)]),
          ([(-.258, 1.050), (-.276, 1.392)], [(-.950, 1.058), (-.958, 1.072), (-.874, 1.378), (-.860, 1.390)]),
          ([(-1.068, 1.060), (-.980, 1.402)], [(-2.140, 1.066), (-2.172, 1.082), (-2.166, 1.120), (-2.088, 1.370), (-2.060, 1.402)])]
FEU = (.638, .655, .764, .833, .893, .974)  # bord intérieur, puis hauteurs des quatre cases
PLAQUE_AR = .852
TRAPPE = (-1.771, -1.595, .672, .842)  # z et hauteurs de la trappe à essence
NOIR_BAS = (22, 22, 24)
PLASTIQUE = (.024, .024, .026)


# --- pièces rapportées
def arrondi(w0, w1, y0, y1, r, n=12):
    """Tour d'un trapèze aux coins ronds, en (x, y) : demi-largeurs en bas et en haut."""
    a = np.linspace(0, np.pi / 2, n)
    out = []
    for sx, sy, w, y, q in ((1, -1, w0, y0, a[::-1]), (1, 1, w1, y1, a), (-1, 1, w1, y1, a[::-1]), (-1, -1, w0, y0, a)):
        turn = [(sx * (w - r + r * np.cos(t)), y - sy * r + sy * r * np.sin(t)) for t in q]
        out += [tuple(np.array(out[-1]) + (np.array(turn[0]) - out[-1]) * k) for k in np.linspace(0, 1, 14)[1:-1]] if out else []
        out += turn
    return np.array(out + [tuple(np.array(out[-1]) + (np.array(out[0]) - out[-1]) * k) for k in np.linspace(0, 1, 26)[1:]])


def pose(ring, d):
    return hayon(ring[:, 0], ring[:, 1], d)


def disque(ring, d, n=7):
    """Surface pleine à l'intérieur d'un contour."""
    m = ring.mean(0)
    return np.array([pose(m + (ring - m) * k, d) for k in np.linspace(1, 0, n)])


JOINT_HAYON = [(.531, 1.462), (.552, 1.370), (.582, 1.230), (.612, 1.080), (.624, .990), (.618, .850), (.601, .716), (.585, .672), (.550, .650), (0, .647)]
COUPE = .985  # hauteur où la caisse laisse la place au cadre de lunette


def lunette(b):
    """Haut du hayon percé de sa vitre aux coins ronds : cadre peint, gros joint noir, verre, garniture ; essuie-glace, cale au bord du toit."""
    bord = np.array([p[:2] for p in HAYON_BORD])
    joint = lisse([p for p in JOINT_HAYON if p[1] > COUPE - .02], 40)
    joint = np.r_[joint[joint[:, 1] > COUPE], [[.6245, COUPE]]]
    haut = lambda x: float(np.interp(x, HAYON_HAUT[:, 0], HAYON_HAUT[:, 1]))
    tour = lambda m, r: arrondi(.547 - m, .514 - m, .998 + m, 1.428 - m, r)
    # Cadre peint jusqu'au joint, puis montant de caisse au-delà
    cadre = np.r_[joint - [.002, 0], [(x, COUPE) for x in np.linspace(.62, -.62, 30)], (joint * [-1, 1] + [.002, 0])[::-1], [(x, haut(abs(x))) for x in np.linspace(-.528, .528, 30)]]
    V.peau(b, "hayon", cadre, [tour(.004, .058)[:-1]], hayon, b.PAINT, (1, 1, 1), .035, (1,))
    V.peau(b, "hayon_montant", np.r_[joint + [.002, 0], [(.675, COUPE), (.675, 1.040)], bord[::-1][1:], [(.533, haut(.533))]], [], hayon, b.PAINT, (1, 1, 1), .03)
    skin(b, "joint_fond", [np.array([hayon(joint[:, 0] + d, joint[:, 1], -.005) for d in (-.012, .012)])], b.PLASTIC, (.006, .006, .007), 40)
    V.peau(b, "hayon_garniture", cadre * .97 + [0, .036], [tour(.012, .052)[:-1]], lambda x, y: hayon(x, y, -.034), b.HABITACLE, V.SOMBRE, .05, (1,))
    skin(b, "hayon_tableau", [np.array([pose(tour(.010, .054), d) for d in (.004, -.035)])], b.PLASTIC, NOIR, 50, both=False)
    rings = [pose(tour(m, r), d) for m, r, d in ((0, .060, -.004), (0, .060, .004), (.004, .056, .009), (.014, .048, .010), (.018, .046, .005), (.022, .044, .008), (.032, .038, .007), (.036, .036, .000), (.036, .036, -.004))]
    skin(b, "joint_lunette", [np.array(rings)], b.PLASTIC, NOIR, 40, both=False)
    skin(b, "vitres", [disque(tour(.034, .037), .001)], b.VITRE, VERRE, 60, both=False)
    p = np.linspace(0, 1, 16)
    for a, e, d, w in ((0, .62, .030, .006), (.14, 1, .016, .005)):  # bras puis balai
        q = a + (e - a) * p
        line = hayon(.015 + .440 * q, .968 + .098 * q ** .8, d)
        skin(b, "essuie_glace", [np.array([line + o for o in ([0, -w, -w], [0, w, -w], [0, w, w], [0, -w, w], [0, -w, -w])])], b.PLASTIC, b.DARK, both=False)
    b.lathe("essuie_glace_axe", [(0, -.040), (.012, -.038), (.015, -.028), (.017, .01)], tuple(hayon(.015, .968)), "z", b.PLASTIC, b.DARK, 18)
    b.rbox("cale", (0, 1.462, -2.192), (.030, .018, .022), b.PLASTIC, NOIR, .003)


def logement(b):
    """Creux de la plaque, en tôle, avec ses deux éclairages ; poignée et serrure dessous."""
    hollow(b, b.bpy.data.objects["caisse"], 0, .846, .266, .084, -2.325 + .050)
    b.shade(b.bpy.data.objects["caisse"], 24)
    tour = lambda m, r: arrondi(.282 - m, .278 - m, .750 + m, .942 - m, r)
    rings = [pose(tour(m, r), d) for m, r, d in ((0, .026, -.001), (.003, .026, .0015), (.008, .024, .0005), (.018, .020, -.022), (.024, .018, -.027))]
    skin(b, "logement", [np.array(rings), disque(tour(.024, .018), -.027, 4)], b.PAINT, (1, 1, 1), 40, both=False)
    plaque(b, PLAQUE_AR, -2.306, -1)
    for s in (1, -1):
        b.rbox("eclairage", (s * .100, .930, -2.316), (.064, .018, .030), b.PLASTIC, NOIR, .004)
    b.rbox("poignee_hayon", (0, .724, -2.326), (.336, .020, .016), b.PLASTIC, NOIR, .003)
    b.lathe("serrure", [(0, -.012), (.011, -.011), (.015, -.006), (.015, .01)], tuple(hayon(-.206, .703)), "z", b.CHROME, CHROMES, 22)


def feux(b):
    """Feux verticaux d'angle : rouge, blanc, ambre, rouge."""
    p, n = SHELL.outline(b, lambda z: .80, -1.9, False)
    p, n = piece(p, n, FEU[0], -2.222)
    skin(b, "feu_fond", [tile(b, p, n, 0, 1, FEU[1] - .005, FEU[-1] + .005, .006, .012)], b.PLASTIC, NOIR, 40)
    for nom, y0, y1 in zip(("rouge", "ambre", "blanc", "rouge"), FEU[1:], FEU[2:]):
        case(b, p, n, .02, .98, y0 + .003, y1 - .003, nom, .013)


def galerie(b):
    """Barres longitudinales noires sur trois pieds, patin séparé tout à l'arrière et agrafe de gouttière."""
    haut = pchip([.470, .500, .560, .660, .760, 1.700, 1.800, 1.900, 1.975, 1.995], [1.468, 1.482, 1.496, 1.512, 1.519, 1.518, 1.511, 1.494, 1.476, 1.466])
    bas = pchip([.470, .620, .700, .780, 1.660, 1.760, 1.860, 1.995], [1.455, 1.455, 1.490, 1.499, 1.499, 1.490, 1.455, 1.455])
    z = np.unique(np.r_[np.linspace(.470, .800, 23), np.linspace(.800, 1.660, 9), np.linspace(1.660, 1.995, 23)])
    x = np.interp(z, [.47, 2.0], [.492, .508])
    rows = []
    for dx, k in ((-.012, 0), (-.015, .25), (-.015, .75), (-.009, 1), (.009, 1), (.015, .75), (.015, .25), (.012, 0), (-.012, 0)):
        rows.append(np.stack([x + dx, bas(z) + (haut(z) - bas(z)) * k, -z], 1))
    skin(b, "galerie", [np.array(rows)], b.PLASTIC, PLASTIQUE, 40)
    for s in (1, -1):
        b.rbox("galerie_pied", (s * .502, 1.484, -1.445), (.024, .056, .056), b.PLASTIC, PLASTIQUE, .003)
        rounded(b, "galerie_patin", s, [(.508 + d, 1.470, -2.055, h, l) for d, h, l in ((-.022, .006, .060), (-.018, .014, .078), (0, .018, .084), (.018, .014, .078), (.022, .006, .060))], .7, b.PLASTIC, PLASTIQUE)
        b.rbox("agrafe", (s * .584, 1.446, -2.010), (.050, .026, .034), b.PLASTIC, NOIR, .004)


def pli(b):
    """Pli de tôle du flanc : la tôle s'évase doucement puis rentre d'un coup."""
    bouts = [1.965, *SEPARATIONS, -2.165]
    for n, (z1, z0) in enumerate(zip(bouts, bouts[1:])):
        z1, z0 = z1 - .0028 * (n > 0), z0 + .0028 * (n < 3)
        z = np.unique(np.r_[np.linspace(z0, z1, 30), z0 + np.linspace(0, .08, 8), z1 - np.linspace(0, .08, 8)])
        y = np.interp(z, [-2.165, -1.05, -.20, .70, 1.965], [.868, .869, .866, .859, .852])
        fade = np.minimum(1, np.minimum(1.966 - z, z + 2.166) / .075) ** .7
        large = np.clip([(SHELL.net(-w)[8][1] - q - .002) / .047 for q, w in zip(y, z)], .15, 1)  # le pli se resserre sous l'arête du capot
        rows = [np.array([(SHELL.flank(q + d * k, w) * SHELL.narrow(w, q) + o * f - (.0015 if o <= 0 else 0), q + d * k, SHELL.bend(b, .8, q, w)) for q, w, f, k in zip(y, z, fade, large)])
                for d, o in ((.045, 0), (.030, .0010), (.014, .0045), (.004, .0080), (-.002, .0085), (-.006, .0060), (-.009, 0))]
        skin(b, "pli", [np.array(rows)], b.PAINT, (1, 1, 1), 35)


def retro(b, s):
    """Rétroviseur arrondi, plus haut côté caisse."""
    noir = b.PLASTIC, PLASTIQUE
    rounded(b, "retro", s, [(.895, 1.101, .425, .022, .012), (.891, 1.101, .428, .035, .024), (.878, 1.101, .431, .043, .034), (.850, 1.101, .435, .047, .042), (.800, 1.101, .441, .051, .048),
                            (.765, 1.101, .446, .052, .048), (.750, 1.100, .448, .044, .040), (.744, 1.100, .448, .024, .020)], .45, *noir)
    rounded(b, "retro_pied", s, [(.812, 1.056, .452, .012, .018), (.790, 1.042, .458, .022, .030), (.768, 1.030, .470, .030, .046), (.744, 1.022, .485, .034, .058)], .7, *noir)
    glass = [np.array([(s * x, 1.101 - h, z), (s * x, 1.101 + h, z)]) for x, h, z in ((.762, .036, .396), (.772, .043, .393), (.868, .036, .398), (.876, .028, .400))]
    skin(b, "retro_glace", [np.array(glass)], b.CHROME, (.70, .75, .80), both=False)


def echappement(b):
    """Sortie chromée coudée vers la gauche."""
    p = along([(.342, .378, -2.040), (.380, .388, -2.170), (.450, .394, -2.240), (.530, .394, -2.270), (.616, .386, -2.296)], 30)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    u = np.cross(d, [0, 1, 0])
    u /= np.linalg.norm(u, axis=1)[:, None]
    w = np.cross(d, u)
    tube = lambda k, r: np.array([p[k] + r * (np.cos(a) * u[k] + np.sin(a) * w[k]) for a in np.linspace(0, 2 * np.pi, 19)])
    skin(b, "echappement", [np.array([tube(k, .021) for k in range(30)] + [tube(29, .0175), tube(24, .0170)])], b.CHROME, (.75, .75, .77), 50, both=False)
    skin(b, "echappement_fond", [np.array([tube(26, .0172), tube(26, 0)])], b.PLASTIC, (.01, .01, .012), both=False)


def details(b, c):
    w, y0, y1 = CALANDRE
    lames = [np.array([[at(x + d, y, e) for d, e in ((-.0048, -.020), (-.0030, -.005), (.0030, -.005), (.0048, -.020))] for y in (y0, y1)]) for x in np.linspace(-w, w, 43)[1:-1]]
    front(b, SHELL, lames, None, .664, retro, (b.PLASTIC, PLASTIQUE))
    chocs(b, 1.768, 2.280, .806, (.768, 2.120), (.590, .628), .563, .434, .13, .12, .06)
    chocs(b, -2.022, -2.425, .856, (.806, -2.312), (.622, .648), .588, .455, .13, .05, .33)
    spoiler(b, b.PLASTIC, PLASTIQUE)
    pli(b)
    lunette(b)
    logement(b)
    feux(b)
    galerie(b)
    echappement(b)
    for s in (1, -1):
        mudflap(b, s, .715, .875, .205, .365, .190, .14)
        mudflap(b, s, .672, -1.705, .270, .440, .200, -.42)
        # Répétiteur orange de l'aile avant
        skin(b, "repetiteur_fond", [platine(SHELL, s, .807, .023, .755, .781, .004)], b.PLASTIC, NOIR, 25, both=False)
        skin(b, "repetiteur", [platine(SHELL, s, .807, .019, .759, .777, .010)], b.OPTIQUE, (.90, .36, .02), 25, both=False)
    # Grille de ventilation et anneau de remorquage, à droite seulement
    skin(b, "ouie", [platine(SHELL, -1, -2.058, .076, .899, .971, .004)], b.PLASTIC, (.010, .010, .011), 25, both=False)
    skin(b, "ouie_lame", [platine(SHELL, -1, z, .0026, .903, .967, .008) for z in np.linspace(-2.126, -1.990, 15)], b.PLASTIC, PLASTIQUE, 25, both=False)
    cord(b, "anneau", [(-.442 + x, .400 + y, -2.300) for x, y in ((-.036, .040), (.036, .040), (.036, -.012), (.022, -.026), (-.022, -.026), (-.036, -.012))], .006, b.PLASTIC, NOIR, close=True, both=False)
    joints(b, SHELL, 1.034)
    trappe(b, SHELL, *TRAPPE)
    caisse = b.bpy.data.objects["caisse"]
    bas = lisse([p for p in JOINT_HAYON if p[1] < COUPE + .02], 40)
    bas = np.r_[bas, (bas * [-1, 1])[-2::-1]]
    V.rainure(b, caisse, [hayon(x, y) for x, y in bas], (0, 0, -1))
    b.shade(caisse, 24)
    dos = lambda u, v, h: hayon(-u, v, h)
    V.lettres(b, "VOLVO", .029, (-.451, .752), dos, b.CHROME, CHROMES)
    V.lettres(b, "240", .029, (.420, .748), dos, b.CHROME, CHROMES)
    # Coffre : passages de roue, plancher, et ouverture sous la lunette
    V.habitacle(b, [([(0, -1.280), (.575, -1.280), (.575, -2.200), (0, -2.245)], .640), ([(0, -.840), (.705, -.840), (.690, -1.800), (.655, -2.180), (0, -2.235)], .830)])
    V.entaille(b, [(0, -2.150), (.640, -2.150), (.668, -2.210), (.664, -2.420), (0, -2.420)], COUPE - .001)
    coffre(b)
    V.dessous(b, SHELL, -2.26, [(.310, .372, -1.750), (.342, .378, -2.060)])
    rounded(b, "silencieux", 1, [(.330 + d, .378, -1.870, .046 * k, .130 * k) for d, k in ((-.130, .4), (-.118, .85), (-.080, 1), (.080, 1), (.118, .85), (.130, .4))], .6, b.METAL, (.34, .335, .33))
    TASSE.tasser(b)


def coffre(b):
    """Coffre garni : dos de banquette, tapis nervuré, seuil, crochets, trappe de plancher."""
    H = b.HABITACLE
    b.rbox("banquette_dos", (0, .800, -1.335), (1.130, .400, .022), H, V.SOMBRE, .008, rot=-.34)
    b.rbox("tapis_coffre", (0, .648, -1.790), (1.120, .012, .850), H, (.040, .040, .044), .004)
    for x in np.linspace(-.44, .44, 9):
        b.rbox("tapis_nervure", (x, .656, -1.800), (.022, .006, .780), b.PLASTIC, V.NOIR, .002)
    b.rbox("seuil", (0, .940, -2.262), (1.180, .080, .040), b.PLASTIC, V.NOIR, .010)
    b.rbox("contre_hayon", (0, .800, -2.238), (1.090, .260, .014), H, V.SOMBRE, .006)
    for s in (1, -1):
        b.rbox("passage_garni", (s * .640, .838, -1.500), (.110, .014, 1.250), H, (.030, .030, .033), .005)
        for z in (-1.480, -2.120):
            b.rbox("crochet", (s * .562, .690, z), (.012, .034, .044), b.CHROME, (.45, .45, .47), .004)
        V.ceinture(b, s, .660, -1.010, 1.280, .640)


# --- dessin
def paint(t, v, c):
    paint_front(t, v, TASSE)
    r = v["rear"]
    for s in (Vue(v["left"], TASSE), Vue(v["right"], TASSE)):  # bas de caisse noir et sa rainure
        for a, e, y0, y1 in ((.97, -1.02, .462, .464), (-1.55, -2.40, .490, .512)):
            s.poly([(a, .20), (a, y0), (e, y1), (e, .20)], NOIR_BAS, t.MATTE)
            s.line([(a, y0 - .012), (e, y1 - .012)], .003, (8, 8, 9))
    r.poly([(-.9, .30), (.9, .30), (.9, .510), (-.9, .510)], NOIR_BAS, t.MATTE)
    t.plate(r, 0, PLAQUE_AR)


CAR = dict(shape=lambda b: (SHELL.body(b), cabin(b, LIGNES, VERRES, (CHROMES, .008), .020, False)), details=details, paint=paint, rally=False, realiste=True)
