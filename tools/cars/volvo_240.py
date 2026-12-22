"""Volvo 240 Turbo berline, 1981-1985 : carrosserie modélisée sur mesure. Le break en reprend l'avant, les flancs et les outils.

Tout est relevé dans les cotes de la voiture filmée ; `Tassement` raccourcit à la fin les porte-à-faux, trop longs pour la texture."""
import numpy as np

import interior as I
import volvo_interieur as V
from car_shape import Shell, along, band, coons, hollow, lift, pchip, rounded, skin, stick, sweep
from cars.skyline_r32 import inset

# --- longueur : z du jeu selon z relevé, en bas et en haut de caisse (les roues ne bougent pas, les passages non plus)
PENTES_BAS = [(-2.80, .592), (-1.82, .592), (-1.64, 1), (1.70, 1), (1.90, .90), (2.50, .90)]
PENTES_HAUT = [(-2.80, .592), (-2.50, .592), (-2.499, .797), (-1.60, .797), (-1.599, .90), (-.50, .90), (-.10, 1), (1.70, 1), (1.90, .90), (2.50, .90)]


def raccourci(pentes):
    z = np.linspace(-2.8, 2.5, 5301)
    s = np.interp(z, *zip(*pentes))
    m = np.r_[0, np.cumsum((s[1:] + s[:-1]) / 2 * np.diff(z))]
    m -= np.interp(0, z, m)
    return lambda q: np.interp(q, z, m)


class Tassement:
    """Passage des cotes relevées à celles du jeu ; plafond : hauteur et pente au-dessus desquelles le toit s'aplatit."""

    def __init__(self, bas, haut, plafond=(1.5, 1)):
        self.bas, self.haut, self.plafond = raccourci(bas), raccourci(haut), plafond

    def __call__(self, z, y):
        """z du jeu d'un point relevé à la hauteur y."""
        t = np.clip((np.asarray(y) - .72) / .28, 0, 1)
        t = t * t * (3 - 2 * t)
        return self.bas(z) * (1 - t) + self.haut(z) * t

    def hauteur(self, y):
        y0, k = self.plafond
        return np.where(np.asarray(y) > y0, y0 + (y - y0) * k, y)

    def tasser(self, b):
        for ob in b.bpy.context.scene.objects:
            if ob.type == "MESH":
                for v in ob.data.vertices:
                    y = v.co.z + b.RIDE
                    v.co.y, v.co.z = -float(self(-v.co.y, y)), float(self.hauteur(y)) - b.RIDE
                ob.data.update()


TASSE = Tassement(PENTES_BAS, PENTES_HAUT)

# --- caisse : (x, y) du bas de caisse à l'axe du toit, par section z ; pare-chocs, optiques et baguettes sont rapportés
AVANT = [  # bas, bas saillant, haut du bas de caisse, flanc x 3, filet, épaule, crête, joint du capot, axe
    (2.06, [(.66, .395), (.690, .400), (.705, .44), (.722, .55), (.736, .66), (.736, .73), (.730, .80), (.723, .835), (.713, .862), (.660, .871), (0, .884)]),
    (1.90, [(.70, .385), (.725, .390), (.735, .43), (.750, .55), (.752, .66), (.748, .74), (.742, .815), (.734, .852), (.717, .880), (.657, .891), (0, .920)]),
    (1.65, [(.74, .372), (.765, .376), (.775, .42), (.788, .55), (.796, .66), (.795, .745), (.788, .832), (.776, .878), (.750, .906), (.680, .915), (0, .950)]),
    (1.30, [(.76, .330), (.790, .345), (.800, .40), (.818, .55), (.828, .67), (.824, .76), (.813, .851), (.799, .906), (.770, .938), (.710, .950), (0, .992)]),
    (0.90, [(.745, .296), (.772, .310), (.790, .385), (.812, .53), (.827, .67), (.826, .77), (.816, .862), (.803, .930), (.776, .975), (.735, .990), (0, 1.036)]),
    (0.60, [(.745, .293), (.772, .308), (.788, .387), (.812, .53), (.829, .67), (.829, .775), (.819, .867), (.805, .940), (.778, .985), (.735, 1.000), (0, 1.02)]),
    (0.00, [(.745, .292), (.775, .308), (.798, .392), (.820, .53), (.834, .67), (.835, .775), (.829, .876), (.815, .940), (.785, .985), (.740, 1.000), (0, 1.02)]),
    (-.60, [(.745, .293), (.775, .308), (.796, .394), (.818, .53), (.833, .67), (.835, .775), (.829, .878), (.814, .940), (.785, .986), (.740, 1.000), (0, 1.02)]),
    (-1.05, [(.745, .295), (.772, .310), (.788, .395), (.812, .53), (.829, .67), (.832, .775), (.826, .878), (.811, .940), (.783, .987), (.740, 1.003), (0, 1.03)]),
]
KEEL = AVANT + [
    (-1.50, [(.74, .345), (.768, .350), (.780, .41), (.808, .55), (.825, .67), (.827, .775), (.820, .877), (.806, .945), (.776, .998), (.735, 1.014), (0, 1.075)]),
    (-1.85, [(.73, .388), (.757, .392), (.772, .43), (.797, .55), (.816, .67), (.818, .775), (.812, .875), (.797, .935), (.766, .973), (.715, .990), (0, 1.044)]),
    (-2.20, [(.72, .430), (.745, .434), (.760, .46), (.785, .55), (.803, .67), (.806, .770), (.802, .873), (.790, .920), (.765, .951), (.712, .965), (0, 1.009)]),
    (-2.50, [(.70, .440), (.730, .445), (.745, .47), (.772, .55), (.792, .66), (.797, .760), (.795, .870), (.788, .905), (.768, .930), (.715, .945), (0, .960)]),
]
NOSE = [(.38, 2.09), (.58, 2.125), (.600, 2.142), (.624, 2.142), (.632, 2.090), (.834, 2.078), (.842, 2.099), (.866, 2.106), (.884, 2.105)]
TAIL = [(.43, -2.46), (.60, -2.500), (.65, -2.512), (.83, -2.512), (.90, -2.518), (.93, -2.515), (.948, -2.509), (.962, -2.502)]
# Passages de roue relevés, en (z, y) : aplatis en haut, bien plus hauts devant que derrière ; bas avant reculé de 4 cm pour dégager le pneu du jeu
ARCHE_AV = [(1.654, .10), (1.653, .385), (1.642, .479), (1.615, .566), (1.580, .640), (1.540, .682), (1.480, .720), (1.396, .747), (1.305, .754), (1.216, .744), (1.126, .713),
            (1.051, .661), (.988, .594), (.938, .507), (.901, .414), (.890, .300), (.885, .10)]
ARCHE_AR = [(-.925, .10), (-.935, .380), (-.955, .440), (-.981, .505), (-1.017, .566), (-1.064, .628), (-1.136, .671), (-1.219, .692), (-1.290, .695), (-1.376, .686), (-1.460, .651),
            (-1.532, .592), (-1.594, .514), (-1.636, .420), (-1.650, .340), (-1.652, .10)]
BOSSE = .395  # demi-largeur du bossage du capot


def plan(x, front):
    return .13 * x * x if front else .045 * x * x


def lisse(points, n):
    """n points régulièrement espacés sur la courbe plane qui passe par `points`."""
    return along([(*p, 0) for p in points], n)[:, :2]


class Caisse(Shell):
    """Tôle anguleuse : coins de petit rayon, bossage du capot, passages de roue découpés sur leur contour relevé."""
    ARCHES = [lisse(a, 61) for a in (ARCHE_AV, ARCHE_AR)]
    OURLET = .39  # hauteur où commence l'ourlet peint des passages

    def section(self, z):
        p = self.net(-z)
        wide = p[-2][0]
        k = np.r_[np.linspace(1, (BOSSE + .035) / wide, 6), (BOSSE + .012) / wide, np.linspace(BOSSE / wide, 0, 7)]  # le pli du bossage tombe sur une rangée
        raised = .011 * np.interp(z, [.8, .9, 1.62, 1.96], [0, 1, 1, 0]) * np.interp(k * wide, [BOSSE, BOSSE + .012, BOSSE + .035], [1, .25, 0])
        out = [(x, p[0][1]) for x in p[0][0] * k[::-1][:-1]]
        for a, c in zip([0, *self.creases], self.creases):
            q = p[a:c + 1]
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            f = pchip(t, q)
            for i in range(c - a):
                out += [tuple(f(s)) for s in np.linspace(t[i], t[i + 1], self.counts[a + i] + 1)[:-1]]
        return np.array(out + [(wide * j, p[-1][1] + (p[-2][1] - p[-1][1]) * j ** 2.2 + h) for j, h in zip(k, raised)])

    def body(self, b):
        end = lambda z, s: z + s * .10 * np.linspace(0, 1, 13) ** 1.6
        zs = np.r_[end(self.z0, 1), np.linspace(self.z0 + .10, self.z1 - .10, 126)[1:-1], end(self.z1, -1)[::-1]]
        bent = lambda q: np.array([(x, y, self.bend(b, x, y, z)) for x, y, z in q.reshape(-1, 3)]).reshape(q.shape)
        rings = []
        for z in zs:
            half = np.array([(x * self.narrow(z, y), y, z) for x, y in self.section(z)])
            rings.append(np.r_[half, (half * [-1, 1, 1])[-2:0:-1]])
        rings = np.array(rings)
        n = len(half)
        grids = [bent(np.concatenate([rings, rings[:, :1]], 1))]
        for ring in (rings[0], rings[-1]):
            half = ring[:n]
            whole = lambda q: np.r_[(q * [-1, 1, 1])[:0:-1], q]
            side = half[13:n - 13]
            grids.append(bent(coons(whole(half[:14]), whole(half[n - 14:][::-1]), side * [-1, 1, 1], side)))
        ob = skin(b, "caisse", grids, b.BODY, both=False)
        ob["tex"] = b.CARTEX
        b.outward(ob)
        for arch in self.ARCHES:
            for s in (1, -1):
                cut = b.to_object("passage", [(s * x, y - b.RIDE, z) for x in (.59, 1.0) for z, y in arch],
                                  [tuple(range(61)), tuple(range(61, 122))] + [(i, (i + 1) % 61, 61 + (i + 1) % 61, 61 + i) for i in range(61)], b.PLASTIC)
                b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
                b.bpy.data.objects.remove(cut)
                b.outward(ob)
            # Ourlet doux au bord de la tôle, et doublure noire en retrait
            edge = lisse(arch[arch[:, 1] > self.OURLET], 41)
            tan = np.gradient(edge, axis=0)
            nor = np.c_[-tan[:, 1], tan[:, 0]] / np.linalg.norm(tan, axis=1)[:, None]
            nor *= np.sign((nor * (edge - [edge[:, 0].mean(), .33])).sum(1))[:, None]
            lip = [[(self.bend(b, .8, y, z), self.flank(y, z) + o, y) for z, y in edge + nor * d] for d, o in ((.058, -.0012), (.044, .0010), (.030, .0055), (.015, .0105), (.004, .0130), (.000, .0125), (.000, -.020))]
            skin(b, "ourlet", [np.array(lip)[..., [1, 2, 0]]], b.PAINT, (1, 1, 1), 40)
            edge = lisse([q for q in arch if q[1] > self.net(-q[0])[0][1] + .002], 51)
            tan = np.gradient(edge, axis=0)
            nor = np.c_[-tan[:, 1], tan[:, 0]] / np.linalg.norm(tan, axis=1)[:, None]
            nor *= np.sign((nor * (edge - [edge[:, 0].mean(), .33])).sum(1))[:, None]
            skin(b, "passage", [np.array([[(x, y, z) for z, y in edge - nor * d] for x, d in ((.592, .004), (.806, .004), (.806, -.002))])], b.PLASTIC, (.012, .012, .014))
        b.shade(ob, 24)

    def flank(self, y, z):
        """Demi-largeur de la caisse à cette hauteur."""
        p = self.net(-z)
        return float(np.interp(y, p[1:10, 1], p[1:10, 0]))

    def outline(self, b, height, z, front, coupes=()):
        """Contour de la caisse, du flanc gauche au flanc droit par le nez ou la poupe : points et normales. height(z) : hauteur suivie ;
        coupes : z à garder exactement, de l'avant vers l'arrière."""
        end = self.z1 if front else self.z0
        zs = np.r_[np.linspace(z, end - np.sign(end) * .10, 40)[:-1], end - np.sign(end) * .10 * np.linspace(1, 0, 16) ** 1.6]
        zs = np.sort(np.r_[zs, coupes])[::1 if front else -1]
        half = []
        for q in zs:
            y = height(q)
            x = self.flank(y, q) * self.narrow(q, y)
            half.append((x, y, self.bend(b, x, y, q)))
        x, y = half[-1][:2]
        half += [(x * k, y, self.bend(b, x * k, y, end)) for k in np.linspace(1, 0, 25)[1:]]
        p = np.array(half + [(-x, y, z) for x, y, z in half[-2::-1]])
        d = np.gradient(p, axis=0)
        n = np.c_[d[:, 2], 0 * d[:, 0], -d[:, 0]] / np.hypot(d[:, 0], d[:, 2])[:, None]
        return p, n * np.sign(n[0, 0])


CREASES = (2, 8, 9)
COUNTS = (2, 4, 5, 6, 5, 6, 5, 4, 4)
SHELL = Caisse(KEEL, CREASES, COUNTS, NOSE, TAIL, ((.38, .884), (.43, .962)), plan, ((1.99, 1.70), (-2.42, -2.0)), corners=((.045, .737), (lambda y: float(np.interp(y, [.80, .92], [.085, .040])), .797)))

# --- habitacle : lignes du côté gauche en (x, y, z), ajustées sur huit images
MONTANT = [(.724, 1.030, .655), (.705, 1.100, .592), (.676, 1.174, .524), (.644, 1.252, .455), (.604, 1.339, .373), (.578, 1.392, .324), (.556, 1.418, .300)]
PORTE_HAUT = [(.757, 1.000, .655), (.741, 1.020, .634), (.712, 1.077, .577), (.672, 1.174, .489), (.635, 1.271, .402), (.603, 1.348, .331), (.585, 1.397, .262)]
GOUTTIERE = [(.585, 1.397, .262), (.580, 1.425, .185), (.583, 1.437, .080), (.591, 1.444, -.100), (.602, 1.448, -.300), (.611, 1.446, -.500), (.613, 1.441, -.700), (.608, 1.433, -.900), (.600, 1.420, -1.030)]
CUSTODE_AR = [(.600, 1.420, -1.030), (.597, 1.387, -1.115), (.616, 1.329, -1.187), (.650, 1.252, -1.259), (.692, 1.135, -1.353), (.737, 1.018, -1.443)]
CEINTURE = [(.757, 1.000, .655), (.762, .997, .300), (.763, .999, 0), (.764, .998, -.600), (.760, .998, -1.150), (.737, 1.018, -1.443)]
PB_BAS = [(0, 1.040, .925), (.200, 1.041, .912), (.400, 1.038, .855), (.550, 1.033, .782), (.650, 1.029, .714), (.724, 1.030, .655)]
PB_HAUT = [(0, 1.448, .485), (.200, 1.444, .466), (.350, 1.437, .425), (.500, 1.425, .345), (.556, 1.418, .300)]
AXE_PB = [(0, 1.040, .925), (0, 1.142, .820), (0, 1.244, .711), (0, 1.346, .598), (0, 1.448, .485)]
RAIL = [(.556, 1.418, .300), (.553, 1.447, .200), (.557, 1.461, .000), (.563, 1.466, -.300), (.563, 1.465, -.600), (.558, 1.455, -.900), (.552, 1.430, -1.110), (.548, 1.395, -1.222)]
AXE_TOIT = [(0, 1.448, .485), (0, 1.462, .360), (0, 1.472, .200), (0, 1.481, 0), (0, 1.487, -.250), (0, 1.486, -.500), (0, 1.479, -.760), (0, 1.465, -1.030), (0, 1.448, -1.220), (0, 1.438, -1.285)]
LU_HAUT = [(0, 1.438, -1.285), (.200, 1.433, -1.275), (.350, 1.425, -1.255), (.500, 1.408, -1.228), (.548, 1.395, -1.222)]
LUNETTE_BORD = [(.548, 1.395, -1.222), (.560, 1.368, -1.241), (.593, 1.290, -1.314), (.630, 1.193, -1.411), (.660, 1.106, -1.497), (.672, 1.055, -1.548)]
LU_BAS = [(0, 1.064, -1.685), (.200, 1.063, -1.665), (.400, 1.057, -1.631), (.550, 1.052, -1.590), (.672, 1.055, -1.548)]
AXE_LU = [(0, 1.438, -1.285), (0, 1.350, -1.385), (0, 1.250, -1.490), (0, 1.150, -1.593), (0, 1.064, -1.685)]
EPAULE = [(.737, 1.018, -1.443), (.740, 1.004, -1.500), (.722, 1.008, -1.560), (.688, 1.022, -1.600)]
# Verres latéraux : bord avant et bord arrière, de bas en haut, en (z, y)
VERRE_AV = [(.545, 1.046), (.560, 1.056), (.520, 1.090), (.300, 1.322), (.262, 1.362), (.215, 1.384), (.170, 1.390)], [(-.186, 1.046), (-.200, 1.390)]
VERRE_AR = [(-.274, 1.046), (-.292, 1.390)], [(-.966, 1.046), (-.972, 1.060), (-.884, 1.375), (-.870, 1.390)]
CUSTODE = [(-1.011, 1.048), (-1.016, 1.060), (-.945, 1.360), (-.950, 1.376)], [(-1.290, 1.048), (-1.320, 1.062), (-1.316, 1.094), (-1.271, 1.156), (-1.148, 1.288), (-1.085, 1.346), (-1.040, 1.376)]
NOIR, JONC, VERRE = (.016, .016, .018), (.030, .030, .033), (.020, .028, .027)

def cord(b, name, path, r, mat, color, close=False, both=True):
    """Jonc rond le long d'une ligne, et son symétrique."""
    p = np.asarray(path, float)
    d = np.gradient(np.r_[p[-1:], p, p[:1]], axis=0)[1:-1] if close else np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    u = np.cross(d, [1, 0, 0])
    u /= np.linalg.norm(u, axis=1)[:, None]
    w = np.cross(d, u)
    ring = np.array([p + r * (np.cos(a) * u + np.sin(a) * w) for a in np.linspace(0, 2 * np.pi, 9)])
    skin(b, name, [np.concatenate([ring, ring[:, :1]], 1) if close else ring], mat, color, 60, both)


def contour(front, rear, r=.022):
    """Tour d'un verre latéral aux coins adoucis, en (z, y)."""
    p = np.array([*front, *rear[::-1]], float)
    out = []
    for a, c, e in zip(np.roll(p, 1, 0), p, np.roll(p, -1, 0)):
        k, m = (min(r, .45 * np.hypot(*(q - c))) / np.hypot(*(q - c)) for q in (a, e))
        u, v = c + (a - c) * k, c + (e - c) * m
        out += [u * (1 - t) ** 2 + c * 2 * t * (1 - t) + v * t * t for t in np.linspace(0, 1, 7)]
    return np.array(out)


def dessus(b, x, z):
    """Hauteur de la tôle ou du pare-brise vu du dessus."""
    hits = [b.bpy.data.objects[n].ray_cast(b.to_bl((x, 2, z)), (0, 0, -1)) for n in ("caisse", "habitacle", "pare_brise")]
    return max(h[1][2] for h in hits if h[0]) + b.RIDE


def cabin(b, lines, glasses, jonc=(NOIR, .0065), seuil=.044, lunette=True):
    """Habitacle tendu entre les lignes relevées. lines : lignes de l'arrière, propres à chaque carrosserie ; jonc : teinte et rayon du tour de
    pare-brise ; seuil : hauteur du lèche-vitre ; sans lunette, le panneau arrière reste ouvert."""
    M, A, T, L, K = 25, 25, 33, 25, 9
    gutter, quarter, belt, rail, roof_axis, back_top, back_edge, back_low, back_axis, foot = (np.array(q) for q in lines)
    wind = coons(along(PB_BAS, M), along(PB_HAUT, M), along(AXE_PB, A), along(MONTANT, A))
    roof = coons(along(PB_HAUT, M), along(back_top, M), along(roof_axis, T), along(rail, T))
    back = coons(along(back_top, M), along(back_low, M), along(back_axis, L), along(back_edge, L))
    front = band(along(MONTANT, A), along(PORTE_HAUT, A), .004, K)
    side_rail = band(along(rail, T), along(gutter, T), .008 * np.sin(np.pi * np.linspace(0, 1, T)) ** .4, K)
    pillar = band(along(back_edge, L), np.r_[along(quarter, L * 4 // 5), along(foot, L - L * 4 // 5 + 1)[1:]], .010 * np.sin(np.pi * np.linspace(0, 1, L)) ** .6, K + 4)
    top = np.r_[along(PORTE_HAUT, A), along(gutter, T)[1:], along(quarter, 24)[1:]]
    low = np.stack([np.interp(top[:, 2], belt[::-1, 2], belt[::-1, k]) for k in (0, 1)] + [top[:, 2]], 1)
    order = np.argsort(top[:, 2])
    line = lambda y, z, k: np.interp(z, top[order, 2], top[order, k])

    def wall(y, z):
        """Demi-largeur du plan des vitres latérales."""
        ty, by = line(y, z, 1), np.interp(z, belt[::-1, 2], belt[::-1, 1])
        t = (ty - y) / max(ty - by, 1e-6)
        return line(y, z, 0) * (1 - t) + np.interp(z, belt[::-1, 2], belt[::-1, 0]) * t + .015 * ((ty - by) / .37) ** 2 * 4 * t * (1 - t)

    sunk = lambda g, d: np.stack([g + d, g])
    ob = skin(b, "habitacle", [roof, front, side_rail, pillar, sunk(low, [0, -.05, 0]), sunk(pillar[:, -1], [-.01, -.05, 0])], b.BODY)
    ob["tex"] = b.CARTEX
    I.headliner(b, [roof, front[4:], side_rail, pillar[:-3]], V.CIEL, .016)
    V.seuils(b, belt)

    # Pare-brise et lunette : bande noire au bord, verre, jonc
    for g, name, edges, trim in ((wind, "pare_brise", (.030, .042, .034), jonc), (back, "lunette", (.034, .030, .040), (NOIR, .0065)))[:2 if lunette else 1]:
        pane = inset(g, *edges)
        pane[:, 0, 0] = 0  # les deux moitiés se rejoignent dans l'axe
        band_ = I.frame(g, pane)
        skin(b, "serigraphie", band_ + [lift(q, .0012) for q in band_], b.PLASTIC, NOIR, 50)
        skin(b, name, [pane], b.VITRE, VERRE, 60)
        cord(b, "joint_vitre", np.r_[g[0], g[1:, -1], g[-1, -2::-1]] + [0, .001, 0], trim[1], b.PLASTIC if trim[0] == NOIR else b.CHROME, trim[0])
        cord(b, "joint_vitre", np.r_[pane[0], pane[1:, -1], pane[-1, -2::-1]], .0022, b.PLASTIC, JONC)
    # Côtés : cadres noirs percés, tableaux, verres en retrait
    tours = [contour(*g) for g in glasses]
    outer = np.r_[top[:, [2, 1]], low[::-1][:, [2, 1]]]
    V.peau(b, "cadres", outer, tours, lambda z, y: (wall(y, z), y, z), b.PLASTIC, NOIR)
    V.peau(b, "cadres_dos", np.minimum(outer.mean(0) + (outer - outer.mean(0)) * [1.01, 1.05], [.635, 9]), tours, lambda z, y: (wall(y, z) - .030, y, z), b.HABITACLE, V.NOIR)
    for t in tours:
        ring = np.r_[t, t[:1]]
        at = lambda o: [(wall(y, z) + o, y, z) for z, y in ring]
        skin(b, "tableau", [np.array([at(.0005), at(-.031)])], b.PLASTIC, NOIR, 50)
        V.peau(b, "vitres", t, [], lambda z, y: (wall(y, z) - .009, y, z), b.VITRE, VERRE, .05)
        cord(b, "joint_vitre", at(-.0055)[:-1], .0048, b.PLASTIC, JONC, close=True)
    # Gouttière en saillie, du pied du montant avant à la custode, et lèche-vitre
    cord(b, "gouttiere", along(np.r_[PORTE_HAUT, gutter[1:], quarter[1:]], 90) + [.002, 0, 0], .0085, b.PLASTIC, NOIR)
    sill = along(belt, 60)
    profil = np.array([[-.004, seuil, 0], [.004, seuil - .001, 0], [.010, seuil * .77, 0], [.014, seuil * .23, 0], [.013, -.002, 0], [-.006, -.004, 0]])
    rows = [profil * 0 + profil.mean(0) + sill[0], *(profil + p for p in sill), profil * 0 + profil.mean(0) + sill[-1]]  # bouts fermés
    skin(b, "leche_vitre", [np.array(rows)], b.PLASTIC, NOIR, 40)


SEPARATIONS = .680, -.195, -1.048  # joints de portes à la hauteur du filet
LIGNES = GOUTTIERE, CUSTODE_AR, CEINTURE, RAIL, AXE_TOIT, LU_HAUT, LUNETTE_BORD, LU_BAS, AXE_LU, EPAULE

# --- pièces rapportées
PHARE = (.318, .636, .629, .811)  # intérieur, extérieur, bas, haut du cadre argenté
VERRE_PHARE = (.346, .592, .643, .792)
CALANDRE = (.308, .600, .826)
FEU_AR = (.403, .649, .822)
FILET = pchip([-1.95, -1.60, -1.256, -.681, .194, 1.050, 1.492, 2.023, 2.60], [.816, .836, .851, .866, .877, .879, .877, .875, .871])  # hauteur selon -z
PLAQUE_AR = .750
ACIER, CHROMES = (.62, .63, .65), (.78, .79, .81)


def face_av(x, y):
    """Plan incliné des optiques et de la calandre."""
    return 2.122 + (.81 - y) * .20 - .13 * x * x


def tile(b, path, normal, a, e, y0, y1, out, deep=.012, grain=None):
    """Case de feu, à peine bombée, le long d'un contour entre les abscisses a et e (0 à 1). grain : pas et hauteur des picots moulés."""
    wide = np.linalg.norm(np.diff(path, axis=0), axis=1).sum() * (e - a)
    nu, nv = (17, 9) if not grain else (int(wide / grain[0]) * 4 + 1, int((y1 - y0) / grain[1]) * 4 + 1)
    u, v = np.linspace(0, 1, nu), np.linspace(0, 1, nv)
    at = np.linspace(0, 1, len(path))
    g, n = (np.stack([np.interp(a + (e - a) * u, at, q[:, k]) for k in range(3)], 1)[:, None].repeat(nv, 1) for q in (path, normal))
    g[..., 1] = y0 + (y1 - y0) * v
    h = ((1 - np.abs(2 * u - 1) ** 10)[:, None] * (1 - np.abs(2 * v - 1) ** 6)[None]) ** .5
    if grain:
        h = h * (1 + grain[2] / deep * (np.cos(np.arange(nu) * np.pi / 2)[:, None] + np.cos(np.arange(nv) * np.pi / 2)[None]) / 2 * (h > .9))
    return g + n * (out - deep * (1 - h))[..., None]


FEUX = {"rouge": ((.55, .010, .010), (.55, .02, .02)), "ambre": ((.90, .36, .02), (.90, .50, .10)), "blanc": ((.80, .81, .82), (.90, .92, .95)), "fume": ((.035, .006, .006), (.05, .008, .008))}


def case(b, p, n, a, e, y0, y1, nom, out, pose=lambda g: g):
    """Case de feu : plastique à picots sous une glace teintée. Le rouge s'allume au freinage."""
    fond, glace = FEUX[nom]
    skin(b, "feu", [pose(tile(b, p, n, a, e, y0, y1, out - .007, .006, (.0088, .0088, .0018)))], b.BRAKE if nom == "rouge" else b.OPTIQUE, fond, 60)
    skin(b, "feu_glace", [pose(tile(b, p, n, a, e, y0, y1, out, .008))], b.VERRE, glace, 50)


def piece(p, n, x_in, z_end):
    """Portion gauche d'un contour, du point z_end du flanc jusqu'à x_in près de l'axe, à pas régulier."""
    keep = (p[:, 0] > x_in) & (np.abs(p[:, 2]) >= abs(z_end))
    q, m = p[keep], n[keep]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.linspace(0, d[-1], 90)
    return tuple(np.stack([np.interp(at, d, w[:, k]) for k in range(3)], 1) for w in (q, m))


def shield(side, z_end, z_lip, corner, bow):
    """Contour de pare-chocs vu du dessus, d'un bout à l'autre : demi-largeur, z du bout et de la face, rayon du coin, galbe."""
    s = np.sign(z_lip)
    x1 = side - corner
    face = lambda x: z_lip - s * bow * x * x
    straight = [(side, z) for z in np.linspace(z_end, face(x1) - s * corner, 16)[:-1]]
    e = 2 / 2.4
    turn = [(x1 + corner * np.cos(a) ** e, face(x1) - s * corner * (1 - np.sin(a) ** e)) for a in np.linspace(0, np.pi / 2, 20)]
    flat = [(x, face(x)) for x in np.linspace(x1, 0, 18)[1:]]
    half = straight + turn + flat
    return np.array(half + [(-x, z) for x, z in half[-2::-1]])


def chocs(b, z_end, z_lip, side, inner, top, lip, low, corner, bow, slant):
    """Pare-chocs massif : dessus incliné, lèvre, gorge puis face bombée qui rentre en bas. inner : (demi-largeur, z) contre la tôle."""
    s = np.sign(z_lip)
    line = lambda d, y: [(x, y, z) for x, z in shield(side - d, z_end, z_lip - s * d, max(corner - d, .03), bow)]
    wall = [(x, z) for x, z in shield(inner[0], z_end, inner[1], corner * .55, bow)]
    shelf = [(x, top[0] + (top[1] - top[0]) * min(max((abs(z) - abs(z_end)) / .25, 0), 1), z) for x, z in wall]
    rows = [[(x * .97, y - .10, z - s * .02) for x, y, z in shelf], shelf, line(.012, lip + .010), line(.003, lip + .005), line(0, lip - .002), line(.001, lip - .014),
            line(.007, lip - .020), line(.006, lip - .052), line(.0085, lip - .055), line(.012, lip - .088), line(.022, low + .030), line(.045, low + .008), line(.085, low), [(x * .95, low + .01, z - s * .05) for x, z in wall]]
    skin(b, "pare_chocs", [np.array(rows)], b.PLASTIC, (.026, .026, .028), 30, both=False)
    lead = np.linspace(1, 0, 16)
    for row in rows:  # bouts coupés en biais
        for k, w in enumerate(lead):
            for q in (k, -1 - k):
                x, y, z = row[q]
                row[q] = x, y, z + slant * w * (rows[1][q][1] - y)
    ends = [np.array([[r[k] for r in rows], [(rows[0][k][0], r[k][1], r[k][2]) for r in rows]]) for k in (0, -1)]
    skin(b, "pare_chocs_bout", ends, b.PLASTIC, (.026, .026, .028), 30, both=False)


def headlamp(b, s, x1):
    """Cadre argenté en pente jusqu'à x1, verre strié au fond."""
    x0, _, y0, y1 = PHARE
    a = np.r_[np.linspace(0, 2 * np.pi, 65)[:-1], 0]
    box = lambda x0, x1, y0, y1, p: [(s * ((x0 + x1) / 2 + (x1 - x0) / 2 * np.sign(np.cos(q)) * abs(np.cos(q)) ** p), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sign(np.sin(q)) * abs(np.sin(q)) ** p) for q in a]
    put = lambda ring, d: [(x, y, face_av(x, y) + d) for x, y in ring]
    outer, glass = box(x0, x1, y0, y1, .07), box(*VERRE_PHARE, .26)
    lip = box(x0 + .005, x1 - .005, y0 + .005, y1 - .005, .07)
    rim = box(VERRE_PHARE[0] - .006, VERRE_PHARE[1] + .006, VERRE_PHARE[2] - .006, VERRE_PHARE[3] + .006, .28)
    skin(b, "phare_cadre", [np.array([put(outer, -.045), put(outer, -.002), put(lip, .002), put(rim, -.012), put(rim, -.013)])], b.METAL, ACIER, 30, both=False)
    skin(b, "phare_jonc", [np.array([put(rim, -.013), put(glass, -.012), put(glass, -.022)])], b.PLASTIC, JONC, 30, both=False)
    # Cuvelage parabolique, ampoule sous son cache, glace striée
    hollow(b, b.bpy.data.objects["caisse"], s * .469, .7175, .129, .080, 1.985)
    mid, ring = np.mean(glass[:-1], 0), np.array(glass)
    bowl = [put(glass, -.018)]
    for k in np.linspace(1, 0, 14):
        q = mid + (ring - mid) * k
        bowl.append([(x, y, min(face_av(*mid) - .108 + ((x - mid[0]) ** 2 + (y - mid[1]) ** 2) / .42, face_av(x, y) - .020)) for x, y in q])
    skin(b, "phare_cuvelage", [np.array(bowl)], b.CHROME, (.84, .85, .87), 35, both=False)
    c = (*mid, face_av(*mid) - .108)
    b.lathe("phare_culot", [(.020, -.002), (.017, .010), (.012, .012), (.011, .020)], c, "z", b.METAL, (.45, .45, .47), 24)
    b.lathe("phare_ampoule", [(.0095, .010), (.0095, .042), (.008, .047), (.004, .050), (0, .051)], c, "z", b.GLOW, (1, .97, .86), 20, 60)
    b.lathe("phare_cache", [(0, .068), (.008, .067), (.0125, .062), (.0135, .054), (.0125, .054), (.011, .060), (0, .064)], c, "z", b.CHROME, (.70, .71, .73), 24)
    a = np.r_[np.linspace(0, 2 * np.pi, 193)[:-1], 0]
    ring = np.array(box(*VERRE_PHARE, .26))
    lens = []
    for k in np.linspace(1, 0, 16):
        q = mid + (ring - mid) * k
        stries = lambda x, y: .0011 * np.cos((x - mid[0]) * 2 * np.pi / .0118) * (.35 + .65 * (y < y0 + .072))
        lens.append([(x, y, face_av(x, y) - .006 + .007 * (1 - k * k) + stries(x, y) * min(1, (1 - k) * 12)) for x, y in q])
    skin(b, "phare_glace", [np.array(lens)], b.VERRE, (.90, .92, .95), 60, both=False)


def at(x, y, d):
    """Point de la calandre, à la distance d de son plan."""
    return x, y, face_av(0, y) + d


def mailles():
    """Mailles rectangulaires de la calandre."""
    w, y0, y1 = CALANDRE
    bars = [np.array([[at(x + d, y, e) for d, e in ((-.0022, -.028), (-.0022, -.010), (.0022, -.010), (.0022, -.028))] for y in (y0, y1)]) for x in np.linspace(-w, w, 11)[1:-1]]
    return bars + [np.array([[at(x, y + d, e) for d, e in ((-.0028, -.028), (-.0028, -.006), (.0028, -.006), (.0028, -.028))] for x in (-w, w)]) for y in np.linspace(y0, y1, 9)[1:-1]]


def grille(b, bars, nom):
    w, y0, y1 = CALANDRE
    skin(b, "calandre_fond", [np.array([[at(x, y, -.030) for x in (-w, w)] for y in (y0, y1)])], b.PLASTIC, (.008, .008, .009), both=False)
    ring = lambda m, d: [at(x, y, d) for x, y in ((-w + m, y0 + m), (w - m, y0 + m), (w - m, y1 - m), (-w + m, y1 - m), (-w + m, y0 + m))]
    skin(b, "calandre_cadre", [np.array([ring(0, -.050), ring(0, .006), ring(.004, .010), ring(.013, .010), ring(.017, .004), ring(.017, -.030)])], b.PLASTIC, NOIR, 25, both=False)
    skin(b, "calandre_maille", bars, b.PLASTIC, (.020, .020, .022), 25, both=False)
    # Double barre chromée en diagonale et écusson carré uni
    lean = np.array([.283, .211]) / np.hypot(.283, .211)
    across = np.array([lean[1], -lean[0]])
    for o in (-.0105, .0105):
        ends = [np.array(p) + across * o for p in ((-.140, .615), (.126, .812))]
        g = [[at(*(p + across * d), e) for d, e in ((-.0052, -.003), (-.0052, .006), (-.003, .009), (.003, .009), (.0052, .006), (.0052, -.003))] for p in ends]
        skin(b, "calandre_barre", [np.array(g)], b.CHROME, CHROMES, 25, both=False)
    z = face_av(0, .727)
    b.rbox("ecusson", (0, .727, z + .006), (.080, .080, .022), b.CHROME, CHROMES, .003, rot=-.2)
    b.rbox("ecusson_fond", (0, .727, z + .0125), (.068, .068, .012), b.PLASTIC, (.02, .025, .04), .001, rot=-.2)
    # Cercle fléché et nom de la marque
    q = np.linspace(0, 2 * np.pi, 41)
    face = lambda x, y, h: (x, .727 + y, z + .0190 + h - .2 * y)
    V.tube(b, "ecusson_cercle", [face(.0185 * np.cos(t), .0185 * np.sin(t), 0) for t in q], .0024, b.CHROME, CHROMES, 8, 60, ends=False)
    for i, j in (((.0135, .0135), (.027, .027)), ((.0165, .0275), (.0275, .0275)), ((.0275, .0165), (.0275, .0275))):
        V.tube(b, "ecusson_fleche", [face(*i, 0), face(*j, 0)], .0019, b.CHROME, CHROMES, 8, 4)
    b.rbox("ecusson_barre", face(0, 0, .001), (.054, .0120, .003), b.PLASTIC, (.02, .03, .10), .0005, rot=-.2)
    V.lettres(b, "VOLVO", .0068, (0, 0), lambda u, v, h: face(u, v, .0025 + h), b.CHROME, CHROMES, .0006)
    if nom:
        V.lettres(b, nom, .016, (.185, .642), lambda u, v, h: at(u, v, .001 + h), b.CHROME, CHROMES, .003)


def corner_lamp(b, x0):
    """Clignotant d'angle : verre strié en haut, bloc fumé en bas, qui tournent sur l'aile."""
    x1, r, tail = .742, .028, 1.952
    half = [(x, face_av(x, .72)) for x in np.linspace(x0, x1 - r, 12)[:-1]]
    zc = face_av(x1 - r, .72) - r
    half += [(x1 - r + r * np.sin(a), zc + r * np.cos(a)) for a in np.linspace(0, np.pi / 2, 12)]
    half += [(x1 + .010 * (zc - z), z) for z in np.linspace(zc, tail, 12)[1:]]
    p = along([(x, .72, z) for x, z in half], 90)
    d = np.gradient(p, axis=0)
    n = np.c_[-d[:, 2], 0 * d[:, 0], d[:, 0]] / np.hypot(d[:, 0], d[:, 2])[:, None]
    pose = lambda g: g + np.stack([0 * g[..., 0], 0 * g[..., 0], (.72 - g[..., 1]) * np.linspace(.20, -.12, len(g))[:, None]], 2)
    skin(b, "clignotant_fond", [pose(tile(b, p, n, 0, 1, .624, .816, -.006, .034))], b.PLASTIC, NOIR, 40)
    for nom, y0, y1 in (("blanc", .714, .811), ("fume", .631, .708)):
        case(b, p, n, .02, .98, y0, y1, nom, .006, pose)


def mirror(b, s):
    noir = b.PLASTIC, (.022, .022, .024)
    rounded(b, "retro", s, [(.894, 1.083, .447, .026, .012), (.891, 1.083, .449, .040, .024), (.882, 1.083, .452, .047, .031), (.855, 1.083, .457, .050, .036), (.815, 1.082, .463, .050, .038),
                            (.785, 1.081, .467, .048, .036), (.772, 1.081, .468, .040, .028), (.768, 1.081, .468, .022, .014)], .35, *noir)
    rounded(b, "retro_pied", s, [(.825, 1.040, .466, .010, .012), (.808, 1.026, .470, .016, .018), (.790, 1.008, .480, .024, .028), (.774, .996, .492, .028, .044), (.752, .992, .500, .028, .052)], .7, *noir)
    glass = [[(s * x, 1.083 - h, z + .003), (s * x, 1.083 + h, z + .003), (s * x, 1.083 + h, z - .004), (s * x, 1.083 - h, z - .004)]
             for x, h, z in ((.780, .032, .432), (.788, .040, .429), (.873, .040, .420), (.882, .032, .420))]
    sweep(b, "retro_glace", glass, b.CHROME, (.70, .75, .80))


def platine(shell, s, z, half, y0, y1, o):
    """Petite pièce posée sur le flanc, à l'épaisseur o, bords fermés."""
    g = np.array([[(s * (shell.flank(y, q) + o * k), y, q) for y, k in ((y0, 0), (y0, 1), (y1, 1), (y1, 0))] for q in (z - half, z - half, z + half, z + half)])
    g[0, 1:3, 0] = g[0, [0, 3], 0]
    g[-1, 1:3, 0] = g[-1, [0, 3], 0]
    return g


def grip(b, shell, s, z, mat, color):
    """Poignée dans un creux noir."""
    skin(b, "poignee_creux", [platine(shell, s, z, .068, .888, .940, .003)], b.PLASTIC, NOIR, 25, both=False)
    skin(b, "poignee", [platine(shell, s, z, .056, .903, .933, .012)], mat, color, 25, both=False)


def strips(b, shell, z0):
    """Baguette noire du flanc et son filet, d'une aile avant à l'autre en passant par la poupe."""
    coupes = [z + d for z in SEPARATIONS for d in (.0028, -.0028)]
    for lo, hi, out, r in ((-.044, -.018, .011, .004), (-.003, .003, .0035, .001)):
        rows = []
        for d, o in ((lo, -.004), (lo, out - r), (lo + r, out), (hi - r, out), (hi, out - r), (hi, -.004)):
            p, n = shell.outline(b, lambda z, d=d: float(FILET(-z)) + d, z0, False, coupes)
            rows.append(p + n * o)
        rows = np.array(rows)
        z = rows[0, :, 2]
        cut = [0, *(i + 1 for i in range(len(z) - 1) if min(abs((z[i] + z[i + 1]) / 2 - q) for q in SEPARATIONS) < .002 and abs(z[i] - z[i + 1]) < .006), len(z)]
        for i, j in zip(cut, cut[1:]):
            g = rows[:, i:j]
            ends = [np.stack([g[:, k], np.repeat((g[:1, k] + g[-1:, k]) / 2, 6, 0)]) for k in (0, -1)]
            skin(b, "baguette", [g, *ends], b.PLASTIC, NOIR, 35, both=False)


def wiper(b, s, pivot, tip, gap=.012):
    """Bras et balai couchés sur la vitre, de pied en pointe (x, z)."""
    pivot, tip = np.array(pivot), np.array(tip)
    lay = lambda a, e, h: [(x, dessus(b, x, z) + h, z) for x, z in (pivot + (tip - pivot) * k for k in np.linspace(a, e, 14))]
    foot = lay(0, 0, .004)[0]
    b.lathe("essuie_glace_axe", [(0, .020), (.010, .018), (.013, .0), (.013, -.02)], foot, "y", b.PLASTIC, b.DARK, 14)
    for a, e, h, w in ((0, .60, .026, .0055), (.10, 1, gap, .0055)):
        p = np.array(lay(a, e, h))
        skin(b, "essuie_glace", [np.array([p + d for d in ([0, -w, -w], [0, w, -w], [0, w, w], [0, -w, w], [0, -w, -w])])], b.PLASTIC, b.DARK, both=False)


def front(b, shell, bars, nom, cadre, retro, poignee):
    """Avant commun : optiques, calandre, grille d'auvent, rétroviseurs, poignées, essuie-glaces.
    bars, nom : garnitures de calandre ; cadre : bord extérieur du cadre de phare ; poignee : matière et teinte."""
    for s in (1, -1):
        headlamp(b, s, cadre)
        retro(b, s)
        for z in (-.070, -.930):
            grip(b, shell, s, z, *poignee)
        b.lathe("serrure", [(0, s * .009), (.009, s * .008), (.013, s * .005), (.013, -s * .01)], (s * shell.flank(.778, -.105), .778, -.105), "x", b.CHROME, CHROMES, 20)
        # Lave-phare : petit doigt noir couché sur le bas de l'optique
        stick(b, "lave_phare", (s * .400, .634, face_av(.40, .634) + .022), (s * .335, .656, face_av(.335, .656) + .016), .010, .010)
        b.rbox("butoir", (s * .652, .602, 2.140), (.022, .026, .030), b.PLASTIC, NOIR, .004)
        b.rbox("gicleur", (s * .30, dessus(b, s * .30, 1.10) + .003, 1.10), (.022, .008, .014), b.PLASTIC, b.DARK, .002)
    grille(b, bars, nom)
    corner_lamp(b, cadre + .006)
    # Bandeau noir sous l'arête du capot
    haut = lambda x: np.interp(abs(x), [.560, .664], [.840, .823])
    shade = [[(x, y or haut(x), face_av(x, .82) + d) for x in np.linspace(-.664, .664, 41)] for y, d in ((.812, -.03), (.812, -.004), (0, -.004), (0, -.03))]
    skin(b, "bandeau", [np.array(shade)], b.PLASTIC, NOIR, 30, both=False)
    # Son retour, plus mince, contourne le clignotant
    turn = [(.655, 0, face_av(.655, .72) - .002), *((.714 + .026 * np.sin(a), 0, face_av(.714, .72) - .028 + .026 * np.cos(a)) for a in np.linspace(0, np.pi / 2, 12)), (.738, 0, 1.985)]
    turn = np.array(turn) + [0, 0, -.018]
    skin(b, "bandeau_retour", [np.array([turn * [k, 0, 1] + [0, y, 0] for y, k in ((.812, .96), (.812, 1), (.823, 1), (.823, .96))])], b.PLASTIC, NOIR, 30)
    # Grille d'auvent à lamelles penchées
    slats = []
    for x in np.linspace(-.372, .372, 44):
        line = [(x + d + .010 * k, dessus(b, x, z) + h, z) for k, z in ((-1, .952), (1, .992)) for d, h in ((-.0035, -.002), (-.002, .004), (.002, .004), (.0035, -.002))]
        slats.append(np.array(line).reshape(2, 4, 3))
    skin(b, "auvent", slats, b.PLASTIC, (.17, .16, .16), 30, both=False)
    plaque(b, .490, 2.271, 1)
    wiper(b, 1, (.560, .800), (-.010, .845))
    wiper(b, 1, (-.010, .885), (-.560, .745))


def plaque(b, y, z, s):
    """Plaque dans son support noir. s : 1 devant, -1 derrière."""
    b.rbox("plaque_support", (0, y, z), (.534, .124, .012), b.PLASTIC, NOIR, .003)
    b.rbox("plaque", (0, y, z + s * .0065), (.52, .110, .003), b.BODY, (1, 1, 1), 0)["tex"] = b.CARTEX


def mudflap(b, s, x, z, y0, y1, w, lean=0.0):
    b.rbox("bavette", (s * x, (y0 + y1) / 2, z), (w, y1 - y0, .008), b.RUBBER, (.03, .03, .032), .002, rot=lean)


def spoiler(b, mat, color):
    """Jupe sous le pare-chocs, qui avance en lame ; trois bouches noires au milieu."""
    levels = [(.440, .000, .0), (.405, .000, .0), (.372, .003, .0), (.352, .022, .3), (.338, .040, .7), (.326, .046, 1), (.306, .042, 1), (.300, .030, 1), (.312, -.020, 1)]
    rows = []
    for y, out, k in levels:
        path = shield(.735 + out * .5, 1.790, 2.190 + out, .11, .16)
        rise = np.clip((2.14 - path[:, 1]) / .35, 0, 1) ** 1.1 * (.440 - y) * .62  # le bas remonte vers la roue
        rows.append([(x, y + r, z) for (x, z), r in zip(path, rise)])
    skin(b, "jupe", [np.array(rows)], mat, color, 40, both=False)
    face = lambda x: 2.190 - .16 * x * x
    for x0, x1 in ((-.302, -.124), (-.110, .110), (.124, .302)):
        ring = [[(x, y, face(x) + .002) for x in np.linspace(x0, x1, 9)] for y in (.366, .408)]
        skin(b, "jupe_bouche", [np.array(ring)], b.PLASTIC, (.010, .010, .012), both=False)


def tail_lamps(b, shell):
    """Feux arrière en six cases par côté ; l'ambre et le bas tournent sur le flanc."""
    p, n = shell.outline(b, lambda z: .74, -1.9, False)
    p, n = piece(p, n, FEU_AR[0] - .004, -2.352)
    _, y0, y1 = FEU_AR
    skin(b, "feu_fond", [tile(b, p, n, 0, 1, y0 - .006, y1 + .006, .008, .012)], b.PLASTIC, NOIR, 40)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    cut = [0.012] + [float(np.interp(-x, -p[:, 0], d) / d[-1]) for x in (.622, .511)] + [.988]
    mid = .737
    for k, (a, e) in enumerate(zip(cut, cut[1:])):
        case(b, p, n, a + .004, e - .004, mid + .004, y1, ("ambre", "blanc", "rouge")[k], .017)
        case(b, p, n, a + .004, e - .004, y0, mid - .004, "rouge", .017)


def exhaust(b, x, y, z):
    b.lathe("echappement", [(.021, .20), (.026, .20), (.026, -.050), (.023, -.052), (.021, -.040), (.020, .10)], (x, y, z), "z", b.CHROME, (.75, .75, .77), 28)
    b.lathe("echappement_fond", [(.021, .02), (0, .02)], (x, y, z), "z", b.PLASTIC, (.01, .01, .012), 20)


def plage_arriere(b):
    """Tablette garnie sous la lunette, avec ses enceintes."""
    rows = []
    for t in np.linspace(0, 1, 14):
        row = []
        for u in np.linspace(0, 1, 23):
            x = .700 * u
            z = -1.292 + (np.interp(x, [0, .2, .4, .55, .70], [-1.668, -1.650, -1.614, -1.570, -1.500]) + 1.292) * t
            x = x * (1 - .06 * t)
            row.append((x, b.bpy.data.objects["caisse"].ray_cast(b.to_bl((x, 2, z)), (0, 0, -1))[1][2] + b.RIDE + .005, z))
        rows.append(row)
    rows = np.array(rows)
    skin(b, "plage", [np.r_[(rows[0] - [0, .07, 0])[None], rows]], b.HABITACLE, V.SOMBRE, 40)
    for s in (1, -1):
        b.lathe("enceinte", [(.074, 0), (.070, .012), (.058, .014), (.012, .010), (0, .010)], (s * .40, dessus(b, .40, -1.46) - .006, -1.460), "y", b.PLASTIC, NOIR, 36)


def joints(b, shell, haut=1.0):
    """Joints de portes, montant jusqu'à la hauteur haut, et de capot, creusés dans la caisse."""
    ob = b.bpy.data.objects["caisse"]
    capot = [(x, dessus(b, x, z), z) for z, x in lisse([(2.050, .645), (1.60, .682), (1.20, .718), (.90, .745), (.80, .751)], 40)]
    auvent = [(x, dessus(b, x, z), z) for z, x in lisse([(.900, .742), (.955, .55), (.985, .40), (.990, 0), (.985, -.40), (.955, -.55), (.900, -.742)], 60)]
    for s in (1, -1):
        V.rainure(b, ob, [(s * x, y, z) for x, y, z in capot], (0, 1, 0))
        for door in (PORTE_AV, PORTE_MI, PORTE_AR):
            line = lisse([(door[0][0], haut)] * (haut > 1) + [q for q in door if q[1] > .31], 44)
            V.rainure(b, ob, [(s * shell.flank(y, z), y, z) for z, y in line], (s, 0, 0))
    V.rainure(b, ob, auvent, (0, 1, 0))
    b.shade(ob, 24)


def trappe(b, shell, z0, z1, y0, y1, k=.022):
    """Trappe à essence, à droite : joint creusé et encoche."""
    q = [(z0 + k, y0), (z1 - k, y0), (z1, y0 + k), (z1, y1 - k), (z1 - k, y1), (z0 + k, y1), (z0, y1 - k), (z0, y0 + k), (z0 + k, y0), (z0 + 2 * k, y0)]
    V.rainure(b, b.bpy.data.objects["caisse"], [(-shell.flank(y, z), y, z) for z, y in lisse(q, 90)], (-1, 0, 0), .0040, .006)
    skin(b, "trappe_encoche", [platine(shell, -1, z0 + .010, .012, (y0 + y1) / 2 - .014, (y0 + y1) / 2 + .014, .0012)], b.PLASTIC, NOIR, 25, both=False)


def details(b, c):
    front(b, SHELL, mailles(), "TURBO", PHARE[1], mirror, (b.CHROME, CHROMES))
    chocs(b, 1.768, 2.280, .806, (.768, 2.120), (.590, .628), .563, .434, .13, .12, .06)
    chocs(b, -2.128, -2.588, .846, (.806, -2.495), (.620, .648), .583, .440, .12, .05, .33)
    spoiler(b, b.PAINT, (1, 1, 1))
    strips(b, SHELL, 1.975)
    tail_lamps(b, SHELL)
    face = SHELL.rear_z
    b.rbox("plaque_logement", (0, .735, face(0, .74) - .002), (.772, .174, .012), b.PLASTIC, NOIR, .003)
    for s in (1, -1):
        b.rbox("plaque_cadre", (s * .394, .735, face(.394, .74) - .006), (.014, .172, .014), b.PLASTIC, (.10, .012, .016), .003)
        b.rbox("eclairage", (s * .180, .816, face(0, .74) - .014), (.080, .014, .024), b.PLASTIC, NOIR, .004)
        mudflap(b, s, .700, .830, .175, .330, .200, .12)
        mudflap(b, s, .650, -1.735, .165, .400, .250, -.10)
        b.rbox("butoir", (s * .640, .628, -2.505), (.022, .026, .030), b.PLASTIC, NOIR, .004)
    plaque(b, PLAQUE_AR, face(0, .75) - .008, -1)
    b.lathe("serrure", [(0, -.010), (.011, -.009), (.015, -.005), (.015, .01)], (0, .897, face(0, .897)), "z", b.CHROME, CHROMES, 22)
    plage_arriere(b)
    r = b.bpy.data.objects["caisse"]
    joints(b, SHELL)
    malle = lisse([(-1.690, .660), (-1.722, .40), (-1.730, 0), (-1.722, -.40), (-1.690, -.660)], 40)
    V.rainure(b, r, [(x, dessus(b, x, z), z) for z, x in malle], (0, 1, 0))
    for s in (1, -1):
        V.rainure(b, r, [(s * x, dessus(b, s * x, z), z) for z, x in lisse([(-1.66, .668), (-1.72, .672), (-2.10, .695), (-2.47, .712)], 30)], (0, 1, 0))
    trappe(b, SHELL, *TRAPPE)
    b.shade(r, 24)
    dos = lambda u, v, h: (-u, v, SHELL.rear_z(-u, v) - h)
    V.lettres(b, "VOLVO", .033, (-.555, .893), dos, b.CHROME, CHROMES)
    V.lettres(b, "240 TURBO", .028, (.555, .893), dos, b.CHROME, CHROMES)
    for s in (1, -1):
        V.lettres(b, "VOLVO", .026, (-s * .805, .785), lambda u, v, h: (s * (SHELL.flank(v, -s * u) + h), v, -s * u), b.CHROME, (.45, .46, .48), .0016)
    V.habitacle(b, [([(0, -.840), (.716, -.840), (.704, -1.300), (0, -1.300)], .800)])
    V.dessous(b, SHELL, -2.44, [(.310, .345, -1.700), (.390, .378, -2.030)])
    rounded(b, "reservoir", 1, [(x, .412, -2.09, .075 * k, .270 * k) for x, k in ((-.375, .3), (-.360, .8), (-.320, 1), (.320, 1), (.360, .8), (.375, .3))], .5, b.PLASTIC, (.02, .02, .022))
    rounded(b, "silencieux", 1, [(x, .402, -2.12, .050 * k, .230 * k) for x, k in ((.390, .3), (.405, .8), (.440, 1), (.640, 1), (.675, .8), (.690, .3))], .6, b.METAL, (.34, .335, .33))
    exhaust(b, .572, .365, -2.418)
    TASSE.tasser(b)


# --- dessin
PORTE_AV = [(.640, 1.000), (.650, .961), (.670, .901), (.679, .838), (.680, .739), (.677, .641), (.666, .553), (.652, .454), (.646, .391), (.640, .300)]
PORTE_MI = [(-.212, 1.000), (-.205, .968), (-.195, .883), (-.195, .749), (-.201, .614), (-.213, .491), (-.223, .399), (-.226, .300)]
PORTE_AR = [(-1.020, 1.000), (-1.039, .981), (-1.048, .879), (-1.051, .758), (-1.039, .692), (-.980, .625), (-.930, .551), (-.902, .477), (-.884, .404), (-.880, .300)]
TRAPPE = (-1.885, -1.674, .645, .803)
JOINT = (38, 38, 42)


class Vue:
    """Vue de côté ou de dessus où l'on dessine dans les cotes relevées."""

    def __init__(self, view, tasse=TASSE):
        self.view, self.tasse = view, tasse

    def fit(self, pts, close=False):
        """Points resserrés, puis tassés comme la caisse."""
        q = np.array([*pts, pts[0]] if close else pts, float)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        at = np.unique(np.r_[d, np.arange(0, d[-1], .03)])
        z, y = (np.interp(at, d, q[:, k]) for k in (0, 1))
        return list(zip(self.tasse(z, y if self.view.kind != "top" else np.full(len(z), .97)), y))

    def poly(self, pts, rgb, mat):
        self.view.poly(self.fit(pts, True), rgb, mat)

    def line(self, pts, w, rgb=JOINT, close=False):
        self.view.line(self.fit(pts, close), w, rgb)

    def text(self, z, y, *a, **k):
        self.view.text(float(self.tasse(z, y)), y, *a, **k)


def paint_front(t, v, tasse=TASSE):
    """Dessin commun : portes, capot, optiques, plaque."""
    f, top, sides = v["front"], Vue(v["top"], tasse), [Vue(v[k], tasse) for k in ("left", "right")]
    for s in sides:
        for door in (PORTE_AV, PORTE_MI, PORTE_AR):
            s.line(door, .0055)
    for sg in (1, -1):
        top.line([(2.06, sg * .644), (1.60, sg * .682), (1.20, sg * .718), (.90, sg * .745), (.78, sg * .752)], .006)
        top.line([(.985, sg * .40), (.955, sg * .55), (.900, sg * .745)], .004)
    top.poly([(.945, .388), (.945, -.388), (1.000, -.388), (1.000, .388)], t.BLACK, t.MATTE)
    t.plate(f, 0, .490)


def paint(t, v, c):
    paint_front(t, v)
    r, top = v["rear"], Vue(v["top"])
    for s in (Vue(v["left"]), Vue(v["right"])):
        s.poly([(.95, .20), (.95, .384), (-.25, .392), (-.98, .395), (-.98, .20)], t.BLACK, t.MATTE)
    z0, z1, y0, y1 = TRAPPE
    k = .022
    Vue(v["right"]).line([(z0 + k, y0), (z1 - k, y0), (z1, y0 + k), (z1, y1 - k), (z1 - k, y1), (z0 + k, y1), (z0, y1 - k), (z0, y0 + k)], .003, (120, 120, 124), close=True)
    for sg in (1, -1):
        top.line([(-1.66, sg * .668), (-1.72, sg * .672), (-2.10, sg * .695), (-2.49, sg * .714)], .0045)
        r.line([(sg * .714, .965), (sg * .714, .862)], .004, JOINT)
        for x in np.linspace(.10, .56, 14):  # prises d'air sous la lunette
            top.poly([(-1.700, sg * x), (-1.700, sg * (x + .022)), (-1.712, sg * (x + .022)), (-1.712, sg * x)], t.BLACK, t.PAINT)
    top.line([(-1.690, -.668), (-1.722, -.40), (-1.730, 0), (-1.722, .40), (-1.690, .668)], .004)
    t.plate(r, 0, PLAQUE_AR)


CAR = dict(shape=lambda b: (SHELL.body(b), cabin(b, LIGNES, (VERRE_AV, VERRE_AR, CUSTODE))), details=details, paint=paint, rally=False, realiste=True)
