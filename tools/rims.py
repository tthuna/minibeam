"""Jantes d'origine relevées sur les voitures : RIMS = {nom: fonction(b, W, rim, c0)}, b étant build_cars."""
import math

import numpy as np

from car_shape import pchip

GOLD, BLACK = (.62, .40, .13), (.015, .015, .017)
NUT = (.50, .50, .53)


def at(r, a, h):
    """Point de la jante : rayon, angle depuis le haut, hauteur vers l'extérieur."""
    return h, r * math.cos(a), r * math.sin(a)


def turned(b, c0, name, profile, color, steps=72, angle=35, mat=None):
    b.lathe(name, profile, c0, "x", b.METAL if mat is None else mat, color, steps, angle)


def barrel(b, W, rim, c0, color, edge, steps=72):
    """Jante : rebord extérieur, face visible `edge` [(retrait depuis le rebord, hauteur / W)], puis fût vers l'intérieur."""
    turned(b, c0, "jante", [(rim, W * .86), (rim - .002, W * .93), (rim - .006, W * .95), (rim - .010, W * .93), *((rim - d, W * h) for d, h in edge),
                            (rim - .032, -W * .30), (rim - .020, -W * .85), (rim, -W * .88)], color, steps, 40)


def spokes(b, n, rows, color, first=0.0, depth=.030, bevel=.004, crown=0.0, steps=16, mat=None):
    """n branches semblables. rows : (rayon, demi-largeur d'un côté, de l'autre, hauteur, gorge au milieu, décalage d'angle).

    Les flancs suivent les rayons ; là où deux branches se touchent elles forment un voile continu."""
    rows = np.array([(*r, *(0,) * (6 - len(r))) for r in rows], float)
    rows = pchip(rows[:, 0], rows)(np.linspace(rows[0, 0], rows[-1, 0], steps))
    split, thin = int(rows[:, 4].any()), n > 12
    verts, faces = [], []
    for i in range(n):
        base = len(verts)
        for r, left, right, h, groove, shift in rows:
            free = r * math.pi / n
            ring = []
            for side, w in ((1, left), (-1, right)):
                w = min(w, free)
                soft = bevel * min((free - w) / .008, 1) if not thin else bevel  # pas d'arête au milieu du voile
                e = min(bevel, w * .5)
                half = [(w, -depth), (w, -soft), (w * .5, 0)] if thin else [(w, -depth), (w, -soft), (w - .3 * e, -.3 * soft), (w - e, 0), (w * .5, 0)]
                half += [(w * .30, -groove)] * split
                ring.append([(side * s, h + d + crown * (1 - (s / w) ** 2) * (d == 0)) for s, d in half])
            for s, x in ring[0] + [(0, h + crown - groove)] + ring[1][::-1]:
                verts.append(at(r, first + shift + i * math.tau / n + s / r, x))
        m = len(ring[0]) * 2 + 1
        faces += [(base + k * m + j, base + k * m + j + 1, base + (k + 1) * m + j + 1, base + (k + 1) * m + j) for k in range(steps - 1) for j in range(m - 1)]
    ob = b.to_object("branche", verts, faces, b.METAL if mat is None else mat)
    ob["color"] = color
    b.shade(ob, 35)


def studs(b, c0, n, radius, h, first=0.0, size=.0085, well=.0125, color=NUT, tall=.006):
    """Écrous coniques à six pans au fond de leurs puits sombres, bout du goujon visible ; sans `size`, trous seuls."""
    for i in range(n):
        _, y, z = at(radius, first + i * math.tau / n, 0)
        c = (c0[0], c0[1] + y, c0[2] + z)
        b.lathe("puits", [(well, h - .004), (well, h + .0010), (0, h + .0012)], c, "x", b.PLASTIC, BLACK, 24, 30)
        if size:
            b.lathe("portee", [(size * 1.32, h + .0008), (size * 1.04, h + .0030)], c, "x", b.CHROME, color, 24, 40)
            b.lathe("ecrou", [(size * 1.05, h + .0020), (size * 1.05, h + tall * .85), (size * .88, h + tall), (size * .52, h + tall)], c, "x", b.CHROME, color, 6, 20)
            b.lathe("goujon", [(size * .52, h + tall), (size * .50, h + tall * .75), (size * .44, h + tall * .72), (size * .42, h + tall * 1.12), (size * .30, h + tall * 1.22), (0, h + tall * 1.22)], c, "x", b.METAL, (.24, .24, .25), 16, 35)


def valve(b, W, a, r, h):
    """Valve coudée vers l'extérieur, avec son bouchon, et ses masselottes collées à l'opposé dans le fût."""
    def pipe(name, p, q, k0, k1, mat, color):
        p, q = np.array(at(p[0], a, p[1])), np.array(at(q[0], a, q[1]))
        d = (q - p) / np.linalg.norm(q - p)
        u = np.array([0, -math.sin(a), math.cos(a)])
        v = np.cross(d, u)
        verts = [tuple(c + k * (math.cos(t) * u + math.sin(t) * v)) for c, k in ((p, k0), (q, k1)) for t in np.linspace(0, math.tau, 12, endpoint=False)]
        ob = b.to_object(name, verts, [(i, (i + 1) % 12, 12 + (i + 1) % 12, 12 + i) for i in range(12)] + [tuple(range(12, 24))], mat)
        ob["color"] = color
        b.outward(ob)
        b.shade(ob, 40)
    pipe("valve", (r + .006, W * h - .010), (r - .002, W * h + .008), .0046, .0034, b.PLASTIC, BLACK)
    pipe("valve_bouchon", (r - .002, W * h + .008), (r - .0064, W * h + .018), .0040, .0036, b.PLASTIC, (.035, .035, .038))
    for i in range(5):
        k = a + math.pi + (i - 2) * .058
        verts = [at(q, k + d / .194, -W * .22 + e) for q in (.1968, .1905) for d, e in ((-.0050, -.008), (.0050, -.008), (.0050, .008), (-.0050, .008))]
        ob = b.to_object("masselotte", verts, [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], b.METAL)
        ob["color"] = (.34, .34, .35)
        b.outward(ob)
        b.shade(ob, 30)


def tyre(b, R, W, rim, c0):
    """Pneu sport : bande de roulement sculptée en pavés inclinés, épaules rainurées, flanc avec bourrelet et marquage de taille."""
    G = .0068  # profondeur des rainures
    side = [(rim - .004, .850), (rim + .003, .905), (rim + .008, .960), (rim + .013, .985), (rim + .016, .968), (rim + .019, .962), (rim + .030, .985), (rim + .044, .996), (rim + .056, .990), (rim + .066, .972), (rim + .0685, .982), (rim + .0715, .980), (rim + .074, .952),
            (R - .0190, .925), (R - .0105, .880), (R - .0050, .820), (R - .0022, .760)]
    ribs = [(.740, .400), (.330, .045), (-.045, -.330), (-.400, -.740)]  # nervures entre les trois gorges et les épaules
    prof = [(r, h, 0) for r, h in side]
    for k, (h0, h1) in enumerate(ribs):
        deep = 1.0 if k in (0, 3) else .8
        prof += [(R - .0009, h0, deep), (R, h0 - .012, deep), (R + .0002, (h0 + h1) / 2, deep if k in (0, 3) else 0), (R, h1 + .012, deep), (R - .0009, h1, deep)]
        if k < 3:
            prof += [(R - G, h1 - .014, 0), (R - G, ribs[k + 1][0] + .014, 0)]
    prof += [(r, -h, 0) for r, h in side[::-1]]
    shoulder = [1.0 if .760 <= abs(h) <= .885 and r > R - .012 else 0 for r, h, _ in prof]
    n, cols = 40, (0, .035, .165, .200, .47, .735)
    verts, faces, m = [], [], len(prof)
    for i in range(n):
        for c, f in enumerate(cols):
            for j, (r, h, d) in enumerate(prof):
                lean = .85 * min(abs(h), .80) * math.tau / n * 1.6  # sculpture en flèche
                cut = c in (1, 2)
                r -= G * .92 * d * cut + .0042 * shoulder[j] * cut
                if abs(h) > .86 and r < R - .012:
                    lean = .85 * .80 * math.tau / n * 1.6
                verts.append(at(r, (i + f) * math.tau / n - lean, W * h))
    k = n * len(cols)
    faces = [(i * m + j, (i + 1) % k * m + j, (i + 1) % k * m + j + 1, i * m + j + 1) for i in range(k) for j in range(m - 1)]
    ob = b.to_object("pneu", verts, faces, b.RUBBER)
    ob["color"] = (.045, .045, .048)
    b.outward(ob)
    b.shade(ob, 32)
    wall = np.array(sorted((r, h) for r, h in side if r > rim + .018))
    for text, first in (("225/40 R18", 0), ("RADIAL", math.pi / 2), ("225/40 R18", math.pi), ("TUBELESS", -math.pi / 2)):
        mark(b, text, .0190, rim + .0325, first, lambda r: W * np.interp(r, wall[:, 0], wall[:, 1]))


def mark(b, text, size, r0, first, wall):
    """Lettres moulées en relief de 0,8 mm sur le flanc, en arc autour de l'axe."""
    curve = b.bpy.data.curves.new("texte", "FONT")
    curve.body, curve.size, curve.align_x, curve.space_character = text, size, "CENTER", 1.15
    curve.font = b.bpy.data.fonts.load("C:/Windows/Fonts/arialbd.ttf", check_existing=True)
    curve.extrude, curve.resolution_u = .0008, 3
    ob = b.bpy.data.objects.new("texte", curve)
    b.bpy.context.scene.collection.objects.link(ob)
    me = b.bpy.data.meshes.new_from_object(ob.evaluated_get(b.bpy.context.evaluated_depsgraph_get()))
    verts = []
    for v in me.vertices:
        r = r0 + v.co.y
        verts.append(at(r, first - v.co.x / r0, wall(r) + v.co.z))
    out = b.to_object("marquage", verts, [tuple(p.vertices) for p in me.polygons], b.RUBBER)
    out["color"] = (.085, .085, .090)
    b.outward(out)
    b.shade(out, 30)
    b.bpy.data.objects.remove(ob)


def disc(b, W, c0):
    """Disque ventilé, percé et rainuré, sur son bol, avec le moyeu."""
    IRON, HAT = (.52, .52, .54), (.17, .17, .18)
    lo, hi, r0, r1 = -W * .22, W * .02, .096, .163
    for x0, x1 in ((lo, lo + .008), (hi - .008, hi)):
        b.lathe("disque", [(r0, x0), (r1 - .0008, x0), (r1, x0 + .0008), (r1, x1 - .0008), (r1 - .0008, x1), (r0, x1)], c0, "x", b.METAL, IRON, 96, 30)
    # Perçages en spirale et rainures : creux sombres cernés d'un chanfrein
    for i in range(12):
        for k in range(4):
            a, r = i * math.tau / 12 + k * .105, .108 + k * .0145
            _, y, z = at(r, a, 0)
            c = (c0[0], c0[1] + y, c0[2] + z)
            b.lathe("percage", [(.0036, hi + .0001), (.0029, hi + .0005), (.0027, hi + .0002)], c, "x", b.METAL, (.30, .30, .31), 12, 40)
            b.lathe("percage_fond", [(.0028, hi + .0003), (0, hi + .0003)], c, "x", b.PLASTIC, BLACK, 12)
        if i % 2 == 0:
            line = [(r, i * math.tau / 12 + .42 - (r - .1) * 5.5) for r in np.linspace(.101, .159, 7)]
            verts = [at(r, a + s * .0011 / r, hi + .0003) for r, a in line for s in (-1, 1)]
            ob = b.to_object("rainure", verts, [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(6)], b.PLASTIC)
            ob["color"] = BLACK
    for i in range(40):  # ailettes de ventilation
        a = i * math.tau / 40
        verts = [at(r, a + s * .0016 / r + (r - r0) * 3.2, x) for r in (r0 + .004, r1 - .003) for s, x in ((-1, lo + .008), (1, lo + .008), (1, hi - .008), (-1, hi - .008))]
        ob = b.to_object("ailette", verts, [(0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7), (4, 5, 6, 7)], b.METAL)
        ob["color"] = HAT
    b.lathe("bol", [(r0 + .001, hi - .001), (r0 - .001, hi + .001), (r0 - .004, hi + .002), (.082, hi + .003), (.080, W * .10), (.077, W * .115), (.036, W * .115), (.034, W * .16), (.030, W * .175), (0, W * .175)], c0, "x", b.METAL, HAT, 64, 35)


def impreza_coupe(b, W, rim, c0):
    """Cinq larges branches dorées, légèrement tournantes, fourchues au rebord."""
    barrel(b, W, rim, c0, GOLD, [(.014, .86), (.017, .80), (.022, .78), (.025, .74), (.029, .40)])
    turn = math.radians(-17)
    valve(b, W, turn + math.pi / 5, .1935, .52)
    spokes(b, 5, [(.028, .05, .05, W * .56), (.070, .060, .060, W * .575), (.083, .0520, .0520, W * .588), (.088, .0450, .0480, W * .592), (.095, .0385, .0415, W * .60), (.106, .0335, .0360, W * .612), (.122, .0290, .0315, W * .628), (.144, .0245, .029, W * .65),
                  (.165, .0275, .0295, W * .68), (.182, .035, .036, W * .705), (.203, .047, .051, W * .73)], GOLD, turn, .034, .005, .0012, 20)
    turned(b, c0, "moyeu", [(0, W * .640), (.026, W * .640), (.029, W * .632), (.031, W * .60), (.031, W * .5)], GOLD, 40)
    turned(b, c0, "embase", [(.030, W * .578), (.064, W * .580), (.067, W * .57), (.067, W * .5)], GOLD, 48)
    studs(b, c0, 5, .050, W * .582, turn)
    for i in range(5):  # trou de fourche au bout de chaque branche
        a = turn + i * math.tau / 5
        p = [at(.200, a + k / .2, W * .735) for k in (-.008, .008)] + [at(.196, a + .008 / .2, W * .732), at(.186, a + .001 / .2, W * .722), at(.186, a - .002 / .2, W * .722), at(.196, a - .008 / .2, W * .732)]
        ob = b.to_object("fourche", [(x + .0018, y, z) for x, y, z in p], [tuple(range(6))], b.PLASTIC)
        ob["color"] = BLACK


def r34(b, W, rim, c0):
    """Six branches fines, creusées vers un petit moyeu central."""
    paint = (.52, .53, .54)
    barrel(b, W, rim, c0, paint, [(.013, .88), (.024, .80), (.038, .76), (.041, .72), (.043, .30)])
    valve(b, W, math.pi / 6, .180, .52)
    spokes(b, 6, [(.014, .03, .03, W * .60), (.030, .0200, .0200, W * .59), (.045, .0205, .0205, W * .55), (.065, .0180, .0180, W * .54), (.095, .0150, .0150, W * .57), (.140, .0135, .0135, W * .68),
                  (.180, .0135, .0135, W * .78), (.198, .0140, .0140, W * .84), (.214, .018, .018, W * .885)], paint, 0, .036, .0035, .0030, 20)
    turned(b, c0, "moyeu", [(.0125, W * .50), (.0135, W * .655), (.017, W * .665), (.021, W * .65), (.023, W * .60), (.023, W * .4)], paint, 36)
    turned(b, c0, "alesage", [(.0135, W * .60), (0, W * .60)], BLACK, 24, mat=b.PLASTIC)


def s180(b, W, rim, c0):
    """Sept branches larges qui s'effilent vers le rebord ; quatre écrous."""
    paint = (.50, .51, .51)
    barrel(b, W, rim, c0, paint, [(.013, .84), (.016, .80), (.034, .77), (.037, .74), (.040, .30)])
    first = math.pi / 7
    valve(b, W, first + math.pi / 7, .184, .52)
    spokes(b, 7, [(.018, .05, .05, W * .74), (.095, .05, .05, W * .755), (.106, .049, .049, W * .76), (.111, .0440, .0440, W * .762), (.120, .0400, .0400, W * .766), (.137, .0345, .0345, W * .77), (.160, .028, .028, W * .775),
                  (.180, .0215, .0215, W * .775), (.190, .0225, .0225, W * .775), (.194, .027, .027, W * .772)], paint, first, .030, .0035, 0, 18)
    turned(b, c0, "moyeu", [(0, W * .785), (.019, W * .785), (.022, W * .775), (.0225, W * .73)], paint, 36)
    studs(b, c0, 4, .064, W * .752, size=.0085, well=.0130, color=(.42, .42, .44), tall=.005)


def fc3s(b, W, rim, c0):
    """Cinq branches plates, couronne rivetée et large rebord poli."""
    paint, polish = (.50, .52, .53), (.72, .74, .75)
    barrel(b, W, rim, c0, polish, [(.013, .87), (.018, .76), (.034, .60), (.046, .52), (.050, .50)])
    valve(b, W, math.pi / 5, .186, .62)
    turned(b, c0, "couronne", [(rim - .044, W * .46), (rim - .046, W * .545), (rim - .049, W * .56), (.160, W * .555), (.157, W * .53), (.156, W * .20)], paint)
    spokes(b, 5, [(.030, .0285, .0285, W * .40), (.060, .0285, .0285, W * .40), (.120, .0285, .0285, W * .41), (.128, .0285, .0285, W * .42), (.142, .0285, .0285, W * .53), (.160, .0285, .0285, W * .562)],
           paint, 0, .026, .003, 0, 16)
    turned(b, c0, "moyeu", [(.015, W * .38), (.0155, W * .475), (.018, W * .485), (.044, W * .485), (.046, W * .47), (.048, W * .455), (.053, W * .455), (.055, W * .44), (.055, W * .2)], paint, 48)
    turned(b, c0, "alesage", [(.0157, W * .47), (0, W * .47)], BLACK, 24, mat=b.PLASTIC)
    studs(b, c0, 5, .031, W * .486, size=0, well=.0062)
    for i in range(24):
        _, y, z = at(.1705, (i + .5) * math.tau / 24, 0)
        b.lathe("rivet", [(.0033, W * .55), (.0030, W * .575), (0, W * .582)], (0, c0[1] + y, z), "x", b.METAL, (.10, .10, .11), 8, 40)


def fd3s(b, W, rim, c0):
    """Étoile à cinq branches fines et galbées."""
    paint = (.60, .58, .55)
    barrel(b, W, rim, c0, paint, [(.012, .88), (.015, .80), (.020, .78), (.023, .72), (.026, .30)])
    valve(b, W, math.pi / 5, .197, .52)
    spokes(b, 5, [(.010, .05, .05, W * .60), (.055, .05, .05, W * .60), (.070, .044, .044, W * .60), (.078, .040, .040, W * .605), (.095, .0345, .0345, W * .62), (.120, .0305, .0305, W * .65),
                  (.150, .0280, .0280, W * .69), (.180, .0265, .0265, W * .72), (.196, .0260, .0260, W * .72), (.207, .0260, .0260, W * .66)], paint, 0, .034, .006, .0035, 20)
    turned(b, c0, "moyeu", [(0, W * .655), (.020, W * .655), (.024, W * .645), (.026, W * .58)], paint, 36)
    studs(b, c0, 5, .057, W * .625, size=.0095, well=.0130, color=(.56, .54, .52))


def volvo(b, W, rim, c0):
    """Cinq doubles branches polies, fendues sur toute leur longueur."""
    paint = (.74, .75, .77)
    barrel(b, W, rim, c0, paint, [(.013, .87), (.016, .80), (.026, .76), (.030, .70), (.034, .30)])
    valve(b, W, math.pi + math.pi / 5, .190, .52)
    spokes(b, 5, [(.020, .05, .05, W * .60), (.055, .05, .05, W * .61), (.070, .043, .043, W * .62, 0), (.082, .037, .037, W * .64, .005), (.100, .033, .033, W * .67, .014), (.140, .033, .033, W * .71, .018),
                  (.175, .036, .036, W * .75, .018), (.202, .040, .040, W * .77, .014)], paint, math.pi, .034, .005, .001, 18)
    turned(b, c0, "moyeu", [(.0225, W * .45), (.0235, W * .66), (.027, W * .67), (.031, W * .655), (.033, W * .58)], paint, 40)
    turned(b, c0, "alesage", [(.0237, W * .615), (0, W * .615)], BLACK, 28, mat=b.PLASTIC)
    studs(b, c0, 5, .055, W * .615, 0, .0100, .0135, (.62, .62, .65), .008)


def volvo_break(b, W, rim, c0):
    """Rayons croisés autour d'un grand voile central."""
    paint = (.62, .63, .64)
    barrel(b, W, rim, c0, paint, [(.013, .87), (.016, .80), (.021, .78), (.024, .72), (.030, .60), (.034, .30)], 56)
    valve(b, W, math.pi / 20, .190, .50)
    n, lean = 20, math.pi / 20
    for s in (1, -1):
        spokes(b, n, [(.100, .0037, .0037, W * .66, 0, -s * lean * .55), (.150, .0033, .0033, W * .70, 0, -s * lean * .05), (.202, .0038, .0038, W * .73, 0, s * lean * .55)], paint, 0, .014, .0015, .0008, 5)
    turned(b, c0, "voile", [(.030, W * .70), (.085, W * .70), (.100, W * .695), (.108, W * .675), (.111, W * .64), (.111, W * .30)], paint, 48)
    for i in range(n):  # tétons d'attache des rayons sur le voile
        _, y, z = at(.099, i * math.tau / n, 0)
        b.lathe("attache", [(.0050, W * .69), (.0042, W * .715), (0, W * .72)], (0, c0[1] + y, z), "x", b.METAL, paint, 6, 50)
    turned(b, c0, "moyeu", [(0, W * .74), (.018, W * .74), (.021, W * .725), (.023, W * .735), (.027, W * .745), (.031, W * .735), (.032, W * .69)], paint, 30)
    studs(b, c0, 5, .067, W * .70, math.pi, .0120, .0160, (.60, .60, .63), .009)


RIMS = {"impreza_coupe": impreza_coupe, "r34": r34, "180sx": s180, "fc3s": fc3s, "fd3s": fd3s, "volvo_break": volvo_break, "volvo": volvo}
