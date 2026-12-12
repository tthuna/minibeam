"""Nissan Skyline GT-R R34 (BNR34). Mêmes repères et clés que car_specs.py."""
import math

# Feux ronds arrière : (x, y, rayon)
ROUNDS = [(.625, .800, .084), (.415, .800, .064)]
# Bouches du pare-chocs avant, demi-dessin (x, y)
MOUTH = [(0, .215), (.53, .215), (.43, .440), (0, .440)]
DUCT = [(.615, .225), (.745, .245), (.715, .395), (.565, .395)]


def hull(b, ob, f):
    """Retouche la tôle : f(x, y, z) rend la nouvelle position, y au-dessus du sol."""
    for v in ob.data.vertices:
        x, y, z = b.from_bl(v.co)
        x, y, z = f(x, y + b.RIDE, z)
        v.co = b.to_bl((x, y - b.RIDE, z))


def prism(b, name, pts, z0, z1, mat, color):
    """Extrusion le long de z d'un contour (x, y)."""
    n = len(pts)
    ob = b.to_object(name, [(x, y - b.RIDE, z) for z in (z0, z1) for x, y in pts],
                     [(*range(n),), (*range(n, 2 * n),)] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], mat)
    ob["color"] = color
    return ob


def details(b, c):
    roof, belt, top, width = (b.curve(c[k]) for k in ("roof", "belt", "top", "width"))
    s1 = b.smooth
    body = b.bpy.data.objects["caisse"]

    def press(x, y, z):  # bossage du capot
        if y > .70 and z > .7:
            y += .024 * float(s1(.44, .34, abs(x)) * s1(.75, .95, z) * s1(2.06, 1.80, z))
        if abs(x) > .7:  # pli tendu à hauteur de poignée
            x += math.copysign(.009 * max(0, 1 - abs(y - .81) / .09) * float(s1(2.0, 1.7, abs(z))), x)
        return x, y, z
    hull(b, body, press)
    mirrored = lambda p: [(-x, y) for x, y in p]
    for pts in (MOUTH[1:3] + mirrored(MOUTH[1:3])[::-1], DUCT, mirrored(DUCT)):
        cut = prism(b, "bouche", pts, 1.93, 2.5, b.PLASTIC, b.DARK)
        b.apply(body, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="MANIFOLD"))
        b.bpy.data.objects.remove(cut)
    b.shade(body, 32)
    # Échangeur : boîtes d'extrémité et ailettes
    b.rbox("echangeur", (0, .325, 1.98), (.74, .170, .08), b.METAL, (.50, .52, .54), .008)
    for i in range(6):
        b.rbox("ailette", (0, .256 + i * .0275, 2.024), (.72, .011, .016), b.METAL, (.80, .82, .84), 0)

    for s in (1, -1):
        yb, zb = float(belt(.60)) + .080, .55
        b.rbox("retro", (s * .855, yb, zb), (.18, .115, .10), b.PAINT, (1, 1, 1), .022, lambda x, y, z: (x, y * (1 - .15 * max(z, 0)), z - .15 * s * x))
        b.rbox("retro_glace", (s * .855, yb, zb - .052), (.145, .085, .006), b.CHROME, (.7, .75, .8), 0)
        b.rbox("retro_pied", (s * .755, yb - .045, zb), (.12, .035, .06), b.PLASTIC, b.DARK, .01)
        b.rbox("jupe", (s * .775, .185, 0), (.09, .085, 1.74), b.PAINT, (1, 1, 1), .012)
        for z, y in c["handles"]:
            b.rbox("poignee", (s * (float(width(z)) * .978 + .008), y + .004, z), (.026, .028, .15), b.PAINT, (1, 1, 1), .008)
        b.rbox("essuie_glace", (s * .30 - .06, float(roof(.76)) + .022, .74), (.52, .010, .014), b.PLASTIC, b.DARK, 0, rot=-.5)
        for k in (.12, .30):
            b.rbox("derive", (s * k, .245, -2.13), (.014, .15, .20), b.PLASTIC, b.DARK, .003)

    b.rbox("lame", (0, .150, 2.00), (1.56, .024, .30), b.PLASTIC, b.DARK, .006, lambda x, y, z: (x, y, z - .75 * abs(x) ** 2.6))
    b.rbox("diffuseur", (0, .30, -2.10), (.96, .12, .16), b.PLASTIC, b.DARK, .01)
    b.lathe("echappement", [(.046, .14), (.064, .14), (.064, -.14), (.056, -.14), (.052, .12), (0, .12)], (-.55, .275, -2.13), "z", b.CHROME, (.78, .78, .80), 36)
    b.lathe("echappement_fond", [(0, -.05), (.053, -.05)], (-.55, .275, -2.13), "z", b.PLASTIC, (.01, .01, .012), 36)
    b.rbox("antenne", (-.33, float(roof(-.75)) + .11, -.82), (.006, .28, .006), b.PLASTIC, b.DARK, 0, rot=-.5)

    # Aileron : lame relevée sur deux montants, joues aux bouts
    deck = float(top(-1.85))
    wy = deck + .225
    b.rbox("aileron", (0, wy, -1.915), (1.54, .040, .27), b.PAINT, (1, 1, 1), .008, lambda x, y, z: (x, y * (.4 + .6 * float(s1(-1, .5, z))), z), rot=.10)
    b.rbox("aileron_lame", (0, wy + .040, -2.050), (1.50, .012, .075), b.PLASTIC, b.DARK, .003, rot=.35)
    for s in (1, -1):
        b.rbox("aileron_joue", (s * .775, wy + .004, -1.925), (.022, .085, .31), b.PAINT, (1, 1, 1), .006)
        b.rbox("aileron_pied", (s * .56, deck + .100, -1.865), (.046, .235, .20), b.PAINT, (1, 1, 1), .010, lambda x, y, z: (x, y, z * (1 - .12 * y) - .30 * y))
    b.rbox("feu_stop", (0, deck + .014, -2.02), (.30, .024, .02), b.BRAKE, (.5, .02, .02), .004)

    for x, y, r in ROUNDS:  # cerclages des feux ronds
        for s in (1, -1):
            b.lathe("cerclage", [(r, .03), (r, -.010), (r + .004, -.014), (r + .012, -.010), (r + .016, .03)], (s * x, y, rear_z(b, c, x, y)), "z", b.PLASTIC, b.DARK, 40)


def rear_z(b, c, x, y):
    """Plan de la face arrière en (x, y), d'après la formule de build_cars.place."""
    t, w = c["tail"], float(b.curve(c["width"])(c["top"][0][0]))
    return c["top"][0][0] - float(b.np.interp(y, *zip(*t))) + c["bow"][1] * (x / w) ** 2.6


def paint(t, v, c):
    steel, red = (205, 208, 212), (190, 20, 28)
    for k in ("left", "right"):
        s = v[k]
        s.line([(.95, .255), (-.95, .255)], .004)
        s.line([(1.66, .50), (1.74, .575), (2.2, .585)], .004)   # pare-chocs avant
        s.line([(-1.66, .50), (-1.76, .62), (-2.25, .65)], .004)  # pare-chocs arrière
        s.poly([(1.02, .700), (1.10, .700), (1.10, .722), (1.02, .722)], (240, 130, 20), t.LAMP)
        s.text(.79, .745, "GT-R", .046, red)
        for z, y in c["handles"]:
            s.poly([(z - .09, y - .024), (z + .09, y - .024), (z + .09, y + .024), (z - .09, y + .024)], (70, 70, 74), t.PAINT)
        lamp = [(2.25, .610), (1.99, .610), (1.74, .728), (1.79, .762), (2.25, .752)]
        s.poly(t.grow(lamp, .010), t.BLACK, t.MATTE)
        s.poly(lamp, (44, 47, 52), t.LAMP)
        s.poly([(1.93, .655), (1.79, .722), (1.81, .745), (1.90, .738)], (236, 130, 28), t.LAMP)
    v["right"].line([(-1.42, .80), (-1.59, .80), (-1.59, .92), (-1.42, .92)], .0035, close=True)  # trappe à essence

    f = v["front"]
    f.line([(-.9, .585), (.9, .585)], .004)
    for m in (lambda q: q, t.mirror):
        lamp = [(.385, .630), (.47, .608), (.90, .610), (.90, .752), (.64, .735), (.395, .675)]
        f.poly(t.grow(m(lamp), .010), t.BLACK, t.MATTE)
        f.poly(m(lamp), (44, 47, 52), t.LAMP)
        sg = m([(1, 0)])[0][0]
        for x, y, r in ((.660, .672, .050), (.515, .652, .036)):
            f.disc(sg * x, y, r, (120, 126, 134), t.LAMP)
            f.disc(sg * x, y, r * .80, (20, 22, 26), t.LAMP)
            f.disc(sg * x, y, r * .62, (238, 243, 248), t.LAMP)
        f.poly(m(DUCT), t.BLACK, t.MATTE)
        f.poly(m([(.60, .455), (.76, .455), (.76, .490), (.62, .490)]), (238, 135, 25), t.LAMP)
    f.poly(MOUTH[1:3] + t.mirror(MOUTH[1:3])[::-1], t.BLACK, t.MATTE)
    g = [(.345, .618), (.335, .668)]
    f.poly(g + t.mirror(g)[::-1], t.BLACK, t.MATTE)
    for y in (.634, .652):
        f.line([(-.33, y), (.33, y)], .004, (58, 60, 64), t.LAMP)
    f.text(0, .643, "GT-R", .044, red)
    t.plate(f, 0, .512)

    r = v["rear"]
    r.line([(-.9, .65), (.9, .65)], .004)
    for x, y, q in ROUNDS:
        for s in (1, -1):
            r.disc(s * x, y, q + .006, t.BLACK, t.MATTE)
            r.disc(s * x, y, q * .97, (205, 16, 18), t.LAMP)
            r.disc(s * x, y, q * .60, (70, 6, 8), t.LAMP)
            r.disc(s * x, y, q * .50, (215, 22, 22) if x > .5 else (232, 150, 60), t.LAMP)
    for s in (1, -1):
        r.poly([(s * .56, .44), (s * .72, .44), (s * .72, .47), (s * .56, .47)], (150, 10, 10), t.LAMP)
    r.poly([(-.54, .2), (.54, .2), (.48, .37), (-.48, .37)], t.BLACK, t.MATTE)
    t.plate(r, 0, .56)
    r.text(0, .80, "SKYLINE", .042, steel)
    r.text(-.53, .915, "GT-R", .050, red)


CAR = dict(
    top=[(-2.1, .965), (-1.9, .99), (-1.3, 1.0), (.85, .950), (1.4, .903), (1.85, .842), (2.06, .790)],
    belt=[(-2.1, .950), (-1.9, .970), (-1.3, .955), (-.4, .915), (.85, .910), (1.4, .885), (1.85, .828), (2.06, .778)],
    width=[(-2.1, .82), (-1.8, .850), (-1.3, .860), (-.8, .825), (0, .805), (.75, .818), (1.3, .858), (1.8, .845), (2.06, .80)],
    bottom=[(-2.1, .30), (-1.75, .20), (-1, .165), (1, .165), (1.75, .16), (2.06, .165)],
    nose=[(.15, .09), (.20, .12), (.45, .125), (.56, .115), (.60, .104), (.74, .075), (.79, .0)],
    tail=[(.28, .02), (.36, .075), (.46, .095), (.60, .090), (.69, .045), (.90, .045), (.97, .03)],
    bow=(.15, .055), flare=.037,
    roof=[(-1.50, .94), (-1.40, .985), (-.94, 1.262), (-.68, 1.324), (-.2, 1.346), (0, 1.336), (.16, 1.290), (.84, .950), (.93, .90)],
    cabin_base=[(-1.5, .62), (-1.1, .70), (.3, .738), (.93, .70)], cabin_roof=.56,
    windows=[[(.60, .935), (.10, 1.225), (-.16, 1.275), (-.46, 1.270), (-.46, .935)],
             [(-.52, .940), (-.52, 1.265), (-.78, 1.232), (-1.07, 1.062), (-1.00, .965)]],
    windshield=[(.80, .645), (.19, .50)], rear_glass=[(-1.35, .55), (-.96, .48)],
    doors=[[(.62, .24), (.67, .90), (.10, 1.265), (-.18, 1.305), (-.49, 1.30), (-.53, .92), (-.62, .55), (-.58, .24)]],
    handles=[(-.42, .79)],
    hood=[(1.95, .60), (.85, .69)], trunk=[(-1.48, .62), (-2.02, .66)],
    scoop=False, wing=None, rally=False, details=details, paint=paint)
