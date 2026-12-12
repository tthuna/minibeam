"""Nissan Skyline GT-R (BNR32), 1989-1994."""
import numpy as np

# Feux ronds : (x, y, rayon), repris par la tôle peinte et par les verres en relief
ROUNDS = [(.625, .785, .080), (.435, .785, .068)]
# Rouge au vert > 51 et blancs < 216 : sinon le shader allume les lettres comme des feux
RED, WHITE, ORANGE, CLEAR = (205, 54, 50), (208, 210, 214), (238, 125, 20), (172, 180, 186)

HEAD = [(.350, .618), (.725, .630), (.735, .712), (.335, .692)]
CORNER = [(.738, .631), (.80, .634), (.80, .718), (.748, .713)]
SLOT = [(-.315, .628), (.315, .628), (.305, .678), (-.305, .678)]
MOUTH = [(-.48, .250), (.48, .250), (.48, .450), (-.48, .450)]


def face(c, y, x, front):
    """z de la tôle au bout de la caisse, comme place() de build_cars."""
    z, k, bow, e = (c["top"][-1][0], c["nose"], c["bow"][0], 2.4) if front else (c["top"][0][0], c["tail"], c["bow"][1], 2.6)
    w = c["width"][-1 if front else 0][1]
    d = np.interp(y, *zip(*k)) - bow * abs(x / w) ** e
    return float(z + d if front else z - d)


def details(b, c):
    roof, belt, top, width = (b.curve(c[k]) for k in ("roof", "belt", "top", "width"))
    body = b.bpy.data.objects["caisse"]
    for pts, depth in ((MOUTH, .07), (SLOT, .03)):  # ouvertures creusées : le fond garde sa peinture
        ys = [q[1] for q in pts]
        z = face(c, np.mean(ys), 0, True)
        cut = b.rbox("creux", (0, np.mean(ys), z - depth + .2), (2 * pts[2][0], max(ys) - min(ys), .4), b.PLASTIC, b.DARK, 0)
        b.apply(body, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
        b.bpy.data.objects.remove(cut)
    b.shade(body, 32)

    for s in (1, -1):
        yb, zb = float(belt(.60)) + .080, .53
        b.rbox("retro", (s * .808, yb, zb), (.17, .115, .11), b.PAINT, (1, 1, 1), .022, lambda x, y, z: (x, y * (1 - .15 * max(z, 0)), z + .25 * s * -x))
        b.rbox("retro_glace", (s * .813, yb, zb - .056), (.135, .085, .008), b.CHROME, (.7, .75, .8), 0, lambda x, y, z: (x, y, z + .25 * s * -x * 13.75))
        b.rbox("retro_pied", (s * .745, yb - .050, zb + .01), (.10, .05, .08), b.PLASTIC, b.DARK, .01)
        b.rbox("jupe", (s * .785, .185, 0), (.07, .085, 1.78), b.PAINT, (1, 1, 1), .015)
        for z, y in c["handles"]:
            b.rbox("poignee", (s * (float(width(z)) * .978 + .004), y, z), (.022, .030, .15), b.PAINT, (1, 1, 1), .008)
        b.rbox("essuie_glace", (s * .28 - .06, float(roof(.74)) + .020, .72), (.48, .010, .014), b.PLASTIC, b.DARK, 0, rot=-.5)
        for x, y, r in ROUNDS:  # verre bombé rouge dans une bague sombre
            z = face(c, y, x, False)
            b.lathe("feu_bague", [(r + .010, .02), (r + .010, -.010), (r, -.014), (r - .006, -.006)], (s * x, y, z), "z", b.PLASTIC, (.02, .02, .022), 36)
            b.lathe("feu_anneau", [(r - .005, -.004), (r * .74, -.013), (r * .50, -.013)], (s * x, y, z), "z", b.BRAKE, (.55, .015, .02), 36, 50)
            b.lathe("feu_coeur", [(r * .50, -.010), (r * .46, -.016), (0, -.020)], (s * x, y, z), "z", b.BRAKE, (.22, .005, .01), 36, 50)

    bx, bw = .73, c["width"][-1][1]
    b.rbox("lame", (0, .150, 2.04), (2 * bx, .028, .20), b.PAINT, (1, 1, 1), .007, lambda x, y, z: (x, y, z - c["bow"][0] * abs(x * bx / bw) ** 2.4 / .10))
    ex = face(c, .28, .5, False)
    b.lathe("echappement", [(.048, .20), (.062, .18), (.062, -.10), (.054, -.10), (.050, .04)], (-.50, .255, ex + .01), "z", b.CHROME, (.75, .75, .77), 36)
    b.lathe("echappement_fond", [(.052, -.06), (0, -.06)], (-.50, .255, ex + .01), "z", b.PLASTIC, (.01, .01, .012), 36)
    b.rbox("diffuseur", (0, .275, -2.07), (.84, .09, .10), b.PLASTIC, b.DARK, .01)
    b.rbox("antenne", (-.60, float(belt(-1.6)) + .16, -1.62), (.006, .34, .006), b.PLASTIC, b.DARK, 0, rot=-.12)

    deck, wy = float(top(-1.9)), float(top(-1.9)) + .135  # aileron droit, posé sur deux larges montants
    b.rbox("aileron", (0, wy, -1.93), (1.42, .036, .24), b.PAINT, (1, 1, 1), .008,
           lambda x, y, z: (x, y * (.45 + .55 * b.smooth(1, -.2, z)), z + .12 * abs(x) ** 4), rot=.05)
    for s in (1, -1):
        b.rbox("aileron_pied", (s * .675, deck + .050, -1.90), (.050, .17, .21), b.PAINT, (1, 1, 1), .012, lambda x, y, z: (x, y, z * (1.05 - .15 * y) - .12 * y))
    b.rbox("feu_stop", (0, wy + .002, -2.046), (.30, .016, .012), b.BRAKE, (.5, .02, .02), .003)


def lens(t, view, pts, rgb, rim=.010):
    """Optique cernée de noir."""
    view.poly(t.grow(pts, rim), t.BLACK, t.MATTE)
    view.poly(pts, rgb, t.LAMP)


def paint(t, v, c):
    f, r = v["front"], v["rear"]
    # Face avant
    f.poly(t.grow(SLOT, .012), t.BLACK, t.MATTE)
    for y in (.645, .661):
        f.line([(-.32, y), (.32, y)], .004, (60, 62, 66), t.LAMP)
    for m in (lambda q: q, t.mirror):
        lens(t, f, m(HEAD), CLEAR)
        sg = m([(1, 0)])[0][0]
        f.poly(m([(.555, .632), (.718, .637), (.726, .703), (.555, .694)]), (74, 80, 86), t.LAMP)  # code à lentille
        f.disc(sg * .640, .667, .031, (150, 158, 166), t.LAMP)
        f.disc(sg * .640, .667, .024, (240, 244, 248), t.LAMP)
        f.poly(m([(.365, .630), (.535, .634), (.535, .690), (.358, .682)]), (240, 244, 248), t.LAMP)  # route
        for x in (.40, .44, .48, .51):
            f.line([(sg * x, .632), (sg * x, .686)], .003, (170, 178, 186), t.LAMP)
        f.poly(m(CORNER), ORANGE, t.LAMP)
        lens(t, f, m([(.545, .444), (.737, .444), (.737, .488), (.545, .488)]), ORANGE)
        f.poly(m([(.555, .265), (.70, .275), (.70, .375), (.555, .375)]), t.BLACK, t.MATTE)  # écopes de frein
    f.poly(t.grow(MOUTH, .010), t.BLACK, t.MATTE)
    f.poly([(-.41, .270), (.41, .270), (.41, .432), (-.41, .432)], (112, 116, 120), t.LAMP)  # échangeur
    for y in np.arange(.280, .43, .016):
        f.line([(-.41, y), (.41, y)], .006, (48, 50, 54), t.LAMP)
    f.poly([(-.27, .45), (.27, .45), (.27, .578), (-.27, .578)], t.BLACK, t.MATTE)
    t.plate(f, 0, .515)
    badge(f, t, 0, .653, .042)

    # Face arrière
    lens(t, r, [(-.735, .690), (.735, .690), (.735, .880), (-.735, .880)], (24, 24, 27))
    r.poly([(-.31, .425), (.31, .425), (.31, .575), (-.31, .575)], t.BLACK, t.MATTE)
    t.plate(r, 0, .50)
    for s in (1, -1):
        lens(t, r, [(s * .52, .47), (s * .72, .47), (s * .72, .51), (s * .52, .51)], (150, 10, 10), .006)
    r.poly([(-.60, .2), (.60, .2), (.56, .325), (-.56, .325)], t.BLACK, t.MATTE)
    r.disc(0, .785, .014, (150, 152, 156), t.LAMP)
    badge(r, t, -.22, .785, .06)
    r.text(.20, .785, "SKYLINE", .036, (205, 208, 212), name="arialbd.ttf")

    # Flancs
    for k in ("left", "right"):
        s = v[k]
        s.poly([(2.0, .61), (2.2, .61), (2.2, .69), (2.0, .69)], t.BLACK, t.MATTE)  # joues de la calandre creusée
        s.line([(.95, .235), (-.95, .235)], .004)
        s.line([(1.68, .56), (1.78, .585), (2.2, .585)], .005)
        s.line([(-1.67, .60), (-1.78, .655), (-2.2, .655)], .005)
        lens(t, s, [(1.86, .636), (1.99, .632), (1.99, .718), (1.88, .718)], ORANGE)
        lens(t, s, [(1.80, .50), (1.89, .50), (1.89, .528), (1.80, .528)], ORANGE, .005)
        lens(t, s, [(-2.00, .47), (-2.10, .47), (-2.10, .51), (-2.00, .51)], (150, 10, 10), .006)
        for z, y in c["handles"]:
            s.poly([(z - .09, y - .024), (z + .09, y - .024), (z + .09, y + .024), (z - .09, y + .024)], (70, 70, 74), t.PAINT)
        badge(s, t, .82, .60, .042)
    v["right"].line([(-1.42, .76), (-1.60, .76), (-1.60, .88), (-1.42, .88)], .0035, close=True)


def badge(view, t, u, y, size):
    """GT-R : lettres claires, R rouge ; le sens de lecture dépend de la vue."""
    sg = -1 if view.kind in ("left", "rear") else 1
    view.text(u - sg * size * .42, y, "GT-", size, WHITE)
    view.text(u + sg * size * .90, y, "R", size, RED)


CAR = dict(
    top=[(-2.10, .955), (-1.95, .985), (-1.35, .995), (.85, .950), (1.5, .880), (1.92, .792), (2.04, .748)],
    belt=[(-2.10, .940), (-1.95, .965), (-1.35, .965), (0, .925), (.85, .905), (1.5, .848), (1.92, .770), (2.04, .735)],
    width=[(-2.10, .800), (-1.9, .822), (-1.3, .835), (0, .822), (1.3, .835), (1.85, .822), (2.04, .800)],
    bottom=[(-2.10, .30), (-1.75, .21), (-1, .165), (1, .165), (1.75, .155), (2.04, .155)],
    nose=[(.15, .05), (.22, .095), (.30, .115), (.53, .120), (.570, .100), (.595, .030), (.72, -.015)],
    tail=[(.28, .02), (.34, .075), (.42, .095), (.60, .095), (.64, .080), (.67, .020), (.93, .0), (.96, -.02)],
    bow=(.10, .05), flare=.042,
    roof=[(-1.44, .95), (-1.34, .995), (-.84, 1.270), (-.66, 1.322), (-.25, 1.342), (.04, 1.334), (.20, 1.295), (.86, .950), (.94, .905)],
    cabin_base=[(-1.44, .66), (-1.1, .725), (.3, .755), (.94, .72)], cabin_roof=.565,
    windows=[[(.56, .950), (.06, 1.245), (-.15, 1.275), (-.47, 1.278), (-.50, .950)],
             [(-.565, .955), (-.54, 1.272), (-.74, 1.250), (-1.03, 1.070), (-.98, .965)]],
    windshield=[(.80, .645), (.25, .49)], rear_glass=[(-1.31, .60), (-.85, .485)],
    doors=[[(.60, .24), (.62, .90), (.03, 1.275), (-.16, 1.302), (-.515, 1.305), (-.545, .90), (-.57, .60), (-.56, .24)]],
    handles=[(-.42, .785)],
    hood=[(1.90, .62), (.86, .70)], trunk=[(-1.43, .64), (-1.88, .65)],
    scoop=False, wing="gtr", rally=False, details=details, paint=paint)
