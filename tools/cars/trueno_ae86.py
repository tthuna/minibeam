"""Toyota Sprinter Trueno AE86 GT-APEX, livrée panda, phares escamotables ouverts."""

INK, TRIM, LENS = (16, 16, 18), (48, 48, 52), (205, 208, 212)
LINE = .575  # hauteur de séparation des deux teintes, au ras des pare-chocs
BOXES = .50, 1.83  # phares : x, z


def details(b, c):
    roof, belt, top, width = (b.curve(c[k]) for k in ("roof", "belt", "top", "width"))
    black = dict(mat=b.PLASTIC, color=b.DARK)
    px, pz = BOXES
    y = float(top(pz))
    for s in (1, -1):
        # bloc de phare : couvercle en coin, charnière à l'arrière, capot enfoncé d'autant
        rake = lambda x, y, z: (x, -1 + (y + 1) * (.62 + .38 * z), z)
        b.rbox("phare_bloc", (s * px, y + .050, pz), (.30, .175, .27), b.PAINT, (1, 1, 1), .010, rake)
        b.rbox("phare_cadre", (s * px, y + .062, pz + .135), (.275, .125, .014), bevel=.004, **black)
        b.rbox("phare_cuve", (s * px, y + .066, pz + .142), (.235, .096, .012), b.CHROME, (.8, .82, .85), .004)
        b.rbox("phare_verre", (s * px, y + .066, pz + .147), (.205, .074, .012), b.GLOW, (1, .97, .86), .004)

        yb, zb = float(belt(.50)) + .075, .50
        b.rbox("retro", (s * .855, yb, zb), (.165, .105, .085), bevel=.018, taper=lambda x, y, z: (x, y * (1 - .15 * max(z, 0)), z), **black)
        b.rbox("retro_glace", (s * .855, yb, zb - .043), (.14, .080, .006), b.CHROME, (.7, .75, .8), 0)
        b.rbox("retro_pied", (s * .755, yb - .035, zb), (.12, .035, .06), bevel=.008, **black)
        b.rbox("jupe", (s * .775, .205, 0), (.08, .11, 1.86), bevel=.012, **black)
        for z, h in c["handles"]:
            b.rbox("poignee", (s * (float(width(z)) * .972 + .004), h, z), (.020, .034, .15), bevel=.006, **black)
        b.rbox("essuie_glace", (s * .28 - .08, float(roof(.76)) + .020, .76), (.50, .010, .014), bevel=0, rot=-.5, **black)
    b.lathe("echappement", [(.020, .10), (.030, .10), (.030, -.12), (.026, -.12), (.024, .08), (0, .08)], (.46, .245, -2.12), "z", b.CHROME, (.72, .72, .74), 24)
    b.rbox("lame", (0, .135, 2.06), (1.42, .035, .20), bevel=.008, taper=lambda x, y, z: (x, y, z - .7 * abs(x) ** 2.5), **black)
    b.rbox("antenne", (.70, float(belt(.95)) + .20, .90), (.006, .42, .006), bevel=0, rot=-.45, **black)
    deck = float(top(-2.0))
    b.rbox("becquet", (0, deck + .004, -2.03), (1.34, .052, .13), bevel=.010,
           taper=lambda x, y, z: (x, y + .5 * b.smooth(.8, -1, z), z + .45 * abs(x) ** 3), **black)
    b.rbox("feu_stop", (0, deck + .012, -2.097), (.26, .018, .012), b.BRAKE, (.5, .02, .02), .003)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def lamp(v, pts, rgb):
    """Optique avec joint sombre, sinon le filtrage laisse un liseré clair."""
    v.line(pts, .008, (30, 30, 34), close=True)
    v.poly(pts, rgb, 64)


def under(t, v, c):
    """Bas de caisse noir, filet de séparation et pare-chocs mats."""
    for k in ("left", "right"):
        s = v[k]
        s.poly(rect(-2.25, 0, 2.25, LINE), INK, t.PAINT)
        for a in (1, -1):
            s.poly(rect(a * 1.76, 0, a * 2.25, LINE), TRIM, t.MATTE)
        s.line([(-1.76, LINE - .012), (1.76, LINE - .012)], .022, TRIM, t.LAMP)
    for k in ("front", "rear"):
        v[k].poly(rect(-.9, 0, .9, LINE), TRIM, t.MATTE)


def paint(t, v, c):
    f, r, top = v["front"], v["rear"], v["top"]
    amber, red, white = (240, 125, 18), (170, 10, 12), (226, 228, 230)

    # --- avant : calandre fine, clignotants dans son prolongement
    f.poly(rect(-.80, .585, .80, .672), t.BLACK, t.MATTE)
    for y in (.603, .620, .637, .654):
        f.line([(-.42, y), (.42, y)], .005, (54, 55, 60), t.LAMP)
    f.text(0, .629, "TRUENO", .046, LENS)
    for a in (1, -1):
        lamp(f, rect(a * .455, .594, a * .85, .664), amber)
        for x in t.np.arange(.49, .80, .035):
            f.line([(a * x, .597), (a * x, .661)], .003, (205, 95, 10), t.LAMP)
    f.line([(-.8, .50), (.8, .50)], .006, (12, 12, 13), t.MATTE)  # rainure du pare-chocs
    f.poly(rect(-.60, .205, .60, .325), (8, 8, 9), t.MATTE)
    for y in (.235, .265, .295):
        f.line([(-.58, y), (.58, y)], .007, (62, 62, 66), t.MATTE)
    t.plate(f, 0, .415)

    # --- arrière : bandeau sombre continu, feux à trois couleurs
    r.poly(rect(-.80, .645, .80, .805), t.BLACK, t.MATTE)
    r.poly(rect(-.36, .655, .36, .795), (27, 27, 30), t.LAMP)
    for a in (1, -1):
        for x0, x1, rgb in ((.37, .455, white), (.465, .585, amber), (.595, .85, red)):
            lamp(r, rect(a * x0, .658, a * x1, .792), rgb)
            for y in (.692, .725, .758):
                r.line([(a * x0, y), (a * x1, y)], .003, tuple(int(q * .72) for q in rgb), t.LAMP)
    t.plate(r, 0, .725)
    r.text(.55, .855, "TRUENO", .042, (45, 45, 50))
    r.text(-.58, .855, "AE86", .042, (45, 45, 50))
    r.line([(-.8, .50), (.8, .50)], .006, (12, 12, 13), t.MATTE)
    r.poly(rect(-.9, 0, .9, .30), INK, t.MATTE)  # jupe arrière en retrait

    # --- flancs
    for k in ("left", "right"):
        s = v[k]
        for a in (1, -1):
            s.line([(a * 1.76, .16), (a * 1.76, LINE)], .004, (8, 8, 9), t.MATTE)
            s.line([(a * 1.76, .50), (a * 2.25, .50)], .006, (12, 12, 13), t.MATTE)
        lamp(s, rect(1.90, .594, 2.25, .664), amber)
        lamp(s, rect(-2.25, .658, -1.93, .792), red)
        s.line([(1.88, LINE), (1.88, .735)], .004)
        s.text(-.15, .40, "TRUENO", .055, LENS)
    v["left"].line(rect(-1.62, .64, -1.46, .78), .0035, close=True)  # trappe à essence

    # --- dessus : fentes des phares, dessus de pare-chocs noirs suivant le bombé
    px, pz = BOXES
    for a in (1, -1):
        top.line(rect(pz - .145, a * px - .165, pz + .16, a * px + .165), .006, (34, 34, 38), close=True)
    # bas de pare-chocs en pente : leur normale les envoie sur cette vue, au ras de l'arrondi d'aile
    for e in (1, -1):
        for a in (1, -1):
            top.poly([(e * 1.66, a * .772), (e * 1.85, a * .755), (e * 2.06, a * .735), (e * 2.25, a * .735), (e * 2.25, a * .9), (e * 1.66, a * .9)], TRIM, t.MATTE)
            top.poly(rect(e * .88, a * .778, e * .97, a * .9), TRIM, t.MATTE)
    xs = t.np.linspace(-.9, .9, 25)
    for z, bow in ((2.095, c["bow"][0]), (-2.155, c["bow"][1])):
        s = 1 if z > 0 else -1
        edge = [(z - s * bow * abs(x / .8) ** 2.4, x) for x in xs]
        top.poly(edge + [(s * 2.25, .9), (s * 2.25, -.9)], TRIM, t.MATTE)


CAR = dict(
    top=[(-2.1, .935), (-1.9, .950), (-1.3, .955), (.90, .905), (1.5, .835), (2.06, .735)],
    belt=[(-2.1, .925), (-1.9, .935), (-1.3, .935), (0, .910), (.90, .890), (1.5, .820), (2.06, .722)],
    width=[(-2.1, .79), (-1.85, .812), (-1.2, .825), (0, .812), (1.3, .825), (1.85, .812), (2.06, .79)],
    bottom=[(-2.1, .125), (-1.55, .125), (-1.2, .155), (1.2, .155), (1.55, .125), (2.06, .125)],
    nose=[(.15, .05), (.30, .09), (.36, .13), (.55, .13), (.575, .06), (.67, .045), (.74, 0)],
    tail=[(.12, -.02), (.34, .09), (.55, .10), (.575, .05), (.80, .03), (.95, 0)],
    bow=(.085, .055), flare=.030,
    roof=[(-1.96, .92), (-1.86, .955), (-.70, 1.335), (-.2, 1.342), (.10, 1.335), (.86, .92), (.93, .87)],
    cabin_base=[(-1.96, .62), (-1.1, .72), (.3, .745), (.93, .72)], cabin_roof=.565,
    windows=[[(.60, .940), (.04, 1.245), (-.41, 1.265), (-.41, .940)],
             [(-.46, .940), (-.46, 1.268), (-.72, 1.255), (-1.06, 1.135), (-1.36, .955)]],
    windshield=[(.80, .645), (.19, .495)], rear_glass=[(-1.72, .555), (-.90, .485)],
    doors=[[(.60, .22), (.64, .88), (.03, 1.285), (-.40, 1.300), (-.435, 1.29), (-.435, .22)]],
    handles=[(-.33, .80)],
    hood=[(2.0, .74), (.86, .70)], trunk=[(-.84, .525), (-1.90, .63)],
    scoop=False, wing="lip", rally=False,
    details=details, paint=paint, under=under)
