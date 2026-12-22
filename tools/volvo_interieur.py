"""Habitacle, dessous et petites pièces réalistes communs aux deux Volvo 240, dans les cotes relevées (avant tassement)."""
import math

import numpy as np

import interior as I
from car_shape import along, rounded, skin, sweep

NOIR, SOMBRE, GRIS = (.018, .018, .020), (.034, .034, .038), (.085, .085, .092)
TISSU, CIEL, METAL_GRIS = (.115, .118, .130), (.46, .455, .43), (.30, .30, .32)


# --- surfaces découpées
def peau(b, name, outer, holes, surf, mat, color, step=.03, sides=(1, -1), angle=50):
    """Surface percée. outer, holes : contours fermés du plan (u, v) ; surf(u, v) : point de l'espace, côté gauche."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    close = lambda c: np.r_[c, c[:1]]
    loops = []
    for c in (outer, *holes):  # contours resserrés
        c = close(np.asarray(c, float))
        loops.append(np.concatenate([np.linspace(p, q, max(1, math.ceil(np.hypot(*(q - p)) / (step * .7))), endpoint=False) for p, q in zip(c, c[1:]) if np.hypot(*(q - p)) > 1e-5]))

    def within(p, c):
        x, y, d = p[:, 0], p[:, 1], close(c)
        hit = np.zeros(len(p), bool)
        for (x0, y0), (x1, y1) in zip(d, d[1:]):
            if y0 != y1:
                hit ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        return hit
    solid = lambda p: within(p, loops[0]) & ~np.any([within(p, h) for h in loops[1:]] or [np.zeros(len(p), bool)], 0)
    rim = np.concatenate(loops)
    u, v = (np.arange(rim[:, k].min() + step / 2, rim[:, k].max(), step) for k in (0, 1))
    fill = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
    fill = fill[solid(fill)]
    if len(fill):
        fill = fill[np.min(np.hypot(*(fill[:, None] - rim[None]).transpose(2, 0, 1)), 1) > step * .45]
    edges, at = [], 0
    for c in loops:
        edges += [(at + i, at + (i + 1) % len(c)) for i in range(len(c))]
        at += len(c)
    pts, _, tri, *_ = delaunay_2d_cdt([Vector(p) for p in np.r_[rim, fill]], edges, [], 0, 1e-7)
    pts, tri = np.array([tuple(p) for p in pts]), np.array([t[:3] for t in tri])
    tri = tri[solid(pts[tri].mean(1))]
    place = np.array([surf(*p) for p in pts])
    verts, faces = [], []
    for s in sides:
        faces += [tuple(int(i) + len(verts) for i in t) for t in tri]
        verts += [(s * x, y - b.RIDE, z) for x, y, z in place]
    ob = b.to_object(name, verts, faces, mat)
    ob["color"] = color
    b.shade(ob, angle)
    return ob


def rainure(b, ob, path, normal, wide=.0050, deep=.009):
    """Joint creusé dans la tôle le long d'une ligne, à fond noir."""
    p = np.asarray(path, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.broadcast_to(np.asarray(normal, float), p.shape)
    w = np.cross(t, n)
    w /= np.linalg.norm(w, axis=1)[:, None]
    cut = sweep(b, "coupe", [[tuple(q) for q in (a + c * wide / 2 + m * .012, a - c * wide / 2 + m * .012, a - c * wide * .3 - m * deep, a + c * wide * .3 - m * deep)] for a, c, m in zip(p, w, n)], b.PLASTIC, NOIR)
    b.outward(cut)
    whole = ob.data.copy()
    area = lambda: sum(q.area for q in ob.data.polygons)
    before = area()
    b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
    if not .97 * before < area() < 1.05 * before:
        ob.data = whole
    b.bpy.data.objects.remove(cut)
    skin(b, "joint_fond", [np.array([p - n * .0032 + w * wide * .55, p - n * .0032 - w * wide * .55])], b.PLASTIC, (.006, .006, .007), 40, False)


def entaille(b, half, y0):
    """Ôte la tôle au-dessus de y0 à l'intérieur d'un demi-contour [(x, z)] et de son symétrique."""
    ob, ring = b.bpy.data.objects["caisse"], [*half, *((-x, z) for x, z in half[::-1])]
    cut = sweep(b, "coupe", [[(x, y, z) for x, z in ring] for y in (y0, 1.6)], b.PLASTIC, NOIR)
    b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
    b.bpy.data.objects.remove(cut)


def lettres(b, texte, taille, centre, surf, mat, color, relief=.0022, police="arialbd.ttf"):
    """Inscription en relief. surf(u, v, h) : point à l'abscisse u (vers la droite de qui lit), hauteur v, relief h."""
    cu = b.bpy.data.curves.new("texte", "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y, cu.resolution_u = texte, taille / .72, "CENTER", "CENTER", 4
    cu.font, cu.extrude = b.bpy.data.fonts.load("C:/Windows/Fonts/" + police, check_existing=True), 1.0
    ob = b.bpy.data.objects.new("texte", cu)
    b.bpy.context.scene.collection.objects.link(ob)
    b.bpy.context.view_layer.update()
    me = b.bpy.data.meshes.new_from_object(ob.evaluated_get(b.bpy.context.evaluated_depsgraph_get()))
    out = b.to_object("inscription", [tuple(np.subtract(surf(centre[0] + v.co.x, centre[1] + v.co.y, relief if v.co.z > 0 else -.002), (0, b.RIDE, 0))) for v in me.vertices],
                      [tuple(f.vertices) for f in me.polygons], mat)
    out["color"] = color
    b.shade(out, 30)
    b.bpy.data.objects.remove(ob)


def tube(b, name, points, r, mat, color, n=14, count=None, both=False, ends=True):
    """Tube rond le long d'une ligne lisse."""
    p = along(points, count or 12 * len(points))
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    u = np.cross(d[0], (0, 1, 0) if abs(d[0][1]) < .8 else (1, 0, 0))
    rings = []
    a = np.linspace(0, 2 * np.pi, n + 1)
    for q, t in zip(p, d):  # repère transporté : le tube ne vrille pas
        u = u - t * (u @ t)
        u /= np.linalg.norm(u)
        w = np.cross(t, u)
        rings.append([q + r * (math.cos(k) * u + math.sin(k) * w) for k in a])
    if ends:
        rings = [[p[0]] * (n + 1)] + rings + [[p[-1]] * (n + 1)]
    return skin(b, name, [np.array(rings)], mat, color, 50, both)


# --- habitacle
def planche(b):
    """Planche de bord droite de la 240 : casquette carrée, console haute, grande boîte à gants."""
    H = b.HABITACLE
    rings = []
    for x in np.linspace(-.705, .705, 47):
        f = .885 - .50 * x * x
        rings.append([(x, .62, f), (x, .992, f), (x, 1.000, f - .015), (x, 1.000, .515), (x, .994, .488), (x, .980, .474), (x, .955, .470), (x, .905, .478), (x, .900, .490), (x, .780, .500), (x, .700, .530), (x, .640, .580)])
    sweep(b, "planche", rings, H, SOMBRE, 35)
    # Raccord noir entre la planche et le bas du pare-brise
    bas = along([(0, 1.040, .925), (.200, 1.041, .912), (.400, 1.038, .855), (.550, 1.033, .782), (.650, 1.029, .714), (.712, 1.030, .664)], 30)
    skin(b, "raccord_auvent", [np.array([bas + [0, .008, -.010], bas + [0, .014, -.030], [(x, .999 + .028 * np.clip((x - .58) / .1, 0, 1), .885 - .50 * x * x - .010) for x in bas[:, 0]]])], H, NOIR, 40)
    coin = bas[bas[:, 0] > .54]
    skin(b, "coin_auvent", [np.array([coin + [0, .007, -.010], np.c_[coin[:, 0], np.full(len(coin), 1.018), coin[:, 2] - .070], np.c_[coin[:, 0], np.full(len(coin), 1.012), coin[:, 2] - .160]])], H, NOIR, 40)
    # Casquette du combiné : dessus, joues, lèvre basse
    lid = []
    for x in np.linspace(.150, .580, 25):
        e = max(0, abs(x - .365) - .175) / .040
        drop = .030 * e ** 2.4
        lid.append([(x, .990, .640), (x, 1.040 - drop, .610), (x, 1.056 - drop, .500), (x, 1.054 - drop, .400), (x, 1.046 - drop, .392), (x, 1.036 - drop, .398), (x, 1.034 - drop, .470), (x, .990, .480)])
    sweep(b, "casquette", lid, H, NOIR, 40)
    for x in (.158, .572):
        b.rbox("casquette_joue", (x, .975, .450), (.020, .115, .105), H, NOIR, .008)
    b.rbox("casquette_bas", (.365, .908, .440), (.430, .024, .075), H, NOIR, .008)
    combine(b)
    # Aérateurs : quatre bouches à lames
    for x, y, w in ((-.625, .945, .110), (-.070, .945, .115), (.070, .945, .115), (.640, .945, .080)):
        b.rbox("aerateur", (x, y, .474), (w, .058, .012), b.PLASTIC, NOIR, .003)
        for k in range(6):
            b.rbox("aerateur_lame", (x, y - .021 + .0084 * k, .466), (w - .012, .0022, .012), b.PLASTIC, GRIS, 0, rot=.5)
        b.rbox("aerateur_molette", (x + w / 2 - .012, y, .460), (.006, .024, .008), b.PLASTIC, GRIS, .001)
    # Console haute : autoradio, commandes de chauffage, cendrier
    b.rbox("console_haute", (0, .765, .468), (.262, .300, .090), H, NOIR, .010)
    b.rbox("autoradio", (0, .862, .420), (.182, .052, .010), b.PLASTIC, (.010, .010, .011), .002)
    b.rbox("autoradio_afficheur", (.006, .870, .4145), (.080, .016, .003), b.OPTIQUE, (.02, .05, .03), .0005)
    for k in range(6):
        b.rbox("autoradio_touche", (-.034 + .0152 * k, .849, .4145), (.0125, .008, .005), b.PLASTIC, METAL_GRIS, .001)
    for x in (-.074, .074):
        b.lathe("autoradio_bouton", [(0, -.012), (.0085, -.011), (.010, -.002), (.010, .004)], (x, .862, .414), "z", b.PLASTIC, GRIS, 20)
    for x in (-.075, 0, .075):  # molettes de chauffage
        b.lathe("chauffage", [(.030, .002), (.030, -.002), (.027, -.004), (.021, -.004), (.019, -.016), (.016, -.018), (0, -.018)], (x, .775, .423), "z", b.PLASTIC, (.028, .028, .031), 32)
        b.rbox("chauffage_repere", (x, .785, .4045), (.003, .014, .001), b.PLASTIC, (.7, .7, .7), 0)
    for k in range(5):
        b.rbox("interrupteur", (-.090 + .045 * k, .712, .421), (.036, .020, .010), b.PLASTIC, (.030, .030, .033), .002)
    b.rbox("cendrier", (0, .660, .421), (.130, .044, .010), b.PLASTIC, (.026, .026, .029), .003)
    # Boîte à gants
    b.rbox("boite_gants", (-.425, .812, .480), (.480, .150, .040), H, SOMBRE, .008)
    b.rbox("boite_gants_serrure", (-.425, .868, .458), (.090, .018, .010), b.PLASTIC, NOIR, .003)
    b.lathe("boite_gants_cle", [(0, -.006), (.007, -.005), (.008, .002)], (-.425, .868, .452), "z", b.CHROME, (.6, .6, .62), 18)
    b.rbox("genoux", (.390, .795, .485), (.400, .130, .040), H, SOMBRE, .010)
    for x in (.215, .545):
        b.rbox("commande", (x, .885, .462), (.034, .020, .020), b.PLASTIC, NOIR, .003)


def combine(b):
    """Combiné : compteur, compte-tours, jauges, sous une glace."""
    b.rbox("combine_fond", (.365, .974, .468), (.400, .110, .010), b.PLASTIC, (.006, .006, .007), 0)
    z = .4625
    blanc, orange = (.80, .80, .78), (.85, .20, .03)

    def cadran(x, y, r, ticks, a0, a1, needle):
        b.lathe("cadran", [(0, -.0005), (r, -.0005), (r, -.004), (r + .003, -.004), (r + .003, .002)], (x, y, z), "z", b.PLASTIC, (.014, .014, .016), 48)
        grids = []
        for k, a in enumerate(np.linspace(a0, a1, ticks)):
            c, s = math.cos(a), math.sin(a)
            r0, w = r * (.78 if k % 2 == 0 else .86), .0009 if k % 2 == 0 else .0005
            grids.append(np.array([[(x + c * q - s * h, y + s * q + c * h, z - .0012) for h in (-w, w)] for q in (r0, r * .94)]))
        skin(b, "graduation", grids, b.PLASTIC, blanc, 30, False)
        c, s = math.cos(needle), math.sin(needle)
        skin(b, "aiguille", [np.array([[(x + c * q - s * h, y + s * q + c * h, z - .0025) for h in (-w, w)] for q, w in ((-r * .15, .0014), (r * .84, .0005))])], b.PLASTIC, orange, 30, False)
        b.lathe("aiguille_axe", [(0, -.006), (.004, -.0055), (.005, -.001)], (x, y, z), "z", b.PLASTIC, NOIR, 16)
    # Le conducteur regarde vers l'avant : sa gauche est vers +x
    cadran(.375, .974, .046, 25, math.radians(-45), math.radians(225), math.radians(222))
    cadran(.268, .974, .040, 17, math.radians(-45), math.radians(225), math.radians(224))
    for x, y in ((.462, .994), (.462, .952), (.512, .994), (.512, .952)):
        cadran(x, y, .0165, 7, math.radians(20), math.radians(160), math.radians(100))
    for k in range(7):
        b.rbox("temoin", (.290 + .024 * k, .9235, .4615), (.013, .005, .002), b.PLASTIC, ((.30, .02, .02), (.02, .16, .04), (.35, .18, .02))[k % 3], 0)
    skin(b, "combine_glace", [np.array([[(x, y, .440 - .06 * (y - .974)) for x in (.168, .562)] for y in (.920, 1.032)])], b.VERRE, (.86, .88, .90), 30, False)


def volant(b, x=.365, y=.885, z=.262):
    """Grand volant à quatre branches et large coussin, commodos."""
    tilt = .44
    I.steering(b, x, y, z, NOIR, .192, tilt, .0140, ((.42, .040), (math.pi - .42, .040), (-.50, .040), (math.pi + .50, .040)), .060)
    b.rbox("volant_coussin", (x, y + .008, z - .018), (.170, .096, .036), b.HABITACLE, (.024, .024, .027), .014, rot=tilt)
    b.rbox("volant_filet", (x, y + .026, z - .030), (.052, .013, .004), b.CHROME, (.55, .55, .57), .001, rot=tilt)
    for s in (1, -1):
        I.rod(b, "commodo", (x + s * .03, y - .030, z + .075), (x + s * .155, y + .004, z + .058), .0065, b.PLASTIC, NOIR)
        I.rod(b, "commodo_bout", (x + s * .145, y + .001, z + .059), (x + s * .185, y + .012, z + .053), .0085, b.PLASTIC, SOMBRE)
    b.rbox("colonne_carter", (x, y - .055, z + .130), (.110, .080, .190), b.PLASTIC, NOIR, .020, rot=-.30)
    for px, w in ((.300, .055), (.375, .060), (.470, .070)):  # pédales
        I.rod(b, "pedale_tige", (px, .640, .700), (px, .455, .660), .006, b.METAL, (.12, .12, .13))
        b.rbox("pedale", (px, .440, .650), (w, .058, .014), b.RUBBER, NOIR, .004, rot=-.55)


def seuils(b, ligne):
    """Habillage noir du bas des vitres latérales, de la ceinture vers la cuve. ligne : ceinture, côté gauche."""
    p = along(ligne, 50)
    p = p[p[:, 2] < .62]
    skin(b, "seuil_vitre", [np.array([p + d for d in ([-.026, .008, 0], [-.034, .010, 0], [-.052, .006, 0], [-.070, -.030, 0], [-.076, -.090, 0])])], b.HABITACLE, NOIR, 40)


def console(b):
    """Tunnel, levier de vitesses à soufflet, frein à main, vide-poche."""
    b.rbox("tunnel", (0, .400, -.080), (.250, .190, 1.560), b.HABITACLE, (.028, .028, .031), .045)
    b.rbox("console", (0, .508, .205), (.205, .110, .520), b.PLASTIC, SOMBRE, .014)
    b.rbox("console_creux", (0, .5625, .035), (.150, .004, .140), b.PLASTIC, (.008, .008, .009), .001)
    for k in range(5):  # soufflet plissé
        r = .052 - .0085 * k
        b.lathe("soufflet", [(r, 0), (r + .003, .008), (r - .006, .017)], (0, .562 + .017 * k, .195 - .003 * k), "y", b.HABITACLE, NOIR, 28)
    I.rod(b, "levier", (0, .600, .188), (0, .735, .160), .0065, b.CHROME, (.45, .45, .47))
    cushionless = [(0, .046), (.011, .044), (.020, .034), (.022, .018), (.017, 0), (.009, -.012), (.007, -.014)]
    b.lathe("levier_pommeau", cushionless, (0, .738, .159), "y", b.PLASTIC, NOIR, 28)
    I.rod(b, "frein_main", (.142, .500, -.330), (.142, .590, -.075), .012, b.PLASTIC, NOIR, 18)
    I.rod(b, "frein_main_bouton", (.142, .588, -.080), (.142, .597, -.055), .007, b.CHROME, (.5, .5, .52))
    b.rbox("frein_main_socle", (.142, .490, -.270), (.050, .030, .200), b.HABITACLE, NOIR, .010)


def contre_porte(b, s, z0, z1, front):
    """Garniture de porte : accoudoir, tirette, manivelle, vide-poche, haut-parleur."""
    H, m, L = b.HABITACLE, (z0 + z1) / 2, z1 - z0
    b.rbox("contre_porte", (s * .706, .690, m), (.026, .590, L), H, SOMBRE, .010)
    b.rbox("contre_porte_tissu", (s * .691, .835, m), (.010, .150, L - .08), H, TISSU, .004)
    b.rbox("contre_porte_haut", (s * .722, .998, m), (.056, .040, L + .02), H, NOIR, .014)
    arm = m - .06 if front else m
    b.rbox("accoudoir", (s * .668, .715, arm), (.070, .044, .370), H, NOIR, .017)
    b.rbox("accoudoir_poignee", (s * .652, .765, arm + .125), (.026, .075, .034), H, NOIR, .010)
    b.rbox("ouvre_porte", (s * .684, .862, z1 - .150), (.012, .046, .110), b.PLASTIC, NOIR, .006)
    b.rbox("ouvre_porte_levier", (s * .677, .866, z1 - .145), (.010, .018, .080), b.CHROME, (.6, .6, .62), .004)
    b.lathe("manivelle_axe", [(0, .020), (.014, .018), (.020, .004), (.022, -.004)][::1], (s * .688, .735, z0 + .13 if front else z1 - .16), "x", b.PLASTIC, NOIR, 22)
    c = z0 + .13 if front else z1 - .16
    I.rod(b, "manivelle", (s * .672, .735, c), (s * .664, .660, c + .055), .006, b.CHROME, (.5, .5, .52))
    I.rod(b, "manivelle_bouton", (s * .664, .660, c + .055), (s * .640, .660, c + .055), .011, b.PLASTIC, NOIR, 18)
    if front:
        b.rbox("vide_poche", (s * .672, .500, m - .02), (.050, .150, L - .16), H, (.026, .026, .029), .014)
        for r in (.066, .052, .038, .024):  # grille de haut-parleur
            a = np.linspace(0, 2 * np.pi, 41)
            tube(b, "haut_parleur", [(s * .691, .600 + r * math.sin(t), z1 - .105 + r * math.cos(t)) for t in a], .0032, b.PLASTIC, NOIR, 6, 48, ends=False)


def ceinture(b, s, x, z, haut, bas=.440):
    """Sangle le long du montant, enrouleur, renvoi et boucle entre les sièges."""
    p = along([(x - .088, haut, z), (x - .020, 1.000, z - .01), (x - .012, .800, z - .02), (x - .015, bas, z - .05)], 24)
    skin(b, "sangle", [np.array([[(s * q[0], q[1], q[2] + d) for d in (-.023, .023)] for q in p])], b.HABITACLE, (.030, .030, .034), 60, False)
    b.rbox("sangle_renvoi", (s * (x - .082), haut + .004, z), (.018, .034, .062), b.PLASTIC, NOIR, .006)
    b.rbox("sangle_boucle", (s * (x - .018), .80, z - .02), (.008, .056, .052), b.CHROME, (.55, .55, .57), .003)


def banquette(b, xs=(.285, -.285), appuis=True):
    """Banquette arrière en deux places marquées, accoudoir central replié."""
    for x in xs:
        I.cushion(b, "banquette_assise", [((x, .500, -1.120), (1, 0), .272, .085, .012), ((x, .520, -.930), (1, 0), .274, .090, .022), ((x, .540, -.740), (.96, .28), .268, .075, .010)], TISSU)
        out = (math.sin(.36), math.cos(.36))
        I.cushion(b, "banquette_dossier", [((x, .560 + .47 * t, -1.140 - .175 * t), out, .270 * w, h, k) for t, w, h, k in ((0, 1, .060, .012), (.4, 1, .068, .028), (.8, .98, .062, .018), (1, .94, .048, .006))], TISSU)
        if appuis:
            y, z = 1.075, -1.330
            I.cushion(b, "appuie_tete", [((x, y + t, z - .3 * t), out, w, h, .004) for t, w, h in ((0, .120, .034), (.055, .135, .042), (.115, .118, .034))], TISSU)
            for q in (.05, -.05):
                I.rod(b, "tige", (x + q, .990, -1.300), (x + q, y + .02, z), .006, b.CHROME, (.45, .45, .47))
    I.cushion(b, "accoudoir_central", [((0, .640 + .36 * t, -1.120 - .150 * t), (.34, .94), .098, h, 0) for t, h in ((0, .034), (.5, .040), (1, .032))], SOMBRE)


def pavillon(b, y_mir=1.372):
    """Rétroviseur intérieur, pare-soleil, plafonnier, poignées de maintien."""
    b.rbox("retro_int", (0, y_mir, .440), (.250, .062, .026), b.PLASTIC, NOIR, .010, rot=.12)
    b.rbox("retro_int_glace", (0, y_mir - .0015, .4265), (.236, .050, .002), b.CHROME, (.62, .66, .70), .0005, rot=.12)
    I.rod(b, "retro_int_pied", (0, y_mir + .012, .452), (0, 1.440, .462), .008, b.PLASTIC, NOIR)
    for s in (1, -1):
        b.rbox("pare_soleil", (s * .285, 1.424, .262), (.370, .015, .130), b.HABITACLE, CIEL, .007, rot=-.10)
        I.rod(b, "pare_soleil_axe", (s * .455, 1.430, .322), (s * .110, 1.432, .326), .0045, b.PLASTIC, CIEL)
        for z in (-.56,) if s > 0 else (.02, -.56):
            tube(b, "poignee_maintien", [(s * .548, 1.418, z + .100), (s * .522, 1.392, z + .080), (s * .518, 1.386, z), (s * .522, 1.392, z - .080), (s * .548, 1.418, z - .100)], .0085, b.HABITACLE, (.16, .16, .155), 10)
    b.rbox("plafonnier", (0, 1.458, .110), (.120, .016, .070), b.PLASTIC, (.62, .61, .58), .005)
    b.rbox("plafonnier_verre", (0, 1.449, .110), (.090, .006, .044), b.OPTIQUE, (.80, .79, .74), .002)


def cuve(b, arriere):
    """Creuse la caisse sous les vitres. arriere : niveaux propres à la carrosserie."""
    avant = [(0, .890), (.200, .872), (.400, .815), (.560, .728), (.660, .650), (.716, .560), (.716, -.860), (0, -.860)]
    I.tub(b, [(avant, .318), ([(0, -.840), (.575, -.840), (.575, -1.300), (0, -1.300)], .420), *arriere], (.036, .036, .040))


def habitacle(b, arriere):
    """Tout l'intérieur, une fois les pièces extérieures posées."""
    cuve(b, arriere)
    planche(b)
    volant(b)
    console(b)
    for s in (1, -1):
        I.seat(b, s * .368, .500, -.350, SOMBRE, TISSU, .40, .250, .600, .040)
        contre_porte(b, s, -.150, .565, True)
        contre_porte(b, s, -.845, -.235, False)
        b.rbox("pied_milieu", (s * .710, .690, -.193), (.030, .640, .080), b.HABITACLE, NOIR, .010)
        ceinture(b, s, .690, -.193, 1.290)
        I.rod(b, "boucle_tige", (s * .110, .420, -.370), (s * .118, .560, -.330), .009, b.PLASTIC, NOIR)
        b.rbox("boucle", (s * .119, .580, -.324), (.022, .060, .034), b.PLASTIC, NOIR, .006)
        b.rbox("boucle_bouton", (s * .119, .611, -.324), (.014, .004, .022), b.PLASTIC, (.55, .02, .02), .001)
        b.rbox("tapis", (s * .400, .326, .260), (.420, .010, .520), b.RUBBER, NOIR, .003)
        b.rbox("tapis", (s * .400, .326, -.640), (.420, .010, .330), b.RUBBER, NOIR, .003)
    banquette(b)
    pavillon(b)


# --- dessous
def dessous(b, caisse, z_fin, sortie):
    """Plancher nervuré, longerons, mécanique, trains et échappement. sortie : fin de la ligne (points), jusqu'au silencieux arrière."""
    N, P = (.028, .028, .030), b.PLASTIC
    zs = np.r_[np.linspace(2.00, 1.72, 6), np.linspace(1.70, .90, 21), np.linspace(.88, -.90, 40), np.linspace(-.92, -1.70, 21), np.linspace(-1.72, z_fin, 10)]
    rows = []
    for z in zs:
        p = caisse.net(-z)
        well = abs(abs(z) - 1.3) < .41
        w = .592 if well else p[0][0]
        y = p[0][1] - .004
        x = np.linspace(0, w, 25)
        rib = .005 * ((np.cos(x * 60) > .55) & (abs(z) < .85))
        rows.append(np.stack([x, y - rib, np.full(25, z)], 1))
    skin(b, "plancher", [np.array(rows)], P, N, 30)
    low = lambda z: float(caisse.net(-z)[0][1])
    for s in (1, -1):
        for z0, z1, x in ((1.80, .92, .385), (.90, -.86, .470), (-.88, -1.95, .430)):
            q = np.linspace(z0, z1, 12)
            sweep(b, "longeron", [[(s * (x + d), low(z) - h, z) for d, h in ((-.038, -.01), (-.034, .040), (.034, .040), (.038, -.01))] for z in q], P, (.042, .042, .045), 40)
        b.rbox("cric", (s * .700, low(.5) - .014, .55), (.050, .030, .070), P, N, .006)
        b.rbox("cric", (s * .700, low(-.5) - .014, -.60), (.050, .030, .070), P, N, .006)
        # Train avant : triangle, barre, rotule, jambe de force
        tube(b, "triangle", [(s * .300, .262, 1.360), (s * .440, .238, 1.330), (s * .572, .215, 1.300)], .019, b.METAL, (.090, .090, .096), 12)
        tube(b, "triangle", [(s * .320, .262, 1.000), (s * .450, .238, 1.120), (s * .568, .216, 1.280)], .016, b.METAL, (.090, .090, .096), 12)
        b.lathe("rotule", [(0, -.024), (.016, -.021), (.019, 0), (.014, .020), (0, .022)], (s * .574, .222, 1.300), "y", b.METAL, (.10, .10, .11), 20)
        tube(b, "direction", [(s * .110, .285, 1.175), (s * .350, .272, 1.180), (s * .582, .262, 1.195)], .0095, b.METAL, (.16, .16, .17), 10)
        # Pont arrière rigide : bras tirés, ressort, amortisseur
        tube(b, "bras", [(s * .455, .290, -.700), (s * .480, .268, -1.000), (s * .500, .280, -1.300)], .022, b.METAL, (.085, .085, .090), 12)
        ressort(b, s * .440, .310, .430, -1.150, .048)
        tube(b, "amortisseur", [(s * .520, .250, -1.430), (s * .470, .460, -1.520)], .021, b.METAL, (.09, .075, .02), 14)
        b.lathe("disque_ar", [(.05, s * .02), (.125, s * .02), (.125, s * -.004), (.05, s * -.004)], (s * .565, .330, -1.300), "x", b.METAL, (.20, .20, .21), 32)
    tube(b, "stabilisateur", [(-.560, .238, 1.215), (-.500, .245, 1.530), (-.400, .250, 1.600), (.400, .250, 1.600), (.500, .245, 1.530), (.560, .238, 1.215)], .011, b.METAL, (.07, .07, .075), 10, 70)
    tube(b, "pont", [(-.575, .316, -1.300), (.575, .316, -1.300)], .038, b.METAL, (.085, .085, .090), 18, 6)
    b.lathe("pont_nez", [(0, -.105), (.060, -.100), (.105, -.070), (.118, 0), (.100, .070), (.058, .125), (.040, .190), (0, .195)], (0, .310, -1.300), "z", b.METAL, (.060, .060, .065), 28)
    rounded(b, "traverse", 1, [(x, .268, 1.330, .036 * k, .070 * k) for x, k in ((-.400, .5), (-.380, 1), (.380, 1), (.400, .5))], .5, P, (.026, .026, .029))
    # Moteur et boîte
    b.rbox("carter", (.010, .262, 1.420), (.250, .110, .400), b.METAL, (.085, .085, .090), .030, lambda x, y, z: (x * (.86 + .14 * y), y * (1 if y > 0 else (.62 if z < -.1 else 1)), z))
    b.lathe("carter_bouchon", [(0, -.010), (.012, -.010), (.013, .004)], (.060, .206, 1.500), "y", b.METAL, (.25, .25, .26), 6)
    b.rbox("cloche", (0, .305, 1.080), (.330, .150, .200), b.METAL, (.150, .150, .158), .040)
    b.rbox("boite", (0, .300, .760), (.200, .130, .500), b.METAL, (.150, .150, .158), .040, lambda x, y, z: (x * (.80 + .20 * z), y, z))
    b.rbox("traverse_boite", (0, .262, .560), (.720, .030, .070), P, (.030, .030, .033), .008)
    tube(b, "arbre", [(0, .290, .520), (0, .286, -.280), (0, .300, -1.110)], .031, b.METAL, (.070, .070, .075), 18, 12)
    b.lathe("palier", [(.034, -.030), (.062, -.022), (.062, .022), (.034, .030)], (0, .286, -.300), "z", b.RUBBER, (.03, .03, .032), 24)
    # Échappement : descente, deux silencieux, passage au-dessus du pont
    rouille, alu = (.150, .125, .105), (.34, .335, .33)
    tube(b, "echappement_ligne", [(.175, .330, 1.320), (.185, .262, 1.150), (.180, .240, .850), (.180, .236, .300)], .024, b.METAL, rouille, 14, 40)
    rounded(b, "silencieux", 1, [(.180 + d, .242, -.020, .058 * k, .270 * k2) for d, k, k2 in ((-.110, .25, .85), (-.098, .75, .97), (-.060, 1, 1), (.060, 1, 1), (.098, .75, .97), (.110, .25, .85))], .75, b.METAL, alu)
    tube(b, "echappement_ligne", [(.180, .240, -.270), (.180, .240, -.700), (.205, .250, -1.000), (.250, .246, -1.320), *sortie], .022, b.METAL, rouille, 14, 60)


def ressort(b, x, y0, y1, z, r, tours=4):
    """Ressort hélicoïdal vertical."""
    t = np.linspace(0, 1, 26 * tours)
    a = 2 * np.pi * tours * t
    tube(b, "ressort", np.stack([x + r * np.cos(a), y0 + (y1 - y0) * t, z + r * np.sin(a)], 1), .0065, b.METAL, (.045, .045, .050), 8, 30 * tours)
