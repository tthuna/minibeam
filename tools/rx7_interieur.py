"""Pièces communes aux deux Mazda RX-7 : relevé de la tôle, joints creusés, optiques en relief, vitrages, habitacle, dessous.
Repère des modules de tools/cars : x gauche, y au-dessus du sol, z vers l'avant."""
import math

import numpy as np

import interior as I
from car_shape import along, lift, pchip, skin, sweep

NOIR, GRIS = (.014, .014, .016), (.05, .05, .054)
TEINTE = (.02, .03, .03)
AMBRE, ROUGE = (.85, .28, .02), (.55, .01, .01)
smooth = lambda a, b, q: (lambda k: k * k * (3 - 2 * k))(np.clip((q - a) / (b - a), 0, 1))


# --- relevé de la tôle avant les découpes
class Tole:
    """Copie de la caisse lisse : donne le point et la normale de la tôle vue d'un côté, et rend ses reflets à la caisse découpée."""

    def __init__(self, b, *names):
        from mathutils.bvhtree import BVHTree
        self.b, verts, faces, self.normals = b, [], [], []
        for name in names or ("caisse",):
            me = b.bpy.data.objects[name].data
            me.calc_loop_triangles()
            base, corner = len(verts), me.corner_normals
            verts += [v.co.copy() for v in me.vertices]
            for t in me.loop_triangles:
                faces.append(tuple(base + v for v in t.vertices))
                self.normals.append([corner[l].vector.copy() for l in t.loops])
        self.verts, self.faces, self.tree = verts, faces, BVHTree.FromPolygons(verts, faces)

    def normal(self, at, index):
        """Normale lissée au point `at` d'un triangle."""
        from mathutils.geometry import barycentric_transform
        n = barycentric_transform(at, *(self.verts[v] for v in self.faces[index]), *self.normals[index])
        return n.normalized()

    def at(self, view, u, v, s=1):
        """view : cote (z, y), dessus (z, x), face ou dos (x, y) ; s : côté gauche (1) ou droit (-1)."""
        o, d = {"cote": ((s * 1.3, v, u), (-s, 0, 0)), "dessus": ((s * v, 1.6, u), (0, -1, 0)),
                "face": ((s * u, v, 3.), (0, 0, -1)), "dos": ((s * u, v, -3.), (0, 0, 1))}[view]
        hit, _, index, _ = self.tree.ray_cast(self.b.to_bl(np.subtract(o, (0, self.b.RIDE, 0))), self.b.to_bl(d))
        if hit is None:
            raise ValueError(f"pas de tôle : {view} {u:.3f} {v:.3f}")
        n = self.normal(hit, index)
        return np.array(self.b.from_bl(hit)) + (0, self.b.RIDE, 0), np.array(self.b.from_bl(n))

    def polish(self, ob):
        """Rend à la caisse découpée les normales de la tôle d'origine : pas de facette autour des ouvertures."""
        me, near = ob.data, {}
        for v in me.vertices:
            hit, n, index, dist = self.tree.find_nearest(v.co)
            if dist < 3e-4:
                near[v.index] = n, self.normal(hit, index)
        old = [n.vector.copy() for n in me.corner_normals]
        for p in me.polygons:
            for l in p.loop_indices:
                k = near.get(me.loops[l].vertex_index)
                if k and p.normal.dot(k[0]) > .90:
                    old[l] = k[1]
        me.normals_split_custom_set(old)


def carve(b, ob, cut, what=""):
    """Retire `cut` de la caisse et vérifie que la découpe exacte n'a pas échoué."""
    volume = lambda o: sum(q.area * q.normal.dot(q.center) for q in o.data.polygons)
    whole, before, home = ob.data.copy(), volume(ob), cut.location.copy()
    b.outward(cut)
    for nudge in (0, .0007, -.0011):
        cut.location = [c + nudge for c in home]
        b.bpy.context.view_layer.update()
        b.apply(ob, dict(type="BOOLEAN", object=cut, operation="DIFFERENCE", solver="EXACT"))
        if .4 * before < volume(ob) < before:
            break
        ob.data = whole.copy()
    else:
        raise RuntimeError("découpe impossible : " + what)
    b.bpy.data.objects.remove(cut)


def drum(b, ob, x0, x1, y, z, r):
    """Creuse un cylindre couché, des deux côtés."""
    for s in (1, -1):
        b.bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=r, depth=x1 - x0, location=b.to_bl((s * (x0 + x1) / 2, y - b.RIDE, z)), rotation=(0, np.pi / 2, 0))
        carve(b, ob, b.bpy.context.object, "passage de roue")


# --- tracés et joints
def dense(pts, step=.012, soft=True, close=False):
    """Tracé (u, v) rééchantillonné : courbe lissée, ou segments droits aux coins gardés."""
    pts = [tuple(p) for p in pts]
    if close:
        pts = pts + pts[:1]
    if soft:
        long = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
        out = [(u, v) for u, v, _ in along([(u, v, 0) for u, v in pts], max(3, int(long / step) + 1))]
    else:
        out = [pts[0]]
        for p, q in zip(pts, pts[1:]):
            n = max(1, round(math.dist(p, q) / step))
            out += [(p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n) for k in range(1, n + 1)]
    return out[:-1] if close else out


def rail(points, normals, shape, close=False):
    """Bande tendue le long d'un tracé posé sur la tôle ; shape : (écart en travers, hauteur). Rend sommets et faces d'un volume fermé."""
    p, n = np.array(points), np.array(normals)
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0) if close else np.gradient(p, axis=0)
    side = np.cross(t, n)
    side /= np.linalg.norm(side, axis=1)[:, None] + 1e-12
    k, m = len(shape), len(p)
    verts = [tuple(p[i] + side[i] * a + n[i] * h) for i in range(m) for a, h in shape]
    faces = [(i * k + j, i * k + (j + 1) % k, (i + 1) % m * k + (j + 1) % k, (i + 1) % m * k + j) for i in range(m if close else m - 1) for j in range(k)]
    if not close:
        faces += [tuple(range(k)), tuple(range(len(verts) - k, len(verts)))]
    return verts, faces


def merge(b, name, parts, mat, color, angle=40):
    """Un seul objet pour plusieurs volumes (sommets, faces)."""
    verts, faces = [], []
    for v, f in parts:
        base = len(verts)
        verts += [(x, y - b.RIDE, z) for x, y, z in v]
        faces += [tuple(base + i for i in q) for q in f]
    ob = b.to_object(name, verts, faces, mat)
    ob["color"] = color
    b.shade(ob, angle)
    return ob


def joints(b, tole, lines, w=.0036, d=.0065, dark=True, cut=True):
    """Creuse des joints en V dans la caisse et en noircit le fond. lines : (vue, tracé, lissé, fermé, côtés) ; vue None : points (vue, u, v)."""
    blades, strips = [], []
    for view, pts, soft, close, sides in lines:
        for s in sides:
            p, n = zip(*(tole.at(*q, s) for q in (pts if view is None else [(view, u, v) for u, v in dense(pts, .012, soft, close)])))
            blades.append(rail(p, n, [(-w * .80, .0035), (w * .80, .0035), (w * .12, -d), (-w * .12, -d)], close))
            low = (-.0008, -.0022) if cut else (.0004, -.0010)
            strips.append(rail(p, n, [(-w * .52, low[0]), (w * .52, low[0]), (w * .40, low[1]), (-w * .40, low[1])], close))
    if cut:
        carve(b, b.bpy.data.objects["caisse"], merge(b, "lame", blades, b.PLASTIC, NOIR), "joints")
    if dark:
        merge(b, "joint", strips, b.PLASTIC, NOIR)


# --- surfaces découpées suivant un contour
def inside(p, poly):
    """Points à l'intérieur d'un polygone."""
    p, q = np.asarray(p, float), np.asarray(poly, float)
    r, hit = np.roll(q, -1, 0), np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(q, r):
        if y0 != y1:
            hit ^= ((y0 > p[:, 1]) != (y1 > p[:, 1])) & (p[:, 0] < (x1 - x0) * (p[:, 1] - y0) / (y1 - y0) + x0)
    return hit


def fill(outline, holes=(), step=.010, slim=1.0):
    """Maille l'intérieur d'un contour, trous exceptés : (points 2D, triangles). slim : pas en v rapporté au pas en u."""
    from mathutils.geometry import delaunay_2d_cdt
    loops = [np.asarray(q, float) for q in (outline, *holes)]
    verts, edges = [], []
    for q in loops:
        base = len(verts)
        verts += [tuple(p) for p in q]
        edges += [(base + i, base + (i + 1) % len(q)) for i in range(len(q))]
    lo, hi = loops[0].min(0), loops[0].max(0)
    g = np.stack(np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step * slim / 2, hi[1], step * slim)), -1).reshape(-1, 2)
    keep = inside(g, loops[0])
    for q in loops[1:]:
        keep &= ~inside(g, q)
    rim = np.array(verts)
    keep &= (np.hypot((g[:, None, 0] - rim[None, :, 0]), (g[:, None, 1] - rim[None, :, 1]) / slim).min(1) > .5 * step) if len(g) else True
    pts, _, tris, *_ = delaunay_2d_cdt(verts + [tuple(p) for p in g[keep]], edges, [], 0, 1e-6)
    pts = np.array([tuple(p) for p in pts])
    mid = np.array([pts[list(t)].mean(0) for t in tris])
    ok = inside(mid, loops[0])
    for q in loops[1:]:
        ok &= ~inside(mid, q)
    return pts, [tuple(t) for t, k in zip(tris, ok) if k]


def sheet(b, name, mesh, place, mat, color=(1, 1, 1), sides=(1, -1), angle=60, exact=True, e=1.5e-3):
    """Peau posée par place(u, v) -> point ; exact : normales tirées de la surface elle-même, sans facette."""
    pts, tris = mesh
    p = np.array([place(u, v) for u, v in pts])
    parts = [([(s * x, y, z) for x, y, z in p], tris) for s in sides]
    ob = merge(b, name, parts, mat, color, angle)
    if exact:
        du = np.array([np.subtract(place(u + e, v), place(u - e, v)) for u, v in pts])
        dv = np.array([np.subtract(place(u, v + e), place(u, v - e)) for u, v in pts])
        n = np.cross(du, dv)
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        out = [b.to_bl((s * x, y, z)) for s in sides for x, y, z in n]
        me = ob.data
        if len(me.vertices) == len(out):
            v0 = me.polygons[0]
            flip = 1 if v0.normal.dot(out[v0.vertices[0]]) > 0 else -1
            half = len(p)
            sign = [flip] * half
            for q in me.polygons:  # chaque côté a son propre sens
                if q.vertices[0] >= half:
                    sign += [1 if q.normal.dot(out[q.vertices[0]]) > 0 else -1] * half
                    break
            me.normals_split_custom_set_from_vertices([tuple(k * c for c in v) for k, v in zip(sign, out)])
    return ob


class Boitier:
    """Optique creusée dans la tôle : contour (u, v) vu d'un côté, fond en retrait de deep (nombre ou fonction)."""

    def __init__(self, b, tole, view, outline, deep, sides=(1, -1), step=.010, soft=None, normal=False):
        self.b, self.tole, self.view, self.sides, self.along = b, tole, view, sides, normal  # normal : retrait perpendiculaire à la tôle
        self.outline = dense(outline, soft or step, True if soft else False, True) if soft != 0 else list(outline)
        self.deep = deep if callable(deep) else (lambda u, v: deep)
        self.axis = {"cote": 0, "dessus": 1, "face": 2, "dos": 2}[view]
        self.out = -1 if view == "dos" else 1
        self.mesh = fill(self.outline, step=step)

    def at(self, u, v, h=0., s=1):
        """Point à h mètres devant la tôle (vers l'extérieur, le long de l'axe de vue)."""
        p, n = self.tole.at(self.view, u, v, 1)
        return (p + n * h if self.along else p + np.eye(3)[self.axis] * self.out * h) * (s, 1, 1)

    def carve(self, ob):
        """Perce la caisse jusqu'au fond."""
        pts, tris = self.mesh
        for s in self.sides:
            front = [self.at(u, v, .04, s) for u, v in pts]
            back = [self.at(u, v, -self.deep(u, v), s) for u, v in pts]
            m = len(pts)
            rim = self.rim()
            faces = [t for t in tris] + [tuple(m + i for i in t[::-1]) for t in tris] + [(i, j, m + j, m + i) for i, j in rim]
            carve(self.b, ob, merge(self.b, "creux", [(front + back, faces)], self.b.PLASTIC, NOIR), "optique")

    def rim(self):
        """Arêtes du bord de la maille."""
        seen = {}
        for t in self.mesh[1]:
            for i, j in zip(t, t[1:] + t[:1]):
                seen[frozenset((i, j))] = None if frozenset((i, j)) in seen else (i, j)
        return [e for e in seen.values() if e]

    def walls(self, mat, color, h=-.0008):
        """Parois du boîtier, de la tôle au fond."""
        pts, parts, rim = self.mesh[0], [], self.rim()
        turn = np.zeros((len(pts), 2))  # parois rentrées d'un millimètre, pour ne pas se confondre avec la coupe
        for i, j in rim:
            d = pts[j] - pts[i]
            turn[[i, j]] += np.array([-d[1], d[0]]) / np.linalg.norm(d)
        a, c = (pts[k] - pts[self.mesh[1][0][0]] for k in self.mesh[1][0][1:])
        pts = pts + turn / (np.linalg.norm(turn, axis=1)[:, None] + 1e-9) * .0010 * np.sign(a[0] * c[1] - a[1] * c[0])
        for s in self.sides:
            v, f = [], []
            for i, j in rim:
                base = len(v)
                k = [(h - .0002) + (-self.deep(*pts[q]) - h) * t for q, t in ((i, 0), (j, 0), (j, 1), (i, 1))]
                v += [tuple(self.at(*pts[q], d, s)) for q, d in zip((i, j, j, i), k)]
                f.append((base, base + 1, base + 2, base + 3))
            parts.append((v, f))
        merge(self.b, "optique_paroi", parts, mat, color)

    def floor(self, mat, color, relief=None, step=None, outline=None, lift_=.0006, name="optique_fond", exact=False, slim=1.):
        """Fond du boîtier ; relief(u, v) : hauteur ajoutée (stries, facettes)."""
        mesh = fill(outline or self.outline, step=step, slim=slim) if step or outline else self.mesh
        add = relief or (lambda u, v: 0.)
        return sheet(self.b, name, mesh, lambda u, v: self.at(u, v, lift_ - self.deep(u, v) + add(u, v)), mat, color, self.sides, 25 if relief else 50, exact)

    def lens(self, color=(.9, .92, .95), h=-.0010, mat=None, outline=None, relief=None, step=.012, name="optique_glace"):
        """Glace transparente qui ferme le boîtier."""
        mesh = fill(outline or self.outline, step=step)
        add = relief or (lambda u, v: 0.)
        sheet(self.b, name, mesh, lambda u, v: self.at(u, v, h + add(u, v)), mat or self.b.VERRE, color, self.sides, 50, relief is None and self.view != "cote")

    def block(self, outline, mat, color, low, high, relief=None, step=.006, name="optique_bloc", holes=()):
        """Bloc de plastique posé dans le boîtier : dessus en relief et flancs."""
        mesh = fill(outline, holes, step)
        add = relief or (lambda u, v: 0.)
        sheet(self.b, name, mesh, lambda u, v: self.at(u, v, high + add(u, v)), mat, color, self.sides, 25, False)
        parts = []
        for s in self.sides:
            top, foot = ([tuple(self.at(u, v, h, s)) for u, v in outline] for h in (high, low))
            n = len(outline)
            parts.append((top + foot, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]))
        merge(self.b, name, parts, mat, color)


def turned(b, name, c, w, profile, mat, color, n=40, sides=(1, -1), angle=35):
    """Pièce de révolution d'axe w quelconque ; profile : (rayon, hauteur le long de w)."""
    parts = []
    for s in sides:
        c_, w_ = np.multiply(c, (s, 1, 1)), np.multiply(w, (s, 1, 1)).astype(float)
        w_ /= np.linalg.norm(w_)
        u = np.cross(w_, (0, 1, 0) if abs(w_[1]) < .8 else (1, 0, 0))
        u /= np.linalg.norm(u)
        v = np.cross(w_, u)
        ring = [[tuple(c_ + r * (math.cos(a) * u + math.sin(a) * v) + h * w_) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)] for r, h in profile]
        k = len(ring)
        parts.append(([p for r in ring for p in r], [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(k - 1) for j in range(n)]))
    return merge(b, name, parts, mat, color, angle)


def boxes(b, name, items, mat, color):
    """Petits pavés dans un seul objet : (centre, u, v, w, demi-tailles)."""
    parts = []
    for c, u, v, w, (hu, hv, hw) in items:
        c, u, v, w = (np.asarray(q, float) for q in (c, u, v, w))
        p = [tuple(c + u * hu * i + v * hv * j + w * hw * k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        parts.append((p, [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]))
    return merge(b, name, parts, mat, color)


def letters(b, text, size, place, mat, color, deep=.003, font="arialbd.ttf", slant=0., space=1.):
    """Inscription en relief : place(u, v, h) -> point, u vers la droite du lecteur, h vers lui."""
    bpy = b.bpy
    cu = bpy.data.curves.new("texte", "FONT")
    cu.body, cu.size, cu.extrude, cu.shear, cu.space_character = text, size, deep / 2, slant, space
    cu.align_x, cu.align_y, cu.resolution_u = "CENTER", "CENTER", 4
    cu.font = bpy.data.fonts.load("C:/Windows/Fonts/" + font, check_existing=True)
    tmp = bpy.data.objects.new("texte", cu)
    bpy.context.scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    verts, faces = [tuple(place(v.co.x, v.co.y, v.co.z + deep / 2)) for v in me.vertices], [tuple(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(tmp)
    return merge(b, "inscription", [(verts, faces)], mat, color, 30)


def tube(b, name, pts, r, mat, color, n=12, steps=None):
    """Tuyau de rayon r (nombre ou un par point) le long d'une ligne lissée."""
    p = along(pts, steps or max(6, 6 * len(pts)))
    rr = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(np.atleast_1d(r))), np.atleast_1d(r)) if np.ndim(r) else np.full(len(p), r)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    u = np.cross(t[0], (1, 0, 0) if abs(t[0][0]) < .8 else (0, 1, 0))
    rings = []
    for q, d, k in zip(p, t, rr):  # repère transporté le long du tuyau, sans torsion
        u = u - d * u.dot(d)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        rings.append([tuple(q + k * (math.cos(a) * u + math.sin(a) * v)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)])
    return sweep(b, name, rings, mat, color, 50)


def strap(b, name, pts, across, w, mat, color, h=.0015):
    """Sangle plate le long d'une ligne ; across : sens de la largeur."""
    p, a = along(pts, 8 * len(pts)), np.asarray(across, float) / np.linalg.norm(across)
    t = np.gradient(p, axis=0)
    n = np.cross(t, a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    return sweep(b, name, [[tuple(q + a * i * w / 2 + m * j * h) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for q, m in zip(p, n)], mat, color, 40)


# --- vitrages
def glazing(b, grid, pane, inner, both=True, deep=.018):
    """Pare-brise ou lunette : sérigraphie noire au bord, verre teinté, tranche vers l'habitacle. grid, pane : même taille."""
    rim = I.frame(lift(grid, .0006), lift(pane, .0006))
    skin(b, "vitre_bord", rim, b.OPTIQUE, NOIR, 50, both)
    skin(b, "vitres", [pane], b.VITRE, TEINTE, 60, both)
    low = lift(pane, -deep)
    skin(b, "vitre_tranche", [np.stack([p, q]) for p, q in ((pane[0], low[0]), (pane[-1], low[-1]), (pane[:, -1], low[:, -1]))], b.HABITACLE, inner, 50, both)
    return I.frame(grid, pane)


# --- habitacle
def cuve(b, ob, tole, levels, thick=.004):
    """Creuse l'habitacle et le coffre. levels : (demi-contour [(x, z)] de l'avant vers l'arrière, hauteur du fond, couleur du fond, couleur des parois)."""
    rings = [np.array([*half, *((-x, z) for x, z in half[::-1] if x > 0)], float) for half, *_ in levels]
    for ring, (_, floor, *_) in zip(rings, levels):
        n = len(ring)
        verts = [(x, y, z) for y in (floor, 1.7) for x, z in ring]
        carve(b, ob, merge(b, "coupe", [(verts, [tuple(range(n)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)])], b.PLASTIC, NOIR), "habitacle")
    for i, (ring, (_, floor, carpet, wall)) in enumerate(zip(rings, levels)):
        deeper = [r for r, l in zip(rings, levels) if l[1] < floor]
        sheet(b, "moquette", fill(ring, deeper, .06), lambda x, z: (x, floor + thick, z), b.HABITACLE, carpet, (1,), exact=False)
        line = np.array(dense(ring, .03, False, True))
        d = np.roll(line, -1, 0) - np.roll(line, 1, 0)
        out = np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
        out *= -1 if inside([line[3] + out[3] * .01], ring)[0] else 1
        near = [min([l[1] for r, l in zip(rings, levels) if inside([q], r)[0]], default=None) for q in line + out * .010]
        high = []
        for (x, z), h in zip(line + out * .012, near):
            try:
                high.append(h + thick + .001 if h is not None else tole.at("dessus", z, x)[0][1] + .002)
            except ValueError:
                high.append(floor)
        verts, faces = [], []
        for (x, z), (u, w), h, step in zip(line, out, high, near):
            lap = .024 if step is None else .004  # bord retourné sur la tôle ou sur le plancher voisin
            verts += [(x - u * thick, floor + thick + max(h - floor - thick, 0) * t, z - w * thick) for t in np.linspace(0, 1, 5)] + [(x + u * lap, h, z + w * lap)]
        n = len(line)
        for k in range(n):
            q = (k + 1) % n
            if high[k] > floor + .01 and high[q] > floor + .01:
                faces += [(k * 6 + j, q * 6 + j, q * 6 + j + 1, k * 6 + j + 1) for j in range(5)]
        merge(b, "garniture", [(verts, faces)], b.HABITACLE, wall)


def jonc(b, lines, color, r=.014, center=(0, .80, -.4)):
    """Baguettes qui ferment les angles entre ciel, montants et flancs, juste à l'intérieur des arêtes de l'habitacle."""
    for line in lines:
        p = along(line, 40)
        d = np.array(center) * (1, 1, 0) + p * (0, 0, 1) - p
        d /= np.linalg.norm(d, axis=1)[:, None]
        for s in (1, -1):
            tube(b, "jonc", (p + d * (r + .006)) * (s, 1, 1), r, b.HABITACLE, color, 8, 40)


def auvent(b, line, color, deep=.10):
    """Bande noire au pied du pare-brise, jusqu'à la planche de bord."""
    p = along(line, 40)
    skin(b, "auvent", [np.stack([p + [0, .001, -.006], p * [1 - .3 * deep, 1, 1] + [0, .004, -deep]])], b.HABITACLE, color)


def plaque(b, place, wide=.330, tall=.100, size=.050):
    """Plaque du jeu en relief : fond blanc, bandes bleues et lettres ; place(u, v, h) comme pour letters."""
    def slab_(x0, x1, h0, h1, rgb):
        xs = np.linspace(x0, x1, max(2, int((x1 - x0) / .02)))
        sweep(b, "plaque", [[tuple(place(x, y, h)) for y, h in ((-tall / 2, h0), (tall / 2, h0), (tall / 2, h1), (-tall / 2, h1))] for x in xs], b.OPTIQUE, rgb, 40)
    slab_(-wide / 2, wide / 2, 0, .004, (.84, .84, .81))
    for k in (1, -1):
        slab_(*sorted((k * (wide / 2 + .0003), k * (wide / 2 - .022))), .001, .0048, (.01, .045, .35))
    letters(b, "MB-058-FR", size, lambda u, v, h: place(u, v, h + .0035), b.PLASTIC, (.012, .012, .012), .0022)


def side_panel(b, outer, windows, x_at, liner, rim=.0012, gap=.018):
    """Flanc vitré : tôle percée, entourage noir, verre et garniture. outer : contour (z, y) ; windows : (bord noir, bord du verre) ;
    x_at(z, y) : demi-largeur du flanc."""
    at = lambda h: (lambda z, y: (x_at(z, y) + h, y, z))
    holes, panes = [w[0] for w in windows], [w[1] for w in windows]
    ob = sheet(b, "habitacle_flanc", fill(outer, holes, .016), at(0.), b.BODY, e=.015)
    ob["tex"] = b.CARTEX
    sheet(b, "garniture_flanc", fill(outer, panes, .03), at(-gap), b.HABITACLE, liner)
    for hole, pane in windows:
        sheet(b, "vitre_bord", fill(hole, [pane], .012), at(rim), b.OPTIQUE, NOIR)
        sheet(b, "vitres", fill(pane, step=.03), at(rim), b.VITRE, TEINTE)
        for loop, h0, h1 in ((pane, rim, -gap), (hole, rim, -.004)):
            m = len(loop)
            edge = [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)]
            merge(b, "vitre_tranche", [([(s * (x_at(z, y) + h), y, z) for h in (h0, h1) for z, y in loop], edge) for s in (1, -1)], b.HABITACLE, NOIR)


def shrink(loop, d):
    """Contour fermé rentré de d mètres."""
    p = np.asarray(loop, float)
    a, c = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    n = lambda t: np.c_[-t[:, 1], t[:, 0]] / (np.linalg.norm(t, axis=1)[:, None] + 1e-12)
    m = n(a) + n(c)
    m /= np.maximum((m * n(a)).sum(1), .35)[:, None]
    area = (p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)).sum()
    return [tuple(q) for q in p + m * d * (1 if area > 0 else -1)]


def clip(loop, z, above=True):
    """Part d'un contour (z, y) d'un côté de la ligne z."""
    keep, out = (lambda q: (q[0] >= z) == above), []
    for p, q in zip(loop, loop[1:] + loop[:1]):
        if keep(p):
            out.append(p)
        if keep(p) != keep(q):
            t = (z - p[0]) / (q[0] - p[0])
            out.append((z, p[1] + (q[1] - p[1]) * t))
    return out


def round_poly(pts, r, n=6):
    """Polygone aux coins arrondis de rayon r (nombre ou un par coin)."""
    p, out = np.asarray(pts, float), []
    rr = np.broadcast_to(r, len(p))
    for i, q in enumerate(p):
        a, c = p[i - 1] - q, p[(i + 1) % len(p)] - q
        la, lc = np.linalg.norm(a), np.linalg.norm(c)
        k = min(rr[i], .48 * la, .48 * lc)
        e, f = q + a / la * k, q + c / lc * k
        out += [tuple((1 - t) ** 2 * e + 2 * t * (1 - t) * q + t * t * f) for t in np.linspace(0, 1, n)] if k > 1e-4 else [tuple(q)]
    return out


def door_card(b, x, z0, z1, low, high, color, insert, metal=(.5, .5, .52), rest=.60):
    """Contre-porte moulée : accoudoir, médaillon, vide-poches, poignée, commande et haut-parleur."""
    span = z1 - z0

    def depth(z, y):
        t = (z - z0) / span
        arm = .048 * smooth(.02, .16, t) * (1 - smooth(.62, .86, t)) * smooth(rest - .085, rest - .010, y) * (1 - smooth(rest, rest + .012, y))
        pocket = .030 * smooth(.40, .50, t) * (1 - smooth(.90, .97, t)) * smooth(low + .02, low + .04, y) * (1 - smooth(low + .15, low + .165, y))
        return .010 + arm + pocket + .010 * smooth(high - .05, high, y)
    outline = round_poly([(z0, low), (z1, low), (z1, high), (z0, high)], .02)
    sheet(b, "contre_porte", fill(outline, step=.023, slim=.6), lambda z, y: (x - depth(z, y), y, z), b.HABITACLE, color, angle=50, exact=False)
    q = round_poly([(z0 + .12 * span, rest + .035), (z0 + .74 * span, rest + .035), (z0 + .80 * span, high - .075), (z0 + .10 * span, high - .075)], .03)
    sheet(b, "contre_porte_tissu", fill(q, step=.02), lambda z, y: (x - depth(z, y) - .006, y, z), b.HABITACLE, insert, exact=False)
    merge(b, "contre_porte_bord", [([(s * (x - depth(z, y) - h), y, z) for h in (.006, -.002) for z, y in q], [(i, (i + 1) % len(q), len(q) + (i + 1) % len(q), len(q) + i) for i in range(len(q))]) for s in (1, -1)], b.HABITACLE, insert)
    for s in (1, -1):
        h = z0 + .70 * span
        b.rbox("poignee_int_fond", (s * (x - .014), rest + .085, h + .10), (.006, .050, .115), b.PLASTIC, (.02, .02, .022), .004)
        b.rbox("poignee_int", (s * (x - .020), rest + .088, h + .095), (.008, .022, .080), b.CHROME, metal, .004)
        tube(b, "tirage", [(s * (x - .012), rest + .015, h - .02), (s * (x - .050), rest + .028, h - .06), (s * (x - .052), rest + .030, h - .15), (s * (x - .012), rest + .018, h - .20)], .010, b.HABITACLE, color)
        for k in range(2):
            b.rbox("leve_vitre", (s * (x - .036), rest + .004, h - .10 - .05 * k), (.022, .010, .030), b.PLASTIC, (.03, .03, .032), .003, rot=.12)
        c = (s * (x - .012), low + .105, z1 - .115)
        turned(b, "haut_parleur", c, (-s, 0, 0), [(.082, 0), (.080, .008), (.072, .010), (.070, .004), (.03, .001), (.0004, .004)], b.PLASTIC, (.022, .022, .024), 40, (1,))
        turned(b, "haut_parleur_grille", c, (-s, 0, 0), [(r + d, h_) for r in np.linspace(.066, .012, 7) for d, h_ in ((.003, .006), (0, .0085), (-.003, .006))], b.PLASTIC, (.032, .032, .034), 30, (1,))
def shaped(b, name, keys, mat, color, n=60, angle=42):
    """Volume tendu en travers de la voiture : keys : (x, [(y, z)...]) aux contours de même taille."""
    x = [k for k, _ in keys]
    f = pchip(x, np.array([p for _, p in keys], float))
    return sweep(b, name, [[(q, y, z) for y, z in f(q)] for q in np.linspace(x[0], x[-1], n)], mat, color, angle)


def slab(b, name, keys, mat, color, n=40, power=.35, angle=45):
    """Volume arrondi le long de z : (z, milieu x, milieu y, demi-largeur, demi-hauteur)."""
    f = pchip(-np.array([k[0] for k in keys]), np.array(keys, float))
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False) + np.pi / 28
    ring = [(np.sign(np.cos(q)) * abs(np.cos(q)) ** power, np.sign(np.sin(q)) * abs(np.sin(q)) ** power) for q in a]
    return sweep(b, name, [[(x + w * i, y + h * j, z) for i, j in ring] for z, x, y, w, h in f(np.linspace(-keys[0][0], -keys[-1][0], n))], mat, color, angle)


def dial(b, c, r, tilt, ticks=11, angle=.4, red=None, ring=(.55, .55, .57)):
    """Cadran tourné vers le conducteur : cuvette, jonc, graduations, aiguille et moyeu."""
    u, v = np.array([-1., 0, 0]), np.array([0, math.cos(tilt), math.sin(tilt)])
    w = np.array([0, math.sin(tilt), -math.cos(tilt)])
    c = np.array(c, float)
    turned(b, "cadran", c, w, [(r, .004), (r * .97, 0), (.0005, 0)], b.PLASTIC, (.012, .012, .013), 32, (1,))
    turned(b, "cadran_jonc", c, w, [(r * 1.00, .002), (r * 1.02, .007), (r * 1.07, .006), (r * 1.09, 0)], b.CHROME, ring, 40, (1,))
    marks, hot = [], []
    for k in range(ticks):
        a = math.radians(225 - 270 * k / (ticks - 1))
        d, e = math.cos(a) * u + math.sin(a) * v, -math.sin(a) * u + math.cos(a) * v
        big = k % 2 == 0
        (hot if red is not None and k >= red else marks).append((c + d * r * (.84 if big else .88) + w * .0012, d, e, w, (r * (.09 if big else .05), r * .022, .0004)))
        if big:
            marks.append((c + d * r * .62 + w * .0012, u, v, w, (r * .05, r * .055, .0004)))
    boxes(b, "graduations", marks, b.OPTIQUE, (.80, .80, .78))
    if hot:
        boxes(b, "zone_rouge", hot, b.OPTIQUE, (.75, .05, .03))
    a = math.radians(225 - 270 * angle)
    d, e = math.cos(a) * u + math.sin(a) * v, -math.sin(a) * u + math.cos(a) * v
    boxes(b, "aiguille", [(c + d * r * .34 + w * .004, d, e, w, (r * .46, r * .018, .0008))], b.OPTIQUE, (.85, .16, .02))
    turned(b, "aiguille_moyeu", c, w, [(r * .12, .002), (r * .11, .0065), (.0004, .007)], b.PLASTIC, NOIR, 20, (1,))


def vent(b, c, half, tilt, mat_color, blades=5):
    """Aérateur : cadre, fond noir et lamelles, face au conducteur."""
    u, v = np.array([-1., 0, 0]), np.array([0, math.cos(tilt), math.sin(tilt)])
    w, c = np.array([0, math.sin(tilt), -math.cos(tilt)]), np.array(c, float)
    hu, hv = half
    boxes(b, "aerateur_fond", [(c - w * .003, u, v, w, (hu, hv, .004))], b.PLASTIC, (.006, .006, .007))
    e = .0045
    boxes(b, "aerateur", [(c + v * k * hv + w * .004, u, v, w, (hu + e, e, .007)) for k in (1, -1)] + [(c + u * k * hu + w * .004, u, v, w, (e, hv + e, .007)) for k in (1, -1)], b.HABITACLE, mat_color)
    slope = v * .8 + w * .6
    boxes(b, "aerateur_lame", [(c + v * hv * (2 * (k + 1) / (blades + 1) - 1) + w * .003, u, slope, np.cross(u, slope), (hu, .006, .0008)) for k in range(blades)]
          + [(c + u * hu * k + w * .001, u, v, w, (.001, hv, .003)) for k in (-.4, 0, .4)], b.PLASTIC, (.03, .03, .032))


def knobs(b, items, w, mat, color, rings=True):
    """Boutons ronds : (centre, rayon)."""
    for c, r in items:
        turned(b, "bouton", c, w, [(r, 0), (r * .92, .011), (r * .80, .013), (.0004, .0132)], mat, color, 24, (1,))


def shifter(b, z, y, color, x=0., knob=(.02, .02, .022), gaiter=.055):
    """Levier de vitesses : soufflet plissé, tige et pommeau."""
    prof = [(gaiter * (1 - .72 * t) * (1 + .07 * math.cos(t * 22)), .075 * t) for t in np.linspace(0, 1, 22)]
    turned(b, "soufflet", (x, y, z), (0, 1, 0), prof, b.HABITACLE, color, 28, (1,), 60)
    turned(b, "soufflet_cadre", (x, y, z), (0, 1, 0), [(gaiter * 1.02, -.004), (gaiter * 1.12, .006), (gaiter * 1.25, .005), (gaiter * 1.30, -.004)], b.PLASTIC, (.03, .03, .032), 36, (1,))
    I.rod(b, "levier", (x, y + .06, z), (x, y + .135, z - .014), .006, b.CHROME, (.5, .5, .52))
    ball = [(.024 * math.sin(a) * (1 + .10 * math.sin(a / 2)) + .0003, -.028 * math.cos(a)) for a in np.linspace(.35, np.pi, 14)]
    turned(b, "pommeau", (x, y + .155, z - .018), (0, 1, -.15), ball, b.HABITACLE, knob, 28, (1,), 60)
    turned(b, "pommeau_grille", (x, y + .155, z - .018), (0, 1, -.15), [(.013, .0252), (.013, .0285), (.0004, .0288)], b.CHROME, (.45, .45, .47), 24, (1,))


def handbrake(b, x, y, z, color):
    """Frein à main couché le long du tunnel."""
    slab(b, "frein_soufflet", [(z + .07, x, y + .005, .020, .012), (z + .03, x, y + .022, .022, .022), (z - .03, x, y + .012, .024, .018), (z - .06, x, y - .002, .022, .010)], b.HABITACLE, color, 16)
    tube(b, "frein_levier", [(x, y + .022, z + .03), (x, y + .050, z + .11), (x, y + .066, z + .17)], [.012, .013, .014], b.HABITACLE, color)
    tube(b, "frein_poignee", [(x, y + .058, z + .14), (x, y + .078, z + .215), (x, y + .086, z + .245)], [.0155, .017, .0155], b.HABITACLE, (.03, .03, .032))
    turned(b, "frein_bouton", (x, y + .086, z + .245), (0, .25, 1), [(.008, 0), (.008, .010), (.0004, .012)], b.CHROME, (.5, .5, .52), 16, (1,))


def room_mirror(b, y, z, foot, color=(.02, .02, .022)):
    """Rétroviseur intérieur pendu au pare-brise ; foot : point de collage."""
    b.rbox("retro_int", (0, y, z), (.235, .062, .026), b.HABITACLE, color, .011, rot=-.12)
    b.rbox("retro_int_glace", (0, y - .001, z - .0145), (.215, .048, .003), b.CHROME, (.62, .66, .70), .001, rot=-.12)
    tube(b, "retro_int_tige", [(0, y, z + .010), (0, y + .030, z + .024), foot], .006, b.PLASTIC, color)
    turned(b, "retro_int_platine", foot, (0, .6, .8), [(.018, -.006), (.018, .002), (.0004, .004)], b.PLASTIC, color, 24, (1,))


def visors(b, x, y, z, color, rot=.16, half=.145):
    """Pare-soleil rabattus contre le ciel, avec leur tige et leur miroir."""
    for s in (1, -1):
        b.rbox("pare_soleil", (s * x, y, z), (2 * half, .014, .135), b.HABITACLE, color, .006, rot=rot)
        I.rod(b, "pare_soleil_tige", (s * (x - half + .01), y + .004, z + .060), (s * (x + half + .02), y + .010, z + .056), .0045, b.PLASTIC, (.05, .05, .052))


def belts(b, top, low, seat, color=(.022, .022, .024)):
    """Ceintures au repos : renvoi haut, brin tombant, sangle du bas et boucle près du tunnel."""
    for s in (1, -1):
        x, y, z = top
        turned(b, "ceinture_renvoi", (s * x, y, z), (-s, 0, 0), [(.022, 0), (.021, .010), (.0004, .012)], b.PLASTIC, (.03, .03, .032), 24, (1,))
        b.rbox("ceinture_boucle_haute", (s * (x - .014), y - .012, z), (.008, .012, .064), b.PLASTIC, (.04, .04, .042), .003)
        strap(b, "ceinture", [(s * (x - .012), y - .012, z), (s * (x - .008), (y + low[1]) / 2, z + .02), (s * low[0], low[1], low[2])], (0, 0, 1), .046, b.HABITACLE, color)
        b.rbox("ceinture_languette", (s * (x - .013), y - .24, z + .012), (.006, .050, .056), b.CHROME, (.55, .55, .57), .002)
        sx, sy, sz = seat
        I.rod(b, "ceinture_tige", (s * sx, sy - .10, sz), (s * (sx + .006), sy, sz + .01), .008, b.PLASTIC, (.03, .03, .032))
        b.rbox("ceinture_boucle", (s * (sx + .008), sy + .030, sz + .014), (.020, .062, .036), b.PLASTIC, (.03, .03, .032), .005, rot=.15)
        b.rbox("ceinture_bouton", (s * (sx + .008), sy + .058, sz + .017), (.014, .010, .024), b.OPTIQUE, (.60, .04, .03), .002, rot=.15)


def pedals(b, x, z=.50, floor=.27):
    """Pédalier et repose-pied."""
    for dx, w in ((.085, .055), (0, .055), (-.085, .040)):
        b.rbox("pedale", (x + dx, floor + .125, z), (w, .055 if w > .05 else .13, .012), b.RUBBER, (.03, .03, .032), .003, rot=.45)
        I.rod(b, "pedale_bras", (x + dx, floor + .14, z + .010), (x + dx, floor + .34, z + .08), .007, b.METAL, (.16, .16, .17))
    b.rbox("repose_pied", (x + .20, floor + .09, z + .02), (.070, .16, .018), b.RUBBER, (.03, .03, .032), .004, rot=.5)


def wheel(b, x, y, z, color=(.020, .020, .022), radius=.183, tilt=.42, mark=None):
    """Volant à trois branches avec sa colonne et ses deux commodos."""
    I.steering(b, x, y, z, color, radius, tilt, .0155, ((.10, .040), (math.pi - .10, .040), (-math.pi / 2, .034)), .070)
    w = np.array([0, math.sin(tilt), -math.cos(tilt)])
    c, u = np.array([x, y, z]), np.array([-1., 0, 0])
    v = np.array([0, math.cos(tilt), math.sin(tilt)])
    b.rbox("colonne_carter", c - w * .115 - v * .010, (.105, .095, .13), b.HABITACLE, color, .020, rot=-tilt)
    for k in (1, -1):
        tube(b, "commodo", [c - w * .095 + u * k * .045, c - w * .088 + u * k * .11 + v * .008, c - w * .080 + u * k * .165 + v * .014], [.006, .007, .009], b.PLASTIC, (.025, .025, .027))
    if mark:
        letters(b, mark, .017, lambda i, j, h: c + u * i + v * (j + .004) + w * (.0125 + h), b.CHROME, (.55, .55, .57), .002)


def wiper(b, on, pivot, elbow, p, q, r=.005):
    """Essuie-glace complet : axe, bras à ressort, palonnier et balai posé sur la vitre. on(x, z) : hauteur du verre."""
    at = lambda x, z, h: np.array([x, on(x, z) + h, z])
    base = at(*pivot, .010)
    turned(b, "essuie_axe", base - (0, .012, 0), (0, 1, .25), [(.013, 0), (.013, .016), (.009, .021), (.0004, .022)], b.PLASTIC, (.020, .020, .022), 20, (1,))
    mid = (np.array(p) + q) / 2
    tube(b, "essuie_bras", [base + (0, .010, 0), at(*elbow, .026), at(*mid, .020)], [.0075, .0062, .0042], b.PLASTIC, (.020, .020, .022), 10, 14)
    line = [np.array(p) + (np.subtract(q, p)) * t for t in np.linspace(0, 1, 15)]
    blade = [at(x, z, .0035) for x, z in line]
    d = blade[-1] - blade[0]
    d /= np.linalg.norm(d)
    side = np.cross(d, (0, 1, 0))
    side /= np.linalg.norm(side)
    ring = lambda w0, w1, h0, h1: [[tuple(e + side * a + (0, h, 0)) for a, h in ((-w0, h0), (w0, h0), (w1, h1), (-w1, h1))] for e in blade]
    sweep(b, "essuie_lame", ring(.0008, .003, -.004, .003), b.RUBBER, (.015, .015, .016))
    sweep(b, "essuie_monture", ring(.0032, .0024, .003, .0062), b.PLASTIC, (.020, .020, .022))
    yoke = [at(*(np.array(p) + np.subtract(q, p) * t), h) for t, h in ((.22, .010), (.36, .015), (.5, .018), (.64, .015), (.78, .010))]
    tube(b, "essuie_palonnier", yoke, [.0030, .0042, .0052, .0042, .0030], b.PLASTIC, (.020, .020, .022), 8, 14)


# --- dessous et passages de roue
def wells(b, ob, front=.42, rear=.46, low=((.150, .205), (.205, .290))):
    """Agrandit les passages vers l'intérieur et vers le haut, puis pose les pare-boue noirs. low : bas de caisse devant et derrière chaque roue."""
    for z, x0, (y1, y0) in ((1.3, front, low[0]), (-1.3, rear, low[1])):
        drum(b, ob, x0, .77, .33, z, .40)
        a = np.linspace(-.50, np.pi + .50, 60)
        arc = np.array([[(x, .33 + .397 * math.sin(q), z + .397 * math.cos(q)) for q in a] for x in np.linspace(x0 + .003, .772, 8)])
        arc[..., 1] += .0022 * (np.arange(8) % 2)[:, None]  # nervures du pare-boue
        disc = np.array([[(x0 + .003, .33 + r * math.sin(q), z + r * math.cos(q)) for q in np.linspace(0, 2 * np.pi, 49)] for r in (.001, .13, .26, .398)])
        for g in (arc, disc):
            g[..., 1] = np.maximum(g[..., 1], y0 + (y1 - y0) * smooth(z - .35, z + .35, g[..., 2]))
        skin(b, "pare_boue", [arc, disc], b.PLASTIC, (.018, .018, .020), 35)


def spring(b, name, p, q, r, wire, turns, color):
    """Ressort hélicoïdal entre deux points."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = (q - p) / np.linalg.norm(q - p)
    u = np.cross(d, (0, 0, 1))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    a = np.linspace(0, 2 * np.pi * turns, int(turns * 18))
    line = np.array([p + (q - p) * t + r * (math.cos(k) * u + math.sin(k) * v) for t, k in zip(np.linspace(0, 1, len(a)), a)])
    rings = []
    for c, t in zip(line, np.gradient(line, axis=0)):
        t /= np.linalg.norm(t)
        m = np.cross(t, d)
        m /= np.linalg.norm(m)
        k = np.cross(t, m)
        rings.append([tuple(c + wire * (math.cos(e) * m + math.sin(e) * k)) for e in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    sweep(b, name, rings, b.METAL, color, 60)


def suspension(b, spring_color=(.34, .05, .04)):
    """Doubles triangles, combinés ressort-amortisseur, porte-moyeux, biellettes et transmissions."""
    steel, alloy = (.10, .10, .11), (.34, .34, .36)
    for z, arm, top in ((1.3, .425, .665), (-1.3, .465, .600)):
        for s in (1, -1):
            ball = np.array([s * .588, .225, z])
            for dz in (.15, -.15):  # triangle inférieur
                tube(b, "bras", [(s * arm, .235, z + dz), (s * (arm + .07), .230, z + dz * .80), ball], [.017, .015, .013], b.METAL, alloy)
                turned(b, "silentbloc", (s * (arm + .004), .235, z + dz), (0, 0, 1), [(.0004, -.026), (.024, -.026), (.024, .026), (.0004, .026)], b.RUBBER, (.02, .02, .022), 20, (1,))
                tube(b, "bras_haut", [(s * arm, .465, z + dz * .62), (s * .584, .450, z)], [.012, .010], b.METAL, alloy)
            sweep(b, "porte_moyeu", [[(s * (.575 + i * .012), y, z + k * w) for i, k in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for y, w in ((.215, .018), (.29, .040), (.36, .044), (.43, .026), (.462, .014))], b.METAL, steel)
            turned(b, "moyeu", (s * .570, .33, z), (s, 0, 0), [(.0004, -.02), (.050, -.02), (.052, .020), (.0004, .022)], b.METAL, steel, 28, (1,))
            foot, head = np.array([s * .555, .245, z - .045]), np.array([s * (arm + .070), top, z - .02])
            d = (head - foot) / np.linalg.norm(head - foot)
            I.rod(b, "amortisseur", foot, foot + d * .22, .021, b.METAL, (.12, .12, .13), 20)
            I.rod(b, "amortisseur_tige", foot + d * .20, head, .008, b.CHROME, (.6, .6, .62), 14)
            for t in (.135, np.linalg.norm(head - foot) - .02):
                turned(b, "coupelle", foot + d * t, d, [(.0004, -.004), (.050, -.004), (.053, .004), (.0004, .005)], b.METAL, steel, 28, (1,))
            spring(b, "ressort", foot + d * .145, head - d * .025, .041, .0062, 6 if z > 0 else 5, spring_color)
            I.rod(b, "biellette", (s * arm, .275, z - .19), (s * .578, .262, z - .035), .008, b.METAL, steel)
            tube(b, "durite", [(s * (arm + .01), .50, z + .10), (s * .53, .40, z + .13), (s * .565, .36, z + .05)], .005, b.RUBBER, (.015, .015, .016), 8)
            if z < 0:
                I.rod(b, "transmission", (s * .10, .30, z), (s * .57, .33, z), .014, b.METAL, steel, 16)
                for x in (.16, .53):
                    turned(b, "soufflet_cardan", (s * x, .304 + .064 * (x - .16), z), (s, 0, 0), [(.0145, -.045)] + [(.030 + .008 * math.cos(k * np.pi) + .006 * k / 8, -.04 + .01 * k) for k in range(9)] + [(.0145, .046)], b.RUBBER, (.015, .015, .016), 24, (1,))


def doublure(b, ob):
    """Noircit le dessous et les bouts de bas de caisse : même tôle, doublée 1,5 mm plus loin."""
    me, faces = ob.data, []
    me.calc_loop_triangles()
    for t in me.loop_triangles:
        x, y, z = b.from_bl(np.mean([me.vertices[i].co for i in t.vertices], 0))
        n, y = b.from_bl(t.normal), y + b.RIDE
        under = n[1] < (-.6 if z > -1.72 else -.97) and y < .37 and -2.08 < z < 2.0
        if under or abs(n[2]) > .5 and abs(x) < .90 and y < .36 and .30 < math.hypot(abs(z) - 1.3, y - .30) < .44:
            faces.append((tuple(t.vertices), np.array(n)))
    push, used = {}, {}
    for q, n in faces:
        for i in q:
            push[i] = push.get(i, 0) + n
    verts = []
    for i, n in push.items():
        used[i] = len(verts)
        verts.append(tuple(np.array(b.from_bl(me.vertices[i].co)) + (0, b.RIDE, 0) + .0015 * n / (np.linalg.norm(n) + 1e-9)))
    merge(b, "doublure", [(verts, [tuple(used[i] for i in q) for q, _ in faces])], b.PLASTIC, (.022, .022, .024))


def chassis(b, ob, bas, exhaust, tank=(-1.0, .30), back=-1.95):
    """Fond de caisse : tunnel creusé, planchers nervurés, longerons, berceaux, boîte, réservoir et ligne d'échappement.
    bas(z) -> (demi-largeur, hauteur) du dessous de la caisse ; exhaust : ligne centrale, du moteur au silencieux."""
    dark, steel = (.022, .022, .024), (.10, .10, .11)
    carve(b, ob, b.rbox("tunnel", (0, .05, .02), (.27, .37, 1.86), b.PLASTIC, NOIR, 0), "tunnel")
    rows = []
    for x0, x1, z0, z1 in ((.128, .585, .930, -.920), (.583, None, .898, -.898), (0, .40, 1.98, .928), (0, .44, -.918, back)):
        grid = []
        for z in np.linspace(z0, z1, max(8, int(abs(z0 - z1) / .060))):
            w, y = bas(z)
            w = x1 or w - .012
            grid.append([(x, y - .0050 - .006 * (.5 + .5 * math.tanh(8 * math.sin((x - x0) / (w - x0) * np.pi * 4) - 3)), z) for x in np.linspace(x0, w, 26)])
        rows.append(np.array(grid))
    skin(b, "plancher", rows, b.PLASTIC, dark, 40)
    doublure(b, ob)
    skin(b, "tunnel_paroi", [np.array([[(x, y, z) for x, y in ((0, .2325), (.09, .2325), (.131, .215), (.1325, .172))] for z in np.linspace(.945, -.905, 30)])], b.PLASTIC, dark, 40)
    for s in (1, -1):
        b.rbox("longeron", (s * .43, bas(0)[1] - .012, 0), (.075, .040, 1.70), b.PLASTIC, (.028, .028, .030), .008, lambda x, y, z: (x, y * (1 - .5 * smooth(.88, 1, abs(z))), z))
        for z in (.70, -.70):
            w, y = bas(z)
            b.rbox("cric", (s * (w - .05), y - .006, z), (.014, .024, .10), b.PLASTIC, dark, .003)
        for z in (.52, -.42):
            b.rbox("traverse", (s * .29, bas(0)[1] - .008, z), (.29, .030, .070), b.PLASTIC, (.028, .028, .030), .007)
    # Berceaux, moteur, boîte et pont
    for z in (1.3, -1.3):
        b.rbox("berceau", (0, .215, z), (.86 if z > 0 else .92, .060, .11), b.METAL, steel, .014, lambda x, y, z: (x, y + .5 * (abs(x) < .5), z))
        for s in (1, -1):
            b.rbox("berceau_bras", (s * .36, .220, z), (.060, .050, .42), b.METAL, steel, .012)
    b.rbox("carter", (0, .190, 1.06), (.34, .10, .36), b.METAL, (.20, .20, .21), .020, lambda x, y, z: (x * (1 - .12 * (y < 0)), y, z))
    slab(b, "boite", [(.92, 0, .212, .125, .052), (.78, 0, .206, .112, .050), (.60, 0, .202, .078, .042), (.30, 0, .200, .060, .036), (.12, 0, .198, .045, .030)], b.METAL, (.27, .27, .28), 40, .7)
    I.rod(b, "arbre", (.035, .206, .13), (.012, .220, -1.12), .020, b.METAL, steel, 18)
    slab(b, "pont", [(-1.12, 0, .245, .045, .045), (-1.20, 0, .265, .085, .070), (-1.32, 0, .272, .110, .080), (-1.42, 0, .270, .085, .068), (-1.46, 0, .268, .040, .040)], b.METAL, (.24, .24, .25), 30, .8)
    zt, w = tank
    b.rbox("reservoir", (0.17, .205, zt), (w, .065, .17), b.PLASTIC, (.030, .030, .032), .018)
    b.rbox("ecran", (-.02, .163, .64), (.24, .006, .42), b.METAL, (.32, .32, .33), .002)
    # Échappement : descente, catalyseur, tube
    tube(b, "echappement_ligne", exhaust, .027, b.METAL, (.26, .25, .24), 18, 90)
    p = along(exhaust, 100)
    k = int(np.argmin(abs(p[:, 2] - .42)))
    d = p[k] - p[k + 1]
    turned(b, "catalyseur", p[k], d, [(.028, -.18), (.050, -.13), (.055, -.11), (.055, .11), (.050, .13), (.028, .18)], b.METAL, (.33, .31, .29), 32, (1,))
    for z in (.10, -.55):
        c = p[int(np.argmin(abs(p[:, 2] - z)))]
        turned(b, "bride", c, (0, 0, 1), [(.027, -.010), (.046, -.009), (.046, .009), (.027, .010)], b.METAL, steel, 24, (1,))
