"""Construit assets/track.bin, surface.png, along.png et models/scenery.mesh.
Tracé : OpenStreetMap (ODbL). Relief : IGN RGE ALTI (Licence Ouverte).
Usage : uv run --with numpy,pillow,scipy python tools/build_track.py
Repère du jeu : x = est, y = haut, z = sud, en mètres."""
import json
import math
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from meshfile import Mesh

ROOT = Path(__file__).parent.parent
DATA = ROOT / "tools/data"
W, H = 1024, 1280  # étendue en mètres
CELL = 4  # maille du relief
LAT, LON = 46.8635, 3.1610
KX, KY = 111320 * math.cos(math.radians(LAT)), 111180
OX, OZ = 250.0, -20.0  # décale l'origine au centre du tracé GP
rng = np.random.default_rng(58)

CONCRETE, METAL, PLAIN, SEATS, ADS, TREES, FACADE = range(7)


def local(g):
    return ((g["lon"] - LON) * KX - OX, -(g["lat"] - LAT) * KY - OZ)


def load_heights():
    """Relief IGN tous les 8 m, mis en cache, puis affiné à 4 m par spline."""
    cache = DATA / "heights.npy"
    if not cache.exists():
        xs, zs = np.arange(-W / 2, W / 2 + 1, 8), np.arange(-H / 2, H / 2 + 1, 8)
        pts = [(x, z) for z in zs for x in xs]
        out = []
        for i in range(0, len(pts), 2000):
            part = pts[i : i + 2000]
            body = {
                "lon": "|".join(f"{(x + OX) / KX + LON:.7f}" for x, _ in part),
                "lat": "|".join(f"{-(z + OZ) / KY + LAT:.7f}" for _, z in part),
                "resource": "ign_rge_alti_wld", "delimiter": "|", "zonly": "true",
            }
            r = subprocess.run(
                ["curl", "-sS", "--fail", "-H", "Content-Type: application/json", "-d", "@-",
                 "https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json"],
                input=json.dumps(body).encode(), capture_output=True, check=True)
            out += json.loads(r.stdout)["elevations"]
            time.sleep(0.5)
        np.save(cache, np.array(out, float).reshape(len(zs), len(xs)))
    h = gaussian_filter(np.load(cache), 1.2)
    assert h.min() > 100, "altitude manquante"
    gz, gx = np.mgrid[0 : H // CELL + 1, 0 : W // CELL + 1] * (CELL / 8)
    return map_coordinates(h, [gz, gx], order=3, mode="nearest") - h.min()


osm = json.load(open(DATA / "osm.json", encoding="utf8"))["elements"]
ways = [(e["id"], e.get("tags", {}), np.array([local(g) for g in e["geometry"]]))
        for e in osm if e["type"] == "way" and "geometry" in e]
heights = load_heights()


def height(x, z):
    """Même découpe en triangles que Ground::height dans physics.rs."""
    gx = min(max((x + W / 2) / CELL, 0), W / CELL - 1e-3)
    gz = min(max((z + H / 2) / CELL, 0), H / CELL - 1e-3)
    i, j, u, v = int(gx), int(gz), gx % 1, gz % 1
    a, b, c, d = heights[j, i], heights[j, i + 1], heights[j + 1, i], heights[j + 1, i + 1]
    return a + (b - a) * u + (d - b) * v if u > v else a + (d - c) * u + (c - a) * v


def resample(p, step, closed=False):
    if closed:
        p = np.vstack([p, p[:1]]) if np.linalg.norm(p[0] - p[-1]) > 0.1 else p
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.linspace(0, s[-1], max(int(s[-1] / step), 1) + 1)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


# --- Ligne centrale : rééchantillonnée au mètre et lissée ---
gp = next(p for i, _, p in ways if i == 63951656)
line = resample(gp, 1.0, True)[:-1]
line = gaussian_filter1d(line, 4.0, axis=0, mode="wrap")
N = len(line)
tangent = np.roll(line, -1, 0) - np.roll(line, 1, 0)
tangent /= np.linalg.norm(tangent, axis=1)[:, None]
heading = np.unwrap(np.arctan2(tangent[:, 0], tangent[:, 1]))
curv = gaussian_filter1d(np.gradient(heading), 5)
curv[:15] = curv[-15:] = 0
kerb = gaussian_filter1d((np.abs(curv) > 1 / 170).astype(float), 12, mode="wrap") > 0.12
kerb_soft = gaussian_filter1d(kerb.astype(float), 3, mode="wrap")


def at(px, pz):  # pixel de plot.png vers indice de ligne centrale
    return int(np.argmin(np.linalg.norm(line - [px - 850 - OX, pz - 850 - OZ], axis=1)))


i0, i1 = at(890, 925), at(1190, 685)  # ligne droite des stands
half = np.full(N, 5.75)
half[i0:i1] = 7.0
half = gaussian_filter1d(half, 25, mode="wrap")
start = i0 + int((i1 - i0) * 0.45)
print(f"piste {N} m, départ à s={start}")

# --- Cartes de surface, 1 texel = 1 m ---
gz, gx = np.mgrid[0:H, 0:W]
pix = np.stack([gx.ravel() + 0.5 - W / 2, gz.ravel() + 0.5 - H / 2], 1)
dist, idx = cKDTree(line).query(pix)
rel = pix - line[idx]
along_off = np.sum(rel * tangent[idx], 1)
lateral = rel[:, 0] * tangent[idx, 1] - rel[:, 1] * tangent[idx, 0]  # > 0 : à gauche
track_sd = (dist - half[idx]).reshape(H, W)

pit = next(p for i, _, p in ways if i == 195975305)
roads = [(pit, 4.0)]
for i, t, p in ways:
    if t.get("highway") == "service":
        roads.append((p, 2.2))
    elif t.get("highway") in ("tertiary", "unclassified", "trunk", "residential", "trunk_link"):
        roads.append((p, 3.2))
other_sd = np.full(W * H, 1e3)
for width in {hw for _, hw in roads}:
    pts = np.vstack([resample(p, 0.5) for p, hw in roads if hw == width])
    other_sd = np.minimum(other_sd, cKDTree(pts).query(pix)[0] - width)
other_sd = other_sd.reshape(H, W)


def polygon_sd(polys):
    """Distance signée à des polygones, calculée sur une grille 4 fois plus fine."""
    im = Image.new("1", (W * 4, H * 4))
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([((x + W / 2) * 4, (z + H / 2) * 4) for x, z in p], fill=1)
    m = np.array(im)
    sd = (distance_transform_edt(~m) - distance_transform_edt(m)) / 4
    return sd.reshape(H, 4, W, 4).mean((1, 3))


gravel_sd = polygon_sd([p for _, t, p in ways if t.get("natural") == "shingle"])
gravel_sd = np.maximum(gravel_sd, 1.6 - track_sd)  # bande d'herbe le long du vibreur
paddock = polygon_sd([[(line[k] + np.array([tangent[k, 1], -tangent[k, 0]]) * s * o) for k, s, o in
                       ((i0 + 40, 1, 10), (i1 - 60, 1, 10), (i1 - 60, 1, 95), (i0 + 40, 1, 95))]])
other_sd = np.minimum(other_sd, paddock)


def u16(a, lo, hi):
    v = np.clip((a - lo) / (hi - lo) * 65535, 0, 65535).astype(np.uint16)
    return (v >> 8).astype(np.uint8), (v & 255).astype(np.uint8)


def u8(a, lo, hi):
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


Image.fromarray(np.dstack([*u16(track_sd, -64, 64), u8(other_sd, -8, 8), u8(gravel_sd, -8, 8)])).save(
    ROOT / "assets/surface.png", optimize=True)
s_map = np.clip(idx + along_off, 0, N).reshape(H, W)
Image.fromarray(np.dstack([*u16(s_map, 0, 8192), u8(kerb_soft[idx].reshape(H, W), 0, 1),
                           u8(lateral.reshape(H, W), -12, 12)])).save(ROOT / "assets/along.png", optimize=True)

# --- Décor ---
mesh, boxes = Mesh(), []


def sd_at(grid, x, z):
    return grid[min(max(int(z + H / 2), 0), H - 1), min(max(int(x + W / 2), 0), W - 1)]


def inside(p, m=6):
    return abs(p[0]) < W / 2 - m and abs(p[1]) < H / 2 - m


def add_wall(a, b, y0, y1, thick):
    """Boîte de collision entre deux points."""
    d = b - a
    c = (a + b) / 2
    boxes.append((c[0], (y0 + y1) / 2, c[1], thick / 2, (y1 - y0) / 2, np.linalg.norm(d) / 2, math.atan2(d[0], d[1])))


STEEL, POST = (0.62, 0.64, 0.66), (0.35, 0.36, 0.38)
# Profil de glissière à deux ondes : (décalage vers la piste, hauteur)
PROFILE = [(0.0, 0.0), (0.06, 0.04), (0.06, 0.11), (0.0, 0.155), (0.06, 0.2), (0.06, 0.27), (0.0, 0.31)]
rails = 0
for _, t, p in ways:
    if t.get("barrier") != "guard_rail" or not inside(p.mean(0)):
        continue
    q = resample(p, 4.0)
    for k, (a, b) in enumerate(zip(q, q[1:])):
        mid = (a + b) / 2
        if not inside(mid) or min(sd_at(track_sd, *a), sd_at(track_sd, *b)) < 2.0 or sd_at(other_sd, *mid) < -0.5 and sd_at(track_sd, *mid) > 30:
            continue
        ya, yb = height(*a), height(*b)
        add_wall(a, b, min(ya, yb) - 0.5, max(ya, yb) + 1.05, 0.3)
        d = (b - a) / np.linalg.norm(b - a)
        side = np.array([d[1], -d[0]])
        for level in (0.28, 0.66):
            for sign in (1, -1):
                for (o0, h0), (o1, h1) in zip(PROFILE, PROFILE[1:]):
                    P = lambda e, y, o, h: (e[0] + side[0] * sign * (0.05 + o), y + level + h, e[1] + side[1] * sign * (0.05 + o))
                    mesh.quad(PLAIN, P(a, ya, o0, h0), P(b, yb, o0, h0), P(b, yb, o1, h1), P(a, ya, o1, h1),
                              color=STEEL, mat=2, n=np.array([side[0] * sign, (h1 - h0 < 0.05) * 0.5, side[1] * sign]))
        mesh.box(PLAIN, (a[0], ya + 0.4, a[1]), (0.05, 0.6, 0.05), math.atan2(d[0], d[1]), POST, 2)
        rails += 1
        # Pneus au bout des bacs à gravier, panneaux publicitaires derrière
        toward = mid + side * 3 if sd_at(track_sd, *(mid + side * 3)) < sd_at(track_sd, *mid) else mid - side * 3
        if sd_at(gravel_sd, *toward) < 1.5:
            inward = (toward - mid) / 3
            for f in np.arange(0.4, 4.0, 0.7):
                c = a + (b - a) * (f / 4) + inward * 0.55
                yc = height(*c)
                red = int(f / 0.7 + k * 5) // 3 % 2
                for lv in range(4):
                    mesh.box(PLAIN, (c[0], yc + 0.12 + lv * 0.23, c[1]), (0.3, 0.105, 0.3), math.atan2(d[0], d[1]),
                             (0.75, 0.05, 0.05) if red and lv > 1 else (0.8, 0.8, 0.8) if lv > 1 else (0.04, 0.04, 0.045), 3)
            e = inward * 0.6
            add_wall(a + e, b + e, min(ya, yb) - 0.5, max(ya, yb) + 1.0, 0.7)
            o = -inward * 0.9
            v0 = (k // 2 % 8) / 8
            u0 = k % 2 / 2
            uv = ((u0, v0 + 0.125), (u0 + 0.5, v0 + 0.125), (u0 + 0.5, v0), (u0, v0))
            A, B = (a + o, b + o) if np.cross([*(b - a), 0], [*inward, 0])[2] > 0 else (b + o, a + o)
            yA, yB = height(*A), height(*B)
            mesh.quad(ADS, (A[0], yA + 1.1, A[1]), (B[0], yB + 1.1, B[1]), (B[0], yB + 2.1, B[1]), (A[0], yA + 2.1, A[1]), uv,
                      n=np.array([inward[0], 0, inward[1]]))
            A, B = A - inward * 0.04, B - inward * 0.04  # dos uni du panneau
            mesh.quad(PLAIN, (A[0], yA + 0.4, A[1]), (B[0], yB + 0.4, B[1]), (B[0], yB + 2.1, B[1]), (A[0], yA + 2.1, A[1]),
                      color=(0.25, 0.26, 0.28), n=np.array([-inward[0], 0, -inward[1]]))


def ccw(p):
    p = p[:-1] if np.allclose(p[0], p[-1]) else p
    x, z = p[:, 0], p[:, 1]
    return p if np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z) < 0 else p[::-1]


def earclip(p):
    idx, out = list(range(len(p))), []
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 5000:
        guard += 1
        for k in range(len(idx)):
            a, b, c = (p[idx[(k + o) % len(idx)]] for o in (-1, 0, 1))
            if cr(a, b, c) >= 0:
                continue
            if any(cr(a, b, p[j]) < 0 and cr(b, c, p[j]) < 0 and cr(c, a, p[j]) < 0 for j in idx
                   if j not in (idx[k - 1], idx[k], idx[(k + 1) % len(idx)])):
                continue
            out.append((idx[k - 1], idx[k], idx[(k + 1) % len(idx)]))
            idx.pop(k)
            break
        else:
            break
    return out + [tuple(idx[:3])] if len(idx) >= 3 else out


def min_rect(p):
    best = None
    for a, b in zip(p, np.roll(p, -1, 0)):
        d = b - a
        if np.linalg.norm(d) < 0.5:
            continue
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        u, v = p @ d, p @ n
        area = np.ptp(u) * np.ptp(v)
        if best is None or area < best[0]:
            c = d * (u.max() + u.min()) / 2 + n * (v.max() + v.min()) / 2
            best = (area, c, d, n, np.ptp(u) / 2, np.ptp(v) / 2)
    return best[1:]


def grandstand(p):
    c, d, n, hu, hv = min_rect(p)
    if hv > hu:
        d, n, hu, hv = n, d, hv, hu
    target = line[np.argmin(np.linalg.norm(line - c, axis=1))]
    if np.dot(target - c, n) < 0:
        n = -n  # n pointe vers la piste
    base = min(height(*(c + d * a * hu + n * b * hv)) for a in (-1, 1) for b in (-1, 1))
    rows = max(int(2 * hv / 0.9), 3)
    P = lambda u, v, y: (c[0] + d[0] * u + n[0] * v, base + y, c[1] + d[1] * u + n[1] * v)
    up, fr = np.array([0, 1.0, 0]), np.array([n[0], 0, n[1]])
    for r in range(rows):
        v1 = hv - r * 2 * hv / rows
        v0 = v1 - 2 * hv / rows
        y0, y1 = 1.2 + r * 0.45, 1.65 + r * 0.45
        mesh.quad(CONCRETE, P(-hu, v1, y0 if r else 0), P(hu, v1, y0 if r else 0), P(hu, v1, y1), P(-hu, v1, y1), n=fr,
                  uv=((0, 0), (hu, 0), (hu, 0.3), (0, 0.3)))
        mesh.quad(CONCRETE, P(-hu, v1, y1), P(hu, v1, y1), P(hu, v0, y1), P(-hu, v0, y1), n=up,
                  uv=((0, 0), (hu, 0), (hu, 0.3), (0, 0.3)))
        u0, v = rng.integers(0, 8) / 8, rng.integers(0, 4) / 4
        w = 2 * hu / 8
        mesh.quad(SEATS, P(-hu, v1 - 0.35, y1), P(hu, v1 - 0.35, y1), P(hu, v1 - 0.55, y1 + 0.95), P(-hu, v1 - 0.55, y1 + 0.95),
                  uv=((u0, v + 0.25), (u0 + w, v + 0.25), (u0 + w, v), (u0, v)), n=(fr + up) / 1.41)
    top = 1.65 + rows * 0.45
    for s in (-1, 1):
        for q in ((P(s * hu, -hv, 0), P(s * hu, hv, 0), P(s * hu, hv, 1.6), P(s * hu, -hv, top)),):
            mesh.quad(METAL, *q, uv=((0, 2), (hv, 2), (hv, 1.4), (0, 0)), n=np.array([d[0], 0, d[1]]) * s)
    mesh.quad(METAL, P(-hu, -hv, 0), P(hu, -hv, 0), P(hu, -hv, top + 1), P(-hu, -hv, top + 1),
              uv=((0, 2), (hu, 2), (hu, 0), (0, 0)), n=-fr)
    if hu > 15:  # toit des grandes tribunes
        ry = top + 3.2
        mesh.quad(METAL, P(-hu, -hv, ry), P(hu, -hv, ry), P(hu, hv * 0.6, ry + 1), P(-hu, hv * 0.6, ry + 1),
                  uv=((0, 0), (hu, 0), (hu, hv), (0, hv)), n=up)
        mesh.quad(METAL, P(-hu, -hv, ry - 0.15), P(hu, -hv, ry - 0.15), P(hu, hv * 0.6, ry + 0.85), P(-hu, hv * 0.6, ry + 0.85),
                  uv=((0, 0), (hu, 0), (hu, hv), (0, hv)), n=-up, color=(0.6, 0.6, 0.6))
        for u in np.linspace(-hu + 0.5, hu - 0.5, max(int(hu / 5), 2)):
            q = P(u, -hv + 0.3, ry / 2)
            mesh.box(PLAIN, q, (0.12, ry / 2, 0.12), 0, (0.8, 0.8, 0.82), 2)
    corners = [c + d * a * hu + n * b * hv for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        add_wall(a, b, base - 1, base + 3, 0.4)


pit_building = None
for _, t, p in ways:
    if not t.get("building") or not inside(p.mean(0), 12):
        continue
    p = ccw(p)
    c = p.mean(0)
    if min(sd_at(track_sd, *q) for q in p) < 2:
        continue
    if t["building"] == "grandstand":
        grandstand(p)
        continue
    area = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
    main = area > 12000  # bâtiment des stands
    h = 11.0 if main else 25.0 if t.get("man_made") == "water_tower" else 4.5 if area < 200 else 7.5
    base = min(height(*q) for q in p) - 0.3
    tint = (1, 1, 1) if main else tuple(rng.uniform(0.75, 1.0) * np.array([1, 0.98, 0.94]))
    tex = FACADE if main or area > 500 else CONCRETE
    for a, b in zip(p, np.roll(p, -1, 0)):
        length = np.linalg.norm(b - a)
        if length < 0.05:
            continue
        nrm = np.array([-(b - a)[1], 0, (b - a)[0]]) / length
        if tex == FACADE:
            uv = ((0, 1), (round(length / 12) or 1, 1), (round(length / 12) or 1, 0), (0, 0))
        else:
            uv = ((0, h / 4), (length / 4, h / 4), (length / 4, 0), (0, 0))
        mesh.quad(tex, (a[0], base, a[1]), (b[0], base, b[1]), (b[0], base + h, b[1]), (a[0], base + h, a[1]), uv, tint, n=nrm)
        add_wall(a, b, base, base + h, 0.4)
    up = np.array([0, 1.0, 0])
    for tri in earclip(p):
        q = [p[k] for k in tri]
        mesh.tri(METAL, [(x, base + h, z) for x, z in q], (up,) * 3, [(x / 3, z / 3) for x, z in q], (0.7, 0.7, 0.72))

# Portique de départ
c, d = line[start], tangent[start]
side, yaw = np.array([d[1], -d[0]]), math.atan2(d[0], d[1])
y = height(*c)
for s in (-1, 1):
    q = c + side * s * 8.6
    mesh.box(PLAIN, (q[0], height(*q) + 3.2, q[1]), (0.25, 3.6, 0.25), yaw, (0.85, 0.85, 0.87), 2)
    boxes.append((q[0], height(*q) + 3.2, q[1], 0.25, 3.6, 0.25, yaw))
mesh.box(PLAIN, (c[0], y + 6.6, c[1]), (8.9, 0.75, 0.3), yaw, (0.04, 0.06, 0.16))
for sg in (-1, 1):
    A, B = c - d * 0.32 * sg + side * 8 * sg, c - d * 0.32 * sg - side * 8 * sg
    mesh.quad(ADS, (A[0], y + 6.0, A[1]), (B[0], y + 6.0, B[1]), (B[0], y + 7.2, B[1]), (A[0], y + 7.2, A[1]),
              ((0, 0.125), (1, 0.125), (1, 0), (0, 0)), n=np.array([-d[0] * sg, 0, -d[1] * sg]), mat=4)
for k in range(5):  # feux
    q = c + side * (k - 2) * 0.9 - d * 0.35
    mesh.box(PLAIN, (q[0], y + 5.7, q[1]), (0.3, 0.3, 0.1), yaw, (0.02, 0.02, 0.02))

# Arbres : forêt, haies, puis bosquets loin de la piste
forbidden = np.minimum.reduce([track_sd - 22, other_sd - 3, gravel_sd - 12,
                               polygon_sd([p for _, t, p in ways if t.get("building") or t.get("natural") == "water"]) - 5])
trees = []
noise = gaussian_filter(rng.standard_normal((H, W)), 28)
noise /= noise.std()
woods = polygon_sd([p for _, t, p in ways if t.get("landuse") == "forest"])
for _ in range(60000):
    q = np.array([rng.uniform(-W / 2 + 4, W / 2 - 4), rng.uniform(-H / 2 + 4, H / 2 - 4)])
    edge = min(W / 2 - abs(q[0]), H / 2 - abs(q[1]))
    chance = 0.5 if sd_at(woods, *q) < 0 or edge < 45 else 0.22 if sd_at(noise, *q) > 1.25 else 0.0015
    if rng.random() < chance and sd_at(forbidden, *q) > 0:
        if not trees or min((q[0] - t[0]) ** 2 + (q[1] - t[1]) ** 2 for t in trees) > 20:
            trees.append((*q, rng.uniform(8, 15), rng.integers(0, 4), rng.uniform(0, 3.14)))
for x, z, size, kind, yaw in trees:
    y = height(x, z) - 0.15
    boxes.append((x, y + 2, z, 0.25, 2.5, 0.25, yaw))
    tint = tuple(rng.uniform(0.8, 1.1) * np.array([1, 1, rng.uniform(0.8, 1)]))
    for a in (yaw, yaw + math.pi / 2):
        dx, dz = math.cos(a) * size / 2, math.sin(a) * size / 2
        u = kind / 4
        pts = ((x - dx, y, z - dz), (x + dx, y, z + dz), (x + dx, y + size, z + dz), (x - dx, y + size, z - dz))
        uv = ((u, 1), (u + 0.25, 1), (u + 0.25, 0), (u, 0))
        # Normales en éventail : le feuillage s'éclaire comme un volume
        nn = [np.array([p[0] - x, (p[1] - y) / 2, p[2] - z]) for p in pts]
        nn = [v / max(np.linalg.norm(v), 1e-6) for v in nn]
        for i, j, k in ((0, 1, 2), (0, 2, 3)):
            mesh.tri(TREES, (pts[i], pts[j], pts[k]), (nn[i], nn[j], nn[k]), (uv[i], uv[j], uv[k]), tint, 5)
print("rails", rails, "arbres", len(trees), "boîtes", len(boxes))
mesh.write(ROOT / "assets/models/scenery.mesh")

# Grille de départ décalée : 8 places
grid = []
for k in range(8):
    i = start - 8 - k * 9
    c = line[i] + np.array([tangent[i, 1], -tangent[i, 0]]) * (3.2 if k % 2 == 0 else -3.2)
    grid.append((c[0], height(*c), c[1], heading[i]))
with open(ROOT / "assets/track.bin", "wb") as f:
    f.write(struct.pack("<IIfI", W // CELL + 1, H // CELL + 1, CELL, len(boxes)))
    f.write(heights.astype("<f4").tobytes())
    f.write(np.array(boxes, "<f4").tobytes())
    f.write(np.array(grid, "<f4").tobytes())
    f.write(struct.pack("<f", start))
