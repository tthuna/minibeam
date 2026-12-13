"""Construit assets/spa.bin et assets/montreal.bin, lus par src/circuit.rs.
Tracés, bâtiments, forêts et eau : OpenStreetMap (ODbL). Relief de Spa : EU-DEM 25 m (Copernicus), via opentopodata.org.
Usage : uv run --with numpy,pillow,scipy python tools/build_circuits.py [spa|montreal]
Données gardées dans tools/data/circuits/. Repère du jeu : x = est, y = haut, z = sud, en mètres."""
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d, zoom

ROOT = Path(__file__).parent.parent
DATA = ROOT / "tools/data/circuits"
AGENT = "osm-track-builder/1.0"
STEP = 5  # maille du relief enregistré
COARSE = 40  # maille des altitudes demandées
MARGIN = 140
OPEN, FOREST, WATER = 0, 1, 2


def ask(url, data, kind="application/x-www-form-urlencoded"):
    for wait in (5, 15, 40, 60, 0):
        try:
            q = urllib.request.Request(url, data, {"User-Agent": AGENT, "Content-Type": kind})
            with urllib.request.urlopen(q, timeout=120) as r:
                return r.read()
        except urllib.error.URLError as e:
            print("  nouvel essai :", e)
            if not wait:
                raise
            time.sleep(wait)


def osm(name, box):
    path = DATA / f"{name}_osm.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        kinds = ['way["highway"="raceway"]', 'way["building"]', 'way["landuse"="forest"]', 'way["natural"~"wood|water"]',
                 'relation["landuse"="forest"]', 'relation["natural"="wood"]', 'nwr["place"~"island|islet"]']
        q = "[out:json][timeout:120];(" + "".join(f"{k}({box});" for k in kinds) + ");out geom;"
        path.write_bytes(ask("https://overpass-api.de/api/interpreter", urllib.parse.urlencode({"data": q}).encode()))
    return json.loads(path.read_text(encoding="utf8"))["elements"]


def altitudes(name, points):
    """Altitude de chaque (lat, lon), par paquets de 100."""
    path = DATA / f"{name}_alt.json"
    known = json.loads(path.read_text()) if path.exists() else []
    while len(known) < len(points):
        part = points[len(known):len(known) + 100]
        body = json.dumps({"locations": "|".join(f"{a:.6f},{b:.6f}" for a, b in part)}).encode()
        known += [r["elevation"] for r in json.loads(ask("https://api.opentopodata.org/v1/eudem25m", body, "application/json"))["results"]]
        path.write_text(json.dumps(known))
        time.sleep(1.1)
    return known


class Frame:
    """Projection locale, centrée sur le circuit."""
    def __init__(self, geo):
        g = np.array(geo)
        self.lat, self.lon = g.mean(0)
        self.kx, self.ky = 111320 * math.cos(math.radians(self.lat)), 111200
        p = self.xz(geo)
        lo, hi = p.min(0) - MARGIN, p.max(0) + MARGIN
        self.w, self.h = (int(math.ceil(v / 80) * 80) for v in hi - lo)
        c = (lo + hi) / 2
        self.lon += c[0] / self.kx
        self.lat -= c[1] / self.ky

    def xz(self, geo):
        g = np.array(geo, float)
        return np.stack([(g[:, 1] - self.lon) * self.kx, -(g[:, 0] - self.lat) * self.ky], 1)

    def geo(self, x, z):
        return self.lat - z / self.ky, self.lon + x / self.kx

    def mask(self, rings, size):
        """Pixels couverts par les anneaux (pair-impair, pour les trous)."""
        out = np.zeros((size[1], size[0]), bool)
        for r in rings:
            im = Image.new("1", size)
            pts = [((x + self.w / 2) / STEP, (z + self.h / 2) / STEP) for x, z in r]
            if len(pts) > 2:
                ImageDraw.Draw(im).polygon(pts, fill=1)
                out ^= np.array(im)
        return out


geom = lambda e: [(g["lat"], g["lon"]) for g in e.get("geometry", []) if g]


def rings(e):
    """Anneaux d'un chemin ou d'une relation, segments recollés."""
    if e["type"] == "way":
        return [geom(e)]
    parts, out = [geom(m) for m in e.get("members", []) if m["type"] == "way"], []
    parts = [p for p in parts if len(p) > 1]
    while parts:
        r = parts.pop()
        while r[0] != r[-1]:
            k = next((k for k, p in enumerate(parts) if r[-1] in (p[0], p[-1])), None)
            if k is None:
                break
            p = parts.pop(k)
            r += (p if p[0] == r[-1] else p[::-1])[1:]
        out.append(r)
    return out


def resample(p, step=1.0, closed=True):
    p = np.asarray(p, float)
    if closed and np.linalg.norm(p[0] - p[-1]) > .01:
        p = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(int(round(s[-1] / step)), 2)
    q = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(q, s, p[:, k]) for k in (0, 1)], 1)


def smooth(p, sigma, closed=True):
    return gaussian_filter1d(p, sigma, axis=0, mode="wrap" if closed else "nearest")


def heading(p):
    t = np.roll(p, -3, 0) - np.roll(p, 3, 0)
    return np.unwrap(np.arctan2(t[:, 1], t[:, 0]))


def curvature(p, sigma=6):
    h = heading(p)
    turn = np.roll(h, -1) - h
    turn = (turn + math.pi) % (2 * math.pi) - math.pi
    return gaussian_filter1d(turn, sigma, mode="wrap")


def building(p, e):
    """Rectangle englobant le plus petit : genre, centre, demi-côtés, cap, hauteur."""
    p = np.array(p)
    best = None
    for a, b in zip(p, p[1:]):
        d = b - a
        if np.linalg.norm(d) < .5:
            continue
        yaw = math.atan2(d[0], d[1])
        f, s = np.array([math.sin(yaw), math.cos(yaw)]), np.array([math.cos(yaw), -math.sin(yaw)])
        u, v = p @ s, p @ f
        area = np.ptp(u) * np.ptp(v)
        if best is None or area < best[0]:
            c = s * (u.min() + u.max()) / 2 + f * (v.min() + v.max()) / 2
            best = (area, c[0], c[1], np.ptp(u) / 2, np.ptp(v) / 2, yaw)
    if best is None or best[0] < 25:
        return None
    t = e["tags"]
    stand = t.get("building") == "grandstand" or t.get("leisure") == "bleachers"
    try:
        height = float(t.get("height", "").split()[0])
    except (ValueError, IndexError):
        height = float(t["building:levels"]) * 3.2 if t.get("building:levels", "").isdigit() else (9 if stand else 5 if best[0] < 400 else 8)
    return (float(stand), *best[1:], min(height, 30))


def spa(elements):
    """Tracé de Grand Prix, du stand de départ à la chicane."""
    ways = {e["id"]: e for e in elements if e["tags"].get("highway") == "raceway" and e["tags"].get("sport") == "motor"}
    skip = {"Pit Lane", "Support Pit Lane", "Moto layout"}
    starts = {}
    for e in ways.values():
        if e["tags"].get("name") not in skip:
            starts.setdefault(geom(e)[0], []).append(e)
    first = next(e for e in ways.values() if e["tags"].get("name") == "La Source")
    out, at, used = geom(first), geom(first)[-1], {first["id"]}
    while at != out[0]:
        options = [e for e in starts.get(at, []) if e["id"] not in used]
        assert options, f"tracé interrompu en {at}"
        e = max(options, key=lambda e: len(geom(e)))
        used.add(e["id"])
        out += geom(e)[1:]
        at = out[-1]
    roads = [(geom(e), 5.0) for e in ways.values() if e["id"] not in used and e["tags"].get("name") in skip]
    roads += [(geom(e), 4.0) for e in elements if e["tags"].get("sport") == "karting"]
    return out[:-1], roads


def montreal(elements):
    ring = max((e for e in elements if e["tags"].get("highway") == "raceway"), key=lambda e: len(e["geometry"]))
    roads = [(geom(e), 5.0) for e in elements if e["tags"].get("highway") == "raceway" and e is not ring]
    return geom(ring)[:-1], roads


def montreal_1988(p):
    """Retouches d'époque, reconstituées à l'œil d'après les plans publiés : courbe du Casino sur la ligne
    droite de retour, épingle un peu plus longue, dernière chicane moins cassée."""
    n = len(p)
    c = np.abs(curvature(p, 10))
    h = heading(p)
    # L'épingle : plus grand changement de cap sur 120 m
    swing = np.array([abs((np.take(h, i + 60, mode="clip") - np.take(h, i - 60, mode="clip"))) for i in range(n)])
    swing[:80] = swing[-80:] = 0
    pin = int(np.argmax(swing))
    print(f"  épingle à {pin} m, virage de {math.degrees(swing[pin]):.0f}°")
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    left = np.stack([t[:, 1], -t[:, 0]], 1)
    out = p.copy()
    # Courbe du Casino : droite puis gauche, entre 170 et 520 m après l'épingle
    s = np.arange(n) - pin
    bump = np.where((s > 170) & (s < 520), np.sin((s - 170) / 350 * math.pi) ** 2, 0)
    out -= left * (bump * 15)[:, None]
    # Épingle repoussée de 10 m
    apex = t[pin - 75]
    out += apex * (10 * np.exp(-(s / 45.0) ** 4))[:, None]
    # Chicane finale adoucie : dernier pic de courbure avant la ligne
    last = max((i for i in range(pin + 600, n + 400) if c[i % n] > .02), default=None, key=lambda i: c[i % n])
    if last:
        w = np.exp(-(((np.arange(n) - last + n // 2) % n - n // 2) / 60.0) ** 4)[:, None]
        out = out * (1 - w) + smooth(out, 9) * w
        print(f"  chicane finale vers {last % n} m")
    return resample(out)


def start_before_turn(p, gap):
    """Indice de la ligne de départ : `gap` mètres avant le premier virage qui suit la plus proche ligne droite."""
    c = np.abs(curvature(p, 8))
    k = 0
    while c[k % len(p)] < .012:
        k += 1
    return (k - gap) % len(p)


def build(name):
    boxes = dict(spa="50.418,5.948,50.454,5.990", montreal="45.492,-73.540,45.518,-73.514")
    elements = osm(name, boxes[name])
    geo, roads = dict(spa=spa, montreal=montreal)[name](elements)
    frame = Frame(geo)
    line = smooth(resample(frame.xz(geo)), 5)
    line = resample(line)
    if name == "montreal":
        # Le tracé OSM commence sur la ligne droite des stands : on part de là pour chercher l'épingle
        line = smooth(montreal_1988(line), 3)
        line = resample(line)
        anchor = frame.xz([(45.5015, -73.5232)])[0]
        gap = 260
    else:
        anchor = frame.xz([(50.4440, 5.96525)])[0]
        gap = 250
    k = int(np.argmin(np.linalg.norm(line - anchor, axis=1)))
    line = np.roll(line, -k, 0)
    s = start_before_turn(line, gap)
    line = np.roll(line, 150 - s, 0)  # la grille (8 cases) tient avant l'abscisse 150
    n = len(line)
    print(f"{name} : {n} m, étendue {frame.w} x {frame.h} m, rayon mini {1 / np.abs(curvature(line, 3)).max():.0f} m")
    assert n < 8192

    size = (frame.w // STEP + 1, frame.h // STEP + 1)
    cover = np.zeros((size[1], size[0]), np.uint8)
    local = lambda e: [frame.xz(r) for r in rings(e) if len(r) > 2]
    for e in elements:
        t = e["tags"]
        if t.get("landuse") == "forest" or t.get("natural") == "wood":
            cover[frame.mask(local(e), size)] = FOREST
    if name == "spa":
        nx, nz = frame.w // COARSE + 1, frame.h // COARSE + 1
        pts = [frame.geo(-frame.w / 2 + i * COARSE, -frame.h / 2 + j * COARSE) for j in range(nz) for i in range(nx)]
        alt = np.array(altitudes(name, pts), float).reshape(nz, nx)
        heights = gaussian_filter(zoom(alt, ((size[1]) / nz, (size[0]) / nx), order=3, grid_mode=False, mode="nearest"), 4)
        heights -= heights.min()
    else:
        land = np.zeros_like(cover, bool)
        for e in elements:
            if e["tags"].get("place") in ("island", "islet"):
                land |= frame.mask(local(e), size)
        if not land.any():
            land[:] = True
        for e in elements:
            if e["tags"].get("natural") == "water" and e["type"] == "way":
                land &= ~frame.mask(local(e), size)
        cover[~land] = WATER
        heights = 4 + 2.2 * np.clip(gaussian_filter(land * 1.0, 1.0) * 2 - 1, -1, 1)
        # Petits bosquets : hors des tracés connus, OSM ne décrit pas les arbres du parc
        rng = np.random.default_rng(88)
        cover[(gaussian_filter(rng.normal(size=land.shape), 5) > .012) & land] = FOREST
    print(f"  altitudes {heights.min():.0f} à {heights.max():.0f} m, forêt {np.mean(cover == FOREST):.0%}, eau {np.mean(cover == WATER):.0%}")

    houses = []
    for e in elements:
        if "building" in e["tags"] and e["type"] == "way":
            p = frame.xz(geom(e))
            c = p.mean(0)
            if abs(c[0]) > frame.w / 2 - 20 or abs(c[1]) > frame.h / 2 - 20:
                continue
            b = building(p, e)
            if b and np.linalg.norm(line - b[1:3], axis=1).min() < 260:
                houses.append(b)
    print(f"  {len(houses)} bâtiments, {sum(b[0] > 0 for b in houses)} tribunes, {len(roads)} voies annexes")
    with open(ROOT / f"assets/{name}.bin", "wb") as f:
        f.write(struct.pack("<7I", frame.w, frame.h, STEP, n, 150, len(roads), len(houses)))
        f.write(line.astype("<f4").tobytes())
        for pts, half in roads:
            q = resample(frame.xz(pts), 3, False)
            f.write(struct.pack("<If", len(q), half) + q.astype("<f4").tobytes())
        f.write(np.array(houses, "<f4").reshape(-1, 7).tobytes())
        f.write(np.round(heights * 100).astype("<u2").tobytes())
        f.write(cover.tobytes())
    im = Image.fromarray(np.take(np.array([[190, 200, 160], [70, 110, 60], [70, 110, 170]], np.uint8), cover, 0)).resize((frame.w, frame.h), 0)
    d = ImageDraw.Draw(im)
    at = lambda p: [(x + frame.w / 2, z + frame.h / 2) for x, z in p]
    for pts, _ in roads:
        d.line(at(frame.xz(pts)), fill=(120, 120, 200), width=8)
    for b in houses:
        x, z = at([b[1:3]])[0]
        d.ellipse((x - 8, z - 8, x + 8, z + 8), fill=(220, 120, 40) if b[0] else (120, 80, 60))
    d.line(at(np.vstack([line, line[:1]])), fill=(20, 20, 20), width=12)
    d.line(at(line[150:250]), fill=(220, 20, 20), width=14)
    im.save(DATA / f"{name}_plan.png")


for which in sys.argv[1:] or ("spa", "montreal"):
    build(which)
