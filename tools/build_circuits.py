"""Construit assets/<circuit>.bin et textures/signs.png, lus par src/circuit.rs.
Tracés, bâtiments, forêts et eau : OpenStreetMap (ODbL). Relief : EU-DEM 25 m (Copernicus), via opentopodata.org.
Usage : uv run --with numpy,pillow,scipy python tools/build_circuits.py [spa|montreal|nordschleife|autobahn]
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
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, gaussian_filter1d, zoom

ROOT = Path(__file__).parent.parent
DATA = ROOT / "tools/data/circuits"
AGENT = "osm-track-builder/1.0"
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
        kinds = ['way["highway"="raceway"]', 'way["highway"="motorway"]["ref"="A 5"]', 'way["building"]', 'way["landuse"="forest"]', 'way["natural"~"wood|water"]',
                 'relation["landuse"="forest"]', 'relation["natural"="wood"]', 'nwr["place"~"island|islet"]']
        q = "[out:json][timeout:120];(" + "".join(f"{k}({box});" for k in kinds) + ");out geom;"
        path.write_bytes(ask("https://overpass-api.de/api/interpreter", urllib.parse.urlencode({"data": q}).encode()))
    return json.loads(path.read_text(encoding="utf8"))["elements"]


def bridges(name, box):
    """Ponts routiers et passerelles, pour ceux qui enjambent la piste."""
    path = DATA / f"{name}_ponts.json"
    if not path.exists():
        kinds = "primary|secondary|tertiary|unclassified|residential|service|track|footway|cycleway|path|trunk"
        q = f'[out:json][timeout:120];way["highway"~"^({kinds})$"]["bridge"]({box});out geom;'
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
    def __init__(self, geo, step, margin=MARGIN):
        self.step = step
        g = np.array(geo)
        self.lat, self.lon = g.mean(0)
        self.kx, self.ky = 111320 * math.cos(math.radians(self.lat)), 111200
        p = self.xz(geo)
        lo, hi = p.min(0) - margin, p.max(0) + margin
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
            pts = [((x + self.w / 2) / self.step, (z + self.h / 2) / self.step) for x, z in r]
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


def follow(ways, first, stop=None):
    """Chaîne des voies à sens unique à partir de `first`."""
    starts = {}
    for e in ways:
        starts.setdefault(geom(e)[0], []).append(e)
    chain = [first]
    while True:
        at = geom(chain[-1])[-1]
        options = [e for e in starts.get(at, []) if e not in chain]
        if not options or (stop and stop(at)):
            return chain
        chain.append(max(options, key=lambda e: len(geom(e))))


def nordschleife(elements):
    """Boucle complète de 20,8 km par la ligne droite T13, sans le circuit de Grand Prix."""
    motor = [e for e in elements if e["tags"].get("highway") == "raceway" and e["tags"].get("sport") == "motor"]
    ring = [e for e in motor if e["tags"].get("access") == "private"]
    chain = follow(ring, next(e for e in ring if e["tags"].get("name") == "T13"))
    assert geom(chain[-1])[-1] == geom(chain[0])[0], "boucle ouverte"
    sections = [(geom(e), e["tags"].get("name"), float(e["tags"].get("width", 9))) for e in chain]
    used = {e["id"] for e in chain}
    roads = [(geom(e), 5.0) for e in motor if e["id"] not in used and "allycross" not in e["tags"].get("name", "")]
    return [p for g, _, _ in sections for p in g[:-1]], roads, sections


# Autobahn A 5 entre Weiterstadt et Langen, sans limitation : quatre voies par sens
A5 = (49.9135, 49.9975)
LANES, MEDIAN = 9.25, 4.0


def autobahn(elements):
    ways = [e for e in elements if e["tags"].get("highway") == "motorway" and e["tags"].get("ref") == "A 5"]
    north = [e for e in ways if geom(e)[-1][0] > geom(e)[0][0]]
    first = min(north, key=lambda e: geom(e)[0][0])
    up = [p for e in follow(north, first) for p in geom(e)[:-1]]
    south = [e for e in ways if e not in north]
    down = [p for e in follow(south, max(south, key=lambda e: geom(e)[0][0])) for p in geom(e)[:-1]]
    lats = np.linspace(*A5, 400)
    up, down = np.array(up), np.array(down)[::-1]
    middle = (np.interp(lats, up[:, 0], up[:, 1]) + np.interp(lats, down[:, 0], down[:, 1])) / 2
    return list(zip(lats, middle)), []


def carriageways(mid):
    """Boucle à partir de l'axe du terre-plein : chaussée est vers le nord, demi-tour, chaussée ouest vers le sud.
    Les deux boucles de retournement n'existent pas en vrai."""
    mid = smooth(resample(mid, 1, False), 40, False)
    off = LANES + MEDIAN / 2
    def side(p, d):
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        return p + np.stack([-t[:, 1], t[:, 0]], 1) * d, t
    def loop(end, t):
        # Écart progressif à droite, puis grand demi-cercle à gauche
        right, radius, run = np.array([-t[1], t[0]]), 55.0, 150.0
        a = np.linspace(0, 1, 60)
        flare = off + (radius - off) * (1 - np.cos(a * math.pi)) / 2
        out = [end + t * run * k + right * f for k, f in zip(a, flare)]
        arc = [end + t * (run + radius * math.sin(b)) + right * radius * math.cos(b) for b in np.linspace(0, math.pi, 60)]
        back = [end + t * run * k - right * f for k, f in zip(a[::-1], flare[::-1])]
        return np.array(out + arc[1:-1] + back)
    east, t = side(mid, off)
    west, _ = side(mid, -off)
    return np.vstack([east[:-1], loop(mid[-1], t[-1]), west[::-1][1:-1], loop(mid[0], -t[0])[:-1]])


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


class Signs:
    """Panneaux dessinés dans une seule texture, et leur place le long de la piste."""
    W, H = 2048, 2048

    def __init__(self):
        self.image = Image.new("RGB", (self.W, self.H), (120, 120, 120))
        self.d = ImageDraw.Draw(self.image)
        self.x = self.y = self.row = 0
        self.cells, self.placed = {}, []
        self.font = lambda size: ImageFont.truetype(str(next((ROOT / "assets/fonts").glob("*Bold*.ttf"))), size)

    def cell(self, key, w, h, paint):
        if key not in self.cells:
            if self.x + w > self.W:
                self.x, self.y, self.row = 0, self.y + self.row, 0
            assert self.y + h <= self.H, "texture des panneaux pleine"
            tile = Image.new("RGB", (w, h))
            paint(ImageDraw.Draw(tile), w, h)
            self.image.paste(tile, (self.x, self.y))
            self.cells[key] = (self.x / self.W, self.y / self.H, (self.x + w) / self.W, (self.y + h) / self.H)
            self.x += w
            self.row = max(self.row, h)
        return self.cells[key]

    def put(self, s, side, cell, width, height, foot, out=.9):
        """`side` : 1 à gauche, -1 à droite, 0 au-dessus de la chaussée ; `foot` : hauteur du bas du panneau."""
        self.placed.append((float(s), side, *cell, width, height, foot, out))

    def name(self, s, text, side):
        def paint(d, w, h):
            d.rectangle((0, 0, w, h), fill=(236, 236, 232))
            d.rectangle((6, 6, w - 7, h - 7), outline=(170, 20, 20), width=6)
            size = 68
            while d.textlength(text, self.font(size)) > w - 40:
                size -= 2
            d.text((w / 2, h / 2), text, (20, 20, 22), self.font(size), "mm")
        self.put(s, side, self.cell(text, 408, 91, paint), 3.6, .8, 1.5)

    BLUE = (12, 62, 140)

    def board(self, key, rows, arrow=False):
        def paint(d, w, h):
            d.rectangle((0, 0, w, h), fill=(240, 240, 240))
            d.rounded_rectangle((6, 6, w - 7, h - 7), 18, fill=self.BLUE)
            for k, (left, right) in enumerate(rows):
                y = h * (k + .5) / len(rows)
                size = int(min(78, h / len(rows) * .8))
                if left == "A 5":
                    d.rounded_rectangle((34, y - 36, 154, y + 36), 14, fill=(240, 240, 240))
                    d.rounded_rectangle((39, y - 31, 149, y + 31), 10, fill=self.BLUE)
                    d.text((94, y), left, "white", self.font(50), "mm")
                else:
                    d.text((34, y), left, "white", self.font(size), "lm")
                d.text((w - 34, y), right, "white", self.font(size), "rm")
        return self.cell(key, 640, 300, paint)

    def round(self, key):
        def paint(d, w, h):
            d.rectangle((0, 0, w, h), fill=(205, 208, 210))
            free = key == "libre"
            d.ellipse((8, 8, w - 9, h - 9), fill=(30, 30, 30) if free else (190, 15, 20))
            d.ellipse((13, 13, w - 14, h - 14) if free else (34, 34, w - 35, h - 35), fill=(245, 245, 245))
            if free:
                for k in range(-2, 3):
                    d.line((w * .2 + k * 11, h * .8 + k * 11, w * .8 + k * 11, h * .2 + k * 11), fill=(40, 40, 40), width=5)
            else:
                d.text((w / 2, h / 2), key, (15, 15, 15), self.font(120), "mm")
        return self.cell(key, 224, 224, paint)


signs = None


def spans(line, half, ways, frame):
    """Ponts au-dessus de la piste : point de passage, direction, demi-largeur, abscisse."""
    out = []
    for e in ways:
        t = e["tags"]
        p = resample(frame.xz(geom(e)), 1, False)
        d = np.linalg.norm(line[:, None, ::1] - p[None, ::4], axis=2) if len(p) < 400 else None
        if d is None or d.min() > 4 or int(t.get("layer", "1").split(";")[0]) < 1:
            continue
        i, k = np.unravel_index(np.argmin(d), d.shape)
        v = p[-1] - p[0]
        yaw = math.atan2(v[0], v[1])
        cross = line[(i + 2) % len(line)] - line[i - 2]
        angle = abs(math.sin(yaw - math.atan2(cross[0], cross[1])))
        if angle < .5:
            continue
        wide = 1.8 if t["highway"] in ("footway", "path", "cycleway", "track") else 4.5
        if all(math.hypot(line[i][0] - b[0], line[i][1] - b[1]) > 45 for b in out):
            out.append((*line[i], yaw, wide, float(i)))
    return out


BOXES = dict(spa="50.418,5.948,50.454,5.990", montreal="45.492,-73.540,45.518,-73.514",
             nordschleife="50.320,6.910,50.392,7.020", autobahn="49.905,8.580,50.006,8.630")


def build(name):
    elements = osm(name, BOXES[name])
    big = name in ("nordschleife", "autobahn")
    STEP, COARSE = (10, 60 if name == "nordschleife" else 90) if big else (5, 40)  # mailles du relief enregistré et demandé
    geo, roads, *sections = dict(spa=spa, montreal=montreal, nordschleife=nordschleife, autobahn=autobahn)[name](elements)
    frame = Frame(geo, STEP, 380 if name == "autobahn" else MARGIN)  # place pour les demi-tours
    if name == "autobahn":
        line = smooth(resample(carriageways(frame.xz(geo))), 6)
        line = resample(line)
        line = np.roll(line, -500, 0)
    else:
        line = resample(smooth(resample(frame.xz(geo)), 4 if big else 5))
        if name == "montreal":
            # Le tracé OSM commence sur la ligne droite des stands : on part de là pour chercher l'épingle
            line = resample(smooth(montreal_1988(line), 3))
        place, gap = dict(spa=((50.4440, 5.96525), 250), montreal=((45.5015, -73.5232), 260), nordschleife=(geo[0], 350))[name]
        anchor = frame.xz([place])[0]
        line = np.roll(line, -int(np.argmin(np.linalg.norm(line - anchor, axis=1))), 0)
        s = start_before_turn(line, gap)
        line = np.roll(line, 150 - s, 0)  # la grille (8 cases) tient avant l'abscisse 150
    n = len(line)
    print(f"{name} : {n} m, étendue {frame.w} x {frame.h} m, rayon mini {1 / np.abs(curvature(line, 3)).max():.0f} m")
    assert n < 32768

    half = np.full(n, dict(spa=6.0, montreal=5.5, nordschleife=4.5, autobahn=LANES)[name])
    bank = np.zeros(n)
    if sections:
        seen = set()
        for g, title, width in sections[0]:
            q = frame.xz(g)
            at = [int(np.argmin(np.linalg.norm(line - p, axis=1))) for p in (q[0], q[-1])]
            part = np.arange(at[0], at[1] + (n if at[1] < at[0] else 0)) % n
            half[part] = np.clip(width, 7.6, 11) / 2
            if title and "Karussell" in title:
                # Le bitume penché n'occupe que le virage serré
                c = curvature(line, 6)
                bank[part] = np.where(np.abs(c[part]) > .014, np.sign(c[part]), 0)
                print(f"  {title} : {np.sum(bank[part] != 0)} m penchés, de {at[0]} à {at[1]} m")
            if title and title not in seen:
                seen.add(title)
                signs.name(at[0] % n, title, -1 if len(seen) % 2 else 1)
        half = gaussian_filter1d(half, 12, mode="wrap")
        bank = gaussian_filter1d(bank, 7, mode="wrap")
    if name == "autobahn":
        c = np.abs(curvature(line, 6))
        tight = np.flatnonzero(c > .012)
        turns = [tight[0]] + [int(b) for a, b in zip(tight, tight[1:]) if b - a > 2000]
        print("  demi-tours aux abscisses", turns)
        # Arrivée vers le nord, puis vers le sud
        for turn, goals in zip(turns, ([("Frankfurt", "22 km"), ("Flughafen", "12 km"), ("Kassel", "210 km")],
                                       [("Darmstadt", "6 km"), ("Heidelberg", "58 km"), ("Basel", "315 km")])):
            for back, text in ((1500, "1500 m"), (1000, "1000 m"), (500, "500 m")):
                signs.put(turn - back, 0, signs.board("boucle" + text, [("Wendeschleife", ""), ("", text)]), 7.0, 3.2, 5.6)
            for back, key in ((800, "120"), (450, "80"), (220, "60")):
                for side in (1, -1):
                    signs.put(turn - back, side, signs.round(key), 1.3, 1.3, 2.2, .5)
            for back in (8300, 5600, 3000):
                signs.put(turn - back, -1, signs.board(goals[0][0], [("A 5", "")] + goals), 6.4, 3.0, 2.4, 4.5)
            for back in (8650, 4300):
                signs.put(turn - back, 0, signs.board("voie" + goals[0][0], [("A 5", goals[0][0])]), 7.0, 3.2, 5.6)
            for side in (1, -1):
                signs.put(turn - 8800, side, signs.round("libre"), 1.3, 1.3, 2.2, .5)
    over = spans(line, half, bridges(name, BOXES[name]), frame) if big else []
    placed = [(s % n, *rest) for s, *rest in signs.placed]
    signs.placed = []
    print(f"  {len(over)} ponts au-dessus de la piste, {len(placed)} panneaux")

    size = (frame.w // STEP + 1, frame.h // STEP + 1)
    cover = np.zeros((size[1], size[0]), np.uint8)
    local = lambda e: [frame.xz(r) for r in rings(e) if len(r) > 2]
    for e in elements:
        t = e["tags"]
        if t.get("landuse") == "forest" or t.get("natural") == "wood":
            cover[frame.mask(local(e), size)] = FOREST
    if name != "montreal":
        nx, nz = frame.w // COARSE + 1, frame.h // COARSE + 1
        pts = [frame.geo(-frame.w / 2 + i * COARSE, -frame.h / 2 + j * COARSE) for j in range(nz) for i in range(nx)]
        alt = np.array(altitudes(name if name == "spa" else f"{name}_{frame.w}x{frame.h}", pts), float).reshape(nz, nx)
        heights = gaussian_filter(zoom(alt, ((size[1]) / nz, (size[0]) / nx), order=3, grid_mode=False, mode="nearest"), 20 / STEP)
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
        f.write(struct.pack("<9I", frame.w, frame.h, STEP, n, 150, len(roads), len(houses), len(over), len(placed)))
        for v in (line, half, bank):
            f.write(v.astype("<f4").tobytes())
        for pts, half in roads:
            q = resample(frame.xz(pts), 3, False)
            f.write(struct.pack("<If", len(q), half) + q.astype("<f4").tobytes())
        f.write(np.array(houses, "<f4").reshape(-1, 7).tobytes())
        f.write(np.array(over, "<f4").tobytes() + np.array(placed, "<f4").tobytes())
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


signs = Signs()
for which in sys.argv[1:] or BOXES:
    build(which)
if len(sys.argv) == 1:  # les panneaux de tous les circuits partagent une texture
    signs.image.crop((0, 0, signs.W, signs.H)).save(ROOT / "assets/textures/signs.png", optimize=True)
