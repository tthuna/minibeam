"""Construit assets/haruna.bin : route départementale 33 du mont Haruna (Gunma, Japon), du lac vers Ikaho.
Tracé : OpenStreetMap (ODbL). Relief : tuiles altimétriques DEM10B de la GSI (Japon).
Usage : python tools/build_haruna.py   (bibliothèque standard seulement)
Les données téléchargées sont gardées dans tools/data/haruna/.
Repère du jeu : x = est, y = haut, z = sud, en mètres."""
import json
import math
import struct
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "tools/data/haruna"
AGENT = {"User-Agent": "osm-track-builder/1.0"}
QUERY = '[out:json][timeout:60];way["highway"="primary"]["ref"="33"](36.455,138.850,36.510,138.935);out tags geom;'
SUMMIT = (36.4723787, 138.8846372)  # près du lac Haruna
FROM, TO = 1900, 9700  # portion gardée, en mètres depuis SUMMIT (8192 au plus, voir touge.rs)
ZOOM = 14
STEP = 10  # maille du relief enregistré
MARGIN = 160


def fetch(name, url, body=None):
    path = DATA / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(url, body, AGENT), timeout=90) as r:
            path.write_bytes(r.read())
        time.sleep(0.2)
    return path.read_text(encoding="utf8")


def chain():
    """Met bout à bout les tronçons de la route, en descendant depuis SUMMIT."""
    body = urllib.parse.urlencode({"data": QUERY}).encode()
    ways = [[(g["lat"], g["lon"]) for g in e["geometry"]]
            for e in json.loads(fetch("osm.json", "https://overpass-api.de/api/interpreter", body))["elements"]]
    out, at = [SUMMIT], SUMMIT
    # Premier tronçon : celui qui part vers le nord
    while True:
        options = []
        for w in ways:
            for p in (w, w[::-1]):
                if p[0] == at:
                    options.append((p[-1][0], w, p))
        if not options:
            return out
        _, way, p = max(options, key=lambda o: o[0])
        ways.remove(way)
        out += p[1:]
        at = p[-1]


def tile_pixel(lat, lon):
    n = 256 * 2 ** ZOOM
    return ((lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


tiles = {}


def sample(i, j):
    key = (i // 256, j // 256)
    if key not in tiles:
        url = f"https://cyberjapandata.gsi.go.jp/xyz/dem/{ZOOM}/{key[0]}/{key[1]}.txt"
        rows = fetch(f"dem_{ZOOM}_{key[0]}_{key[1]}.txt", url).strip().splitlines()
        tiles[key] = [[math.nan if v == "e" else float(v) for v in r.split(",")] for r in rows]
    return tiles[key][j % 256][i % 256]


def altitude(lat, lon):
    x, y = tile_pixel(lat, lon)
    x, y = x - 0.5, y - 0.5
    i, j = math.floor(x), math.floor(y)
    u, v = x - i, y - j
    return ((sample(i, j) * (1 - u) + sample(i + 1, j) * u) * (1 - v)
            + (sample(i, j + 1) * (1 - u) + sample(i + 1, j + 1) * u) * v)


def main():
    road = chain()
    lat0, lon0 = road[0]
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110990
    pts = [((lon - lon0) * kx, -(lat - lat0) * ky) for lat, lon in road]
    s = [0.0]
    for a, b in zip(pts, pts[1:]):
        s.append(s[-1] + math.dist(a, b))
    print(f"route entière : {len(pts)} points, {s[-1]:.0f} m")
    for k in range(0, int(s[-1]), 500):
        n = next(i for i, v in enumerate(s) if v >= k)
        print(f"  {k:5} m  x={pts[n][0]:7.0f} z={pts[n][1]:7.0f}  alt={altitude(*road[n]):.0f}")
    keep = [p for p, d in zip(pts, s) if FROM <= d <= TO]
    x0, x1 = min(p[0] for p in keep) - MARGIN, max(p[0] for p in keep) + MARGIN
    z0, z1 = min(p[1] for p in keep) - MARGIN, max(p[1] for p in keep) + MARGIN
    # Étendue multiple de 64 m, centrée sur le tracé
    w, h = (math.ceil((b - a) / 64) * 64 for a, b in ((x0, x1), (z0, z1)))
    w, h = (math.ceil(v / 320) * 320 for v in (w, h))
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    print(f"étendue {w} x {h} m")
    grid = [[altitude(lat0 - (cz - h / 2 + j * STEP) / ky, lon0 + (cx - w / 2 + i * STEP) / kx)
             for i in range(w // STEP + 1)] for j in range(h // STEP + 1)]
    low = min(map(min, grid))
    assert not any(math.isnan(v) for r in grid for v in r), "altitude manquante"
    print(f"altitude {low:.0f} à {max(map(max, grid)):.0f} m")
    with open(ROOT / "assets/haruna.bin", "wb") as f:
        f.write(struct.pack("<IIIf", w, h, len(keep), low))
        for x, z in keep:
            f.write(struct.pack("<ff", x - cx, z - cz))
        for r in grid:  # décimètres au-dessus du point le plus bas
            f.write(struct.pack(f"<{len(r)}H", *(round((v - low) * 10) for v in r)))


if __name__ == "__main__":
    main()
