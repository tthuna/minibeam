"""Fabrique les sons de moteur et de turbo à partir des enregistrements ElevenLabs.

Un enregistrement généré dérive et n'est jamais au régime demandé. Pour chaque famille de moteur et chaque palier de
régime, on redresse la note du meilleur enregistrement, on la cale sur une harmonique exacte de ce régime, puis on
la mêle aux explosions du moteur (nombre de cylindres, allumage irrégulier, échappement). Les boucles durent un
nombre entier de tours moteur : tous les paliers d'une famille jouent donc la même note au même régime.

Usage : uv run --no-project --python 3.11 --with numpy,scipy,soundfile python tools/build_engines.py [famille ...]"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt, sosfiltfilt

ROOT = Path(__file__).parent.parent
RAW, OUT = ROOT / "assets/sounds/raw", ROOT / "assets/sounds"
RATE = 44100
LEVELS = [900, 1900, 3100, 4400, 5800, 7200]  # les mêmes que dans src/audio.rs

# Explosions par cycle (deux tours) ; `beat` : écart d'un coup sur deux, en part d'intervalle (collecteurs inégaux du
# boxer) ; `bank` : inégalité entre les deux rangées ; `tubes` : résonances d'échappement (Hz, amortissement) ;
# `bright` : dureté des explosions ; `synth` : part du moteur calculé ; `takes` : enregistrements par palier
FAMILIES = {
    "boxer_turbo": dict(fires=4, beat=.16, bank=.45, tubes=[(95, 30), (210, 50), (430, 110)], bright=.55, synth=.55,
                        takes=["boxer_turbo_idle", "boxer_turbo_mid2", "boxer_turbo_high", "boxer_na_high", "boxer_na_high", "boxer_turbo_top"]),
    "boxer_na": dict(fires=4, beat=.07, bank=.25, tubes=[(120, 40), (290, 70), (640, 150)], bright=.65, synth=.50,
                     takes=["boxer_na_idle", "boxer_na_mid", "boxer_na_high", "boxer_na_high", "boxer_na_top", "boxer_na_top"]),
    "four_na": dict(fires=4, beat=.0, bank=.10, tubes=[(160, 60), (420, 100), (980, 220), (1900, 500)], bright=.80, synth=.50,
                    takes=["four_na_idle", "four_na_mid", "four_na_mid", "four_na_high", "four_na_high", "four_na_high"]),
    "four_turbo": dict(fires=4, beat=.0, bank=.14, tubes=[(110, 40), (260, 70), (560, 140)], bright=.60, synth=.50,
                       takes=["four_turbo_idle", "four_turbo_mid", "four_turbo_high", "four_turbo_high", "four_turbo_top", "four_turbo_top"]),
    "six_turbo": dict(fires=6, beat=.0, bank=.22, tubes=[(130, 45), (330, 80), (760, 180)], bright=.70, synth=.50,
                      takes=["six_turbo_idle", "six_turbo_mid", "six_turbo_high", "six_turbo_top", "six_turbo_top", "six_turbo_top"]),
    "six_na": dict(fires=6, beat=.0, bank=.16, tubes=[(150, 55), (410, 95), (920, 210)], bright=.75, synth=.50,
                   takes=["six_na_idle", "six_na_idle", "six_na_high", "six_na_high", "six_na_top", "six_na_top"]),
    "rotary": dict(fires=4, beat=.0, bank=.32, tubes=[(140, 35), (480, 80), (1150, 190)], bright=.95, synth=.50,
                   takes=["rotary_idle", "rotary_mid", "rotary_mid", "rotary_high", "rotary_high", "rotary_top"]),
    "v6": dict(fires=6, beat=.05, bank=.14, tubes=[(170, 60), (460, 100), (1250, 260)], bright=.80, synth=.50,
               takes=["v6_idle", "v6_mid", "v6_mid", "v6_high", "v6_high", "v6_top"]),
    "v8": dict(fires=8, beat=.0, bank=.30, tubes=[(150, 50), (390, 90), (1050, 230)], bright=.85, synth=.50,
               takes=["v8_idle", "v8_mid", "v8_mid", "v8_high", "v8_top", "v8_top"]),
    "v12": dict(fires=12, beat=.0, bank=.18, tubes=[(190, 70), (520, 120), (1350, 300)], bright=.75, synth=.50,
                takes=["v12_idle2", "v12_mid", "v12_high", "v12_high2", "v12_high2", "v12_top2"]),
}


def load(name):
    x, r = sf.read(RAW / f"{name}.mp3")
    assert r == RATE
    return x.mean(1) if x.ndim > 1 else x


def note(x, lo=22, hi=420, hop=.05, win=.28):
    """Note perçue à chaque instant : somme d'harmoniques, puis chemin le plus régulier. Rend (instants, Hz)."""
    d, q, size = resample_poly(x, 1, 8), RATE / 8, 1 << 14
    n, step = int(win * q), int(hop * q)
    f, g = np.fft.rfftfreq(size, 1 / q), np.geomspace(lo, hi, 420)
    score = []
    for k in range(0, len(d) - n, step):
        s = np.abs(np.fft.rfft(d[k:k + n] * np.hanning(n), size)) ** .5
        s = np.maximum(s - np.convolve(s, np.ones(150) / 150, "same"), 0)
        at = lambda shift, count: sum(np.interp(g * (h - shift), f, s) * .84 ** (h - 1) for h in range(1, count))
        score.append((at(0, 11) - .5 * at(.5, 9)) / (s.max() * 4 + 1e-9))
    score = np.array(score)
    leap = np.minimum(np.abs(np.subtract.outer(np.arange(420), np.arange(420))) * .02, .8)
    best, back = score[0], []
    for s in score[1:]:
        m = best[:, None] - leap
        back.append(m.argmax(0))
        best = m.max(0) + s
    path = [best.argmax()]
    for b in back[::-1]:
        path.append(b[path[-1]])
    return (np.arange(len(score)) * step + n / 2) / q, g[path[::-1]]


def envelope(x, seconds):
    n = int(seconds * RATE) | 1
    w = np.hanning(n)
    return np.sqrt(np.maximum(fftconvolve(np.pad(x * x, n // 2, "reflect"), w / w.sum(), "valid"), 1e-12))


def steady(name, fires, rpm):
    """Enregistrement redressé : note constante, calée sur l'ordre moteur le plus proche de ce régime."""
    x = load(name)
    t, f = note(x)
    main = np.median(f)
    keep = np.abs(np.log(f / main)) < .16  # seulement le passage où la note est la bonne
    runs = np.split(np.arange(len(f)), np.where(np.diff(keep.astype(int)) != 0)[0] + 1)
    run = max((r for r in runs if keep[r[0]]), key=len)
    a, b = max(t[run[0]] - .1, 0), min(t[run[-1]] + .1, len(x) / RATE)
    smooth = np.convolve(np.pad(np.log(f[run]), 3, "edge"), np.ones(7) / 7, "valid")
    x = x[int(a * RATE):int(b * RATE)]
    turn = rpm / 60
    # Ordres possibles : les explosions, une rangée sur deux, ou leur double
    orders = [fires / 4, fires / 2, fires]
    order = min(orders, key=lambda o: abs(np.log(o * turn / main)))
    speed = order * turn / np.exp(np.interp(np.arange(len(x)) / RATE + a, t[run], smooth))
    phase = np.cumsum(1 / speed)  # instant de sortie de chaque échantillon
    y = np.interp(np.arange(phase[0], phase[-1]), phase, x)
    y /= envelope(y, .25)
    return y, order * turn / main


def explosions(rpm, count, p, rng):
    """Moteur calculé : `count` échantillons, un nombre entier de cycles."""
    cycles = round(count / RATE * rpm / 120)
    n = p["fires"]
    gap = count / (cycles * n)
    uneven = rng.normal(1, .05, n)  # chaque cylindre a son caractère, le même à chaque cycle
    out = np.zeros(count)
    load = np.clip((rpm - 900) / 6300, 0, 1)
    for k in range(cycles * n):
        c = k % n
        at = (k + (p["beat"] if c % 2 else 0)) * gap + rng.normal(0, .010 + .02 * (1 - load)) * gap
        power = uneven[c] * (1 + p["bank"] * (1 if c % 2 else -1) * (1 - .4 * load)) * rng.normal(1, .06)
        i, frac = int(np.floor(at)), at - np.floor(at)
        out[i % count] += power * (1 - frac)
        out[(i + 1) % count] += power * frac
    f = np.fft.rfftfreq(count, 1 / RATE)
    wave = np.fft.rfft(out)
    # Souffle d'une explosion : plus le moteur tourne, plus elle est brève et dure
    cut = (170 + 900 * p["bright"] * (.25 + load)) * (1 + .6 * load)
    burst = 1 / (1 + (f / cut) ** 2) * (f / (f + 25))
    tube = .35 + sum(1 / (1 + ((f - c) / w) ** 2) * g for (c, w), g in zip(p["tubes"], (1.6, 1.3, 1.0, .7)))
    y = np.fft.irfft(wave * burst * tube, count)
    # Souffle d'air haché par les explosions
    air = np.fft.irfft(np.fft.rfft(rng.normal(0, 1, count)) * (f / (f + 400)) / (1 + (f / (1500 + 3500 * load)) ** 2), count)
    beat = np.fft.irfft(np.fft.rfft(np.abs(y)) / (1 + (f / (rpm / 60 * n)) ** 4), count)
    y /= y.std()
    air *= np.maximum(beat, 0) / np.abs(beat).mean()
    return y + air / air.std() * (.10 + .16 * load * p["bright"])


def loop(y, count, period):
    """Boucle de `count` échantillons, la fin fondue dans le début au même point du cycle moteur."""
    fade = int(.35 * RATE)
    need = count + fade
    while len(y) < need + period:  # trop court : on le prolonge par lui-même, en phase
        hop = int(round(int((len(y) - fade) / period) * period))
        w = np.sin(np.linspace(0, np.pi / 2, len(y) - hop)) ** 2
        y = np.r_[y[:hop], y[hop:] * (1 - w) + y[:len(y) - hop] * w, y[len(y) - hop:]]
    w = np.sin(np.linspace(0, np.pi / 2, fade))
    out = y[:count].copy()
    out[:fade] = out[:fade] * w + y[count:count + fade] * w[::-1]
    return out


def bands(x):
    """Énergie par tiers d'octave."""
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    p = np.abs(np.fft.rfft(x)) ** 2
    mids = 1000 * 2 ** (np.arange(-15, 14) / 3)
    return mids, np.array([p[(f >= m / 1.1225) & (f < m * 1.1225)].sum() + 1e-9 for m in mids])


def tilt(x, want, most=9):
    """Rapproche le timbre de `x` de celui de `want`, en décibels bornés."""
    m, have = bands(x)
    gain = np.clip(10 * np.log10(want / want.sum() / (have / have.sum())), -most, most)
    gain = np.convolve(np.pad(gain, 1, "edge"), [.25, .5, .25], "valid")
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (np.interp(np.log(f + 1), np.log(m + 1), gain) / 20), len(x))


def engine(name, p):
    rng = np.random.default_rng(sum(map(ord, name)))
    cycles = [RATE * 120 / rpm for rpm in LEVELS]
    counts = [int(round(round(3.2 * rpm / 120) * c)) for rpm, c in zip(LEVELS, cycles)]
    takes = [steady(t, p["fires"], rpm) for t, rpm in zip(p["takes"], LEVELS)]
    reals = [loop(y, n, c) for (y, _), n, c in zip(takes, counts, cycles)]
    shares = np.log([bands(y)[1] / bands(y)[1].sum() for y in reals])
    # Chaque prise a son micro et sa pièce : on lisse leur timbre d'un palier à l'autre
    for _ in range(3):
        shares = np.array([shares[max(i - 1, 0)] * .25 + shares[i] * .5 + shares[min(i + 1, len(shares) - 1)] * .25 for i in range(len(shares))])
    m = bands(reals[0])[0]
    for i, (rpm, count, real) in enumerate(zip(LEVELS, counts, reals)):
        load = i / (len(LEVELS) - 1)
        synth = explosions(rpm, count, p, rng)
        # Timbre voulu : moitié enregistrement, moitié pente type, qui s'ouvre en montant dans les tours
        slope = 10 ** ((-4.3 + 1.9 * load * (.5 + p["bright"])) * np.maximum(np.log2(m / 220), 0) / 10) / (1 + (60 / m) ** 4)
        target = np.sqrt(np.exp(shares[i]) * slope / slope.sum())
        y = p["synth"] * tilt(synth / synth.std(), target, 14) + (1 - p["synth"]) * tilt(real / real.std(), target, 14)
        y = np.tanh(y / y.std() * .42)  # légère saturation, comme un micro près de l'échappement
        y = np.fft.irfft(np.fft.rfft(y) * (np.fft.rfftfreq(count, 1 / RATE) > 28), count)
        y *= .20 / loudness(y)
        y *= min(1, .97 / np.abs(y).max())
        sf.write(OUT / f"{name}_{i}.ogg", y.astype("float32"), RATE, format="OGG", subtype="VORBIS")
        print(f"{name:12} {rpm:5} tr/min  {p['takes'][i]:18} décalé x{takes[i][1]:.2f}  {count / RATE:.2f} s  crête {np.abs(y).max():.2f}  centre {centre(y):5.0f} Hz")


def loudness(x):
    """Niveau perçu : l'oreille entend mal les graves."""
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    a = f ** 2 * 12194 ** 2 * f ** 2 / ((f ** 2 + 20.6 ** 2) * np.sqrt((f ** 2 + 107.7 ** 2) * (f ** 2 + 737.9 ** 2)) * (f ** 2 + 12194 ** 2)) * 1.2589
    return np.fft.irfft(np.fft.rfft(x) * np.sqrt(a), len(x)).std()  # racine : compromis entre l'oreille et l'énergie


def centre(x):
    p = np.abs(np.fft.rfft(x)) ** 2
    return (p * np.fft.rfftfreq(len(x), 1 / RATE)).sum() / p.sum()


def turbo():
    """Sifflement du compresseur (boucle) et décharge au lâcher des gaz."""
    band = lambda lo, hi: butter(3, [lo, hi], "bandpass", fs=RATE, output="sos")
    count = int(4 * RATE)
    f = np.fft.rfftfreq(count, 1 / RATE)
    t = np.arange(count) / RATE
    air = loop(load("spool_b") / envelope(load("spool_b"), .3), count, 64)
    air = sosfiltfilt(band(1500, 11000), air)
    # Note du compresseur, à peine instable : modulations d'un nombre entier de tours par boucle
    sway = .0035 * np.sin(2 * np.pi * 1.25 * t) + .0025 * np.sin(2 * np.pi * 3.5 * t + 1)
    phase = 2 * np.pi * np.cumsum(3400 * (1 + sway)) / RATE
    phase *= round(phase[-1] / 2 / np.pi) * 2 * np.pi / phase[-1]
    whistle = np.sin(phase) + .22 * np.sin(2 * phase + .7) + .10 * np.sin(phase * .5)
    y = air / air.std() * .55 + whistle / whistle.std() * .45
    y = np.fft.irfft(np.fft.rfft(y) * (f > 700), count)
    sf.write(OUT / "spool.ogg", (y * .16 / y.std()).astype("float32"), RATE, format="OGG", subtype="VORBIS")

    for k, (name, length) in enumerate((("pshh_c", .95), ("pshh_a", .70))):
        x = load(name)
        e = envelope(x, .01)
        x = x[max(int(np.argmax(e > .25 * e.max())) - 60, 0):][:int(length * RATE)]
        t = np.arange(len(x)) / RATE
        x = sosfilt(band(500, 12500), x)
        # Attaque franche, puis la pression retombe et l'air s'assourdit
        dull = sosfilt(butter(2, 2600, fs=RATE, output="sos"), x)
        mix = np.clip(t / length, 0, 1) ** .8
        x = (x * (1 - mix) + dull * 1.5 * mix) * np.minimum(t / .004, 1) * np.exp(-t * 3.2 / length) * np.clip((length - t) / .08, 0, 1)
        sf.write(OUT / f"blowoff_{k}.ogg", (x * .92 / np.abs(x).max()).astype("float32"), RATE, format="OGG", subtype="VORBIS")
        print(f"décharge {k} : {len(x) / RATE:.2f} s")


if __name__ == "__main__":
    wanted = sys.argv[1:] or [*FAMILIES, "turbo"]
    for family in wanted:
        turbo() if family == "turbo" else engine(family, FAMILIES[family])
