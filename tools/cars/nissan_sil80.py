"""Nissan Sil80 : caisse de 180SX, face avant de Silvia S13."""
import car_parts as p
from cars import nissan_180sx as base


def nose(t, v, c):
    f = v["front"]
    p.black(t, f, p.rect(-.80, .560, .80, .690))
    p.headlamp(t, f, [(.36, .572), (.70, .572), (.70, .680), (.36, .680)], [(.425, .626, .040), (.53, .626, .040), (.635, .626, .040)])
    p.pair(t, f, p.rect(.715, .572, .82, .680), p.AMBER, .004)
    f.poly(p.rect(-.335, .585, .335, .668), (34, 36, 40), t.LAMP)
    f.line([(-.33, .626), (.33, .626)], .006, (90, 94, 100), t.LAMP)
    f.disc(0, .626, .030, p.LETTER, t.LAMP)
    f.disc(0, .626, .019, (60, 62, 66), t.LAMP)
    p.black(t, f, p.rect(-.42, .24, .42, .41))
    p.slats(t, f, -.38, .38, (.27, .30, .33, .36), .006, (84, 88, 92))
    p.headlamp(t, f, p.rect(.52, .27, .72, .37), [(.62, .32, .042)])
    t.plate(f, 0, .48)
    for s in p.sides(v):
        s.poly(p.rect(1.91, .572, 2.25, .680), p.AMBER, t.LAMP)


def paint(t, v, c):
    keep, base.nose = base.nose, nose
    base.paint(t, v, c)
    base.nose = keep


K = base.CAR
CAR = dict(
    K, name="SIL80", paint=paint,
    top=[*K["top"][:4], (1.5, .835), (1.92, .765), (2.05, .725)],
    belt=[*K["belt"][:5], (1.5, .82), (1.92, .75), (2.05, .71)],
    nose=[(.15, .03), (.22, .08), (.50, .09), (.54, .05), (.57, .0), (.72, -.015)], bow=(.11, .08))
