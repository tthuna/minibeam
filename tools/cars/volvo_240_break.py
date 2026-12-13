"""Volvo 240 Turbo break, 1982-1985."""
import car_parts as p
from cars import volvo_240 as sedan


def details(b, c):
    sedan.details(b, c)
    for s in (1, -1):  # barres de toit
        b.rbox("barre", (s * .52, 1.428, -.75), (.026, .022, 1.75), b.CHROME, (.6, .61, .63), .008)
        for z in (-1.50, -.75, .02):
            b.rbox("barre_pied", (s * .52, 1.404, z), (.030, .050, .06), b.PLASTIC, b.DARK, .005)
    b.rbox("essuie_arriere", (.12, 1.03, -2.085), (.46, .012, .012), b.PLASTIC, b.DARK, 0)


def lights(t, v, c):
    r = v["rear"]
    p.hatch(t, v, 1.01, .60, 1.30, .54)
    p.cells(t, r, [(.69, .58, .82, .66, p.REVERSE), (.69, .67, .82, .76, p.RED), (.69, .77, .82, .85, p.AMBER), (.69, .86, .82, .95, p.RED)])
    p.black(t, r, p.rect(-.31, .62, .31, .755), (28, 28, 31))
    t.plate(r, 0, .685)
    r.text(-.42, .88, "VOLVO", .046, p.LETTER)
    r.text(.38, .88, "240 TURBO", .042, p.LETTER)
    for s in p.sides(v):
        s.poly(p.rect(-2.00, .58, -2.25, .95), p.RED, t.LAMP)


def paint(t, v, c):
    keep, sedan.lights = sedan.lights, lights
    sedan.paint(t, v, c)
    sedan.lights = keep


CAR = dict(
    sedan.CAR,
    top=[(-2.08, .955), (-1.3, .975), *sedan.CAR["top"][3:]],
    belt=[(-2.08, .94), (-1.3, .955), *sedan.CAR["belt"][3:]],
    roof=[(-2.085, .90), (-2.06, 1.0), (-1.93, 1.30), (-1.86, 1.365), (-1.0, 1.40), (-.3, 1.405), (.12, 1.390), (.28, 1.335), (.96, .95), (1.02, .91)],
    cabin_base=[(-2.085, .715), (-1.1, .75), (.3, .765), (1.02, .73)], cabin_roof=.615,
    windows=[sedan.CAR["windows"][0], [(-.30, .975), (-.30, 1.31), (-.92, 1.305), (-.92, .98)], [(-.99, .98), (-.99, 1.305), (-1.76, 1.28), (-1.86, .985)]],
    rear_glass=[(-2.04, .60), (-1.95, .55)],
    doors=[sedan.CAR["doors"][0], [(-.265, .25), (-.265, 1.345), (-.95, 1.335), (-.955, .80), (-.86, .25)]],
    trunk=[(-1.93, .56), (-2.05, .60)], details=details, paint=paint)
