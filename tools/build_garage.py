"""Modélise le garage dans Blender, exporte garage.mesh et rend le panorama garage_env.jpg (reflets).
Usage : blender -b --factory-startup --python tools/build_garage.py"""
import math
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from meshfile import Mesh  # noqa: E402

CONCRETE, METAL, PLAIN, ADS = 0, 1, 2, 4
PLASTIC, GLOW, STEEL, FLOOR = 10, 4, 2, 12
Y0 = -0.352  # même sol que les voitures
X, Z, H = 6.5, 7.5, 4.2
mesh = Mesh()
bpy.ops.wm.read_factory_settings(use_empty=True)


def box(c, half, color, mat=0, tex=PLAIN, uvscale=None, yaw=0.0):
    c = (c[0], c[1] + Y0, c[2])
    mesh.box(tex, c, half, yaw, color, mat, uvscale)
    bpy.ops.mesh.primitive_cube_add(size=2, location=(c[0], -c[2], c[1]), rotation=(0, 0, yaw))
    o = bpy.context.object
    o.scale = (half[0], half[2], half[1])
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    base = color if tex == PLAIN else (.45, .44, .42)
    b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Roughness"].default_value = .25 if mat == FLOOR else .6
    if mat == GLOW:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = 14
    o.data.materials.append(m)


box((0, -.05, 0), (X, .05, Z), (.42, .43, .45), FLOOR, CONCRETE, 3)
box((0, H + .05, 0), (X, .05, Z), (.30, .31, .33), 0, CONCRETE, 3)
for s in (1, -1):
    box((s * (X + .05), H / 2, 0), (.05, H / 2, Z), (.74, .76, .80), 0)
    box((s * (X - .01), 1.15, 0), (.012, .12, Z), (.02, .08, .42), 0)
    box((s * (X - .01), .93, 0), (.012, .04, Z), (.85, .60, .05), 0)
box((0, H / 2, -Z - .05), (X, H / 2, .05), (.74, .76, .80), 0)
box((0, H / 2, Z + .05), (X, H / 2, .05), (.74, .76, .80), 0)
box((0, 1.6, Z - .02), (2.6, 1.6, .03), (.75, .77, .80), 2, METAL, 1.5)  # porte roulante
for s in (1, -1):
    box((s * 2.68, 1.65, Z - .05), (.08, 1.65, .08), (.85, .60, .05))
box((0, 3.32, Z - .05), (2.76, .08, .08), (.85, .60, .05))
for x in (-3.2, 0, 3.2):  # rampes lumineuses
    for z in (-4.2, 0, 4.2):
        box((x, H - .28, z), (.14, .03, 1.5), (1.0, .97, .92), GLOW)
        box((x, H - .20, z), (.20, .05, 1.6), (.15, .15, .16), 2)
for x in (-4, 0, 4):
    box((x, H - .06, 0), (.08, .10, Z), (.12, .12, .13), 2)
# Établi, servante, étagère
box((-X + .45, .90, -3.2), (.42, .035, 1.8), (.45, .28, .13))
for z in (-4.9, -1.5):
    for x in (-X + .12, -X + .78):
        box((x, .43, z), (.035, .43, .035), (.12, .12, .13), 2)
box((-X + .03, 1.85, -3.2), (.02, .55, 1.7), (.06, .07, .09))
for i in range(11):
    box((-X + .06, 1.75 + .25 * (i % 2), -4.6 + i * .28), (.012, .10 + .05 * (i % 3), .02), (.7, .7, .72), 9)
for k in range(5):
    box((-X + .40, .16 + k * .16, .2), (.32, .072, .42), (.62, .03, .03), 2)
    box((-X + .73, .20 + k * .16, .2), (.012, .012, .30), (.8, .8, .82), 9)
box((-X + .40, .86, .2), (.34, .02, .44), (.05, .05, .055))
for y in (.35, 1.25, 2.15):
    box((X - .35, y, -3), (.32, .02, 1.9), (.35, .36, .38), 2)
    for i in range(4):
        z = -4.4 + i * .9
        hue = ((.75, .55, .05), (.05, .15, .5), (.55, .05, .05), (.1, .1, .11))[(i + int(y * 3)) % 4]
        box((X - .35, y + .17, z), (.16, .15, .22 + .05 * (i % 2)), hue)
for z in (-4.95, -1.05):
    for x in (X - .64, X - .06):
        box((x, 1.2, z), (.025, 1.2, .025), (.2, .2, .22), 2)


def tyre_stack(x, z, n):
    for k in range(n):
        for a in range(10):
            t = a * math.tau / 10
            box((x + .23 * math.cos(t), .11 + k * .215, z + .23 * math.sin(t)), (.085, .10, .115), (.025, .025, .028), 3, yaw=-t)


tyre_stack(X - .6, .6, 4)
tyre_stack(X - .6, 1.4, 3)
tyre_stack(-X + .6, 2.0, 4)
# Marquage au sol et enseignes
for s in (1, -1):
    box((s * 1.75, .002, 0), (.04, .002, 3.1), (.80, .58, .05), 0)
    box((0, .002, s * 3.1), (1.75, .002, .04), (.80, .58, .05), 0)
for s in (1, -1):
    row = 0 if s > 0 else 7
    x = s * (X - .03)
    y0, y1 = 2.35 + Y0, 3.05 + Y0
    if s > 0:
        z0, z1 = 1.0, 5.8
    else:
        z0, z1 = 5.8, 1.0
    mesh.quad(ADS, (x, y0, z0), (x, y0, z1), (x, y1, z1), (x, y1, z0),
              ((0, (row + .94) / 8), (1, (row + .94) / 8), (1, (row + .02) / 8), (0, (row + .02) / 8)), n=(-s, 0, 0))
mesh.write(HERE.parent / "assets/models/garage.mesh")

s = bpy.context.scene
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
s.collection.objects.link(cam)
s.camera = cam
s.render.engine = "CYCLES"
cam.data.type = "PANO"
cam.data.panorama_type = "EQUIRECTANGULAR"
cam.location = (0, 0, 1.0 + Y0)
# Le shader lit u = atan2(z, x) / 2pi + 0.5 : le centre de l'image doit regarder +x
cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
s.cycles.samples = 96
s.cycles.use_denoising = True
s.render.resolution_x, s.render.resolution_y = 2048, 1024
s.view_settings.view_transform = "Standard"
s.render.image_settings.file_format = "JPEG"
s.render.filepath = str(HERE.parent / "assets/textures/garage_env.jpg")
bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "data/garage.blend"))
