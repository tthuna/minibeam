"""Rend un arbre Poly Haven (CC0) en vignette transparente 512x512.
Usage : blender -b --disable-autoexec arbre.blend --python tools/render_tree.py -- sortie.png"""
import sys
import bpy
from mathutils import Vector

s = bpy.context.scene
trees = [o for o in s.objects if o.type == "MESH"]
print("OBJETS", [(o.name, tuple(round(v, 1) for v in o.dimensions)) for o in trees])
keep = max((o for o in trees if "LOD1" not in o.name and "LOD2" not in o.name), key=lambda o: o.dimensions.z)
for o in list(s.objects):
    if o.type in ("LIGHT", "CAMERA") or (o.type == "MESH" and o is not keep):
        o.hide_render = True
keep.hide_render = False
pts = [keep.matrix_world @ Vector(c) for c in keep.bound_box]
lo = Vector(min(p[i] for p in pts) for i in range(3))
hi = Vector(max(p[i] for p in pts) for i in range(3))
size = max(hi.x - lo.x, hi.z - lo.z)
cam = bpy.data.objects.new("vue", bpy.data.cameras.new("vue"))
s.collection.objects.link(cam)
cam.data.type = "ORTHO"
cam.data.ortho_scale = size
cam.data.clip_end = 500
cam.location = ((lo.x + hi.x) / 2, lo.y - 50, lo.z + size / 2)
cam.rotation_euler = (1.5707963, 0, 0)
s.camera = cam
sun = bpy.data.objects.new("soleil", bpy.data.lights.new("soleil", "SUN"))
sun.data.energy = 2.0
sun.rotation_euler = (0.7, 0.3, 0)
s.collection.objects.link(sun)
w = bpy.data.worlds.new("w")
w.use_nodes = True
next(n for n in w.node_tree.nodes if n.type == "BACKGROUND").inputs[0].default_value = (1, 1, 1, 1)
s.world = w
s.render.engine = "CYCLES"
s.cycles.samples = 48
s.render.film_transparent = True
s.render.resolution_x = s.render.resolution_y = 512
s.render.resolution_percentage = 100
s.view_settings.view_transform = "Standard"
s.view_settings.look = "None"
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGBA"
s.render.filepath = sys.argv[sys.argv.index("--") + 1]
bpy.ops.render.render(write_still=True)
