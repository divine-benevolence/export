"""Small helpers for the Blender scenes of the films (pip install bpy; no graphics card needed).

    python3 tools/film/shots.py NAME OUTDIR [first last step] [samples]     renders frames of one shot
    python3 tools/film/shots.py --still OUTDIR                              one picture of every shot"""
import math, os, pathlib, random, sys
import bpy
from mathutils import Vector
pi = math.pi; rad = math.radians
def ease(x): x = max(0., min(1., x)); return x * x * (3 - 2 * x)
def lin(h): h = h.lstrip("#"); return tuple(((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in (int(h[i:i + 2], 16) for i in (0, 2, 4)))
def new(w=1280, h=720, bg="#101014", strength=.35, exposure=.45):
    bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.render.engine = "CYCLES"; S.cycles.device = "CPU"; S.cycles.use_denoising = True; S.cycles.max_bounces = 5; S.cycles.diffuse_bounces = 2; S.cycles.glossy_bounces = 3; S.cycles.transmission_bounces = 5
    S.cycles.caustics_reflective = S.cycles.caustics_refractive = False; S.cycles.sample_clamp_indirect = 4; S.render.use_persistent_data = True; S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = .06
    for k, v in (("denoiser", "OPENIMAGEDENOISE"), ("denoising_quality", "FAST"), ("denoising_prefilter", "FAST")):
        try: setattr(S.cycles, k, v)
        except Exception: pass
    S.render.resolution_x, S.render.resolution_y = w, h; S.view_settings.view_transform = "AgX"; S.view_settings.exposure = exposure
    try: S.view_settings.look = "AgX - Medium High Contrast"
    except Exception: pass
    wd = bpy.data.worlds.new("w"); S.world = wd; wd.use_nodes = True; n = wd.node_tree.nodes["Background"]; n.inputs[0].default_value = (*lin(bg), 1); n.inputs[1].default_value = strength; return S
M = {}
def mat(col, rough=.5, metal=0., emit=0., glass=0., coat=0., alpha=1.):
    k = (col, rough, metal, emit, glass, coat, id(bpy.context.scene.world))
    if k in M: return M[k]
    m = bpy.data.materials.new(str(len(M))); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; c = (*lin(col), 1); I = b.inputs; I["Base Color"].default_value = c; I["Roughness"].default_value = rough; I["Metallic"].default_value = metal
    if emit: I["Emission Color"].default_value = c; I["Emission Strength"].default_value = emit
    if glass: I["Transmission Weight"].default_value = glass; I["IOR"].default_value = 1.45
    if coat: I["Coat Weight"].default_value = coat; I["Coat Roughness"].default_value = .1
    M[k] = m; return m
MESH = {}
def _add(kind, key, make, loc, m, rot, scale):
    k = (kind, key, id(bpy.context.scene.world))
    if k not in MESH:
        me = make()
        if me is None: o = bpy.context.object; me = o.data; bpy.data.objects.remove(o)
        MESH[k] = me
    o = bpy.data.objects.new(kind, MESH[k]); bpy.context.collection.objects.link(o); o.location = loc; o.rotation_euler = rot; o.scale = scale
    if not o.data.materials: o.data.materials.append(m)
    o.material_slots[0].link = "OBJECT"; o.material_slots[0].material = m; return o
def box(loc, size, m, rot=(0, 0, 0), bevel=.03):
    """size in metres; the bevel is real and does not stretch"""
    key = (round(size[0], 4), round(size[1], 4), round(size[2], 4), bevel)
    def make():
        import bmesh
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=size, verts=bm.verts)
        if bevel: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bevel, min(size) * .45), segments=3, profile=.5, affect="EDGES")
        me = bpy.data.meshes.new("box"); bm.to_mesh(me); bm.free()
        for f in me.polygons: f.use_smooth = bool(bevel)
        if bevel: me.set_sharp_from_angle(angle=rad(40))
        return me
    return _add("box", key, make, loc, m, rot, (1, 1, 1))
def cyl(loc, r, d, m, rot=(0, 0, 0), v=48, bevel=0.):
    def make():
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d, vertices=v); o = bpy.context.object
        if bevel: mod = o.modifiers.new("b", "BEVEL"); mod.width = bevel; mod.segments = 3; mod.limit_method = "ANGLE"; bpy.ops.object.modifier_apply(modifier="b")
        bpy.ops.object.shade_auto_smooth()
        while o.modifiers: bpy.ops.object.modifier_apply(modifier=o.modifiers[0].name)
    return _add("cyl", (r, d, v, bevel), make, loc, m, rot, (1, 1, 1))
def ball(loc, r, m, seg=32):
    def make(): bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=seg, ring_count=seg // 2); bpy.ops.object.shade_smooth()
    return _add("ball", seg, make, loc, m, (0, 0, 0), (r, r, r))
def ring(loc, R, r, m, rot=(0, 0, 0), seg=96):
    def make(): bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=seg, minor_segments=16); bpy.ops.object.shade_smooth()
    return _add("ring", (R, r, seg), make, loc, m, rot, (1, 1, 1))
def rod(a, b, r, m):
    d = Vector(b) - Vector(a); o = cyl(tuple((Vector(a) + Vector(b)) / 2), 1., 1., m, v=12); o.scale = (r, r, d.length); o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); return o
def poly(pts, d, m, loc=(0, 0, 0), rot=(0, 0, 0), bevel=.01):
    """a flat shape, extruded by d along z"""
    n = len(pts); v = [(x, y, 0) for x, y in pts] + [(x, y, d) for x, y in pts]; f = [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    me = bpy.data.meshes.new("p"); me.from_pydata(v, [], f); me.update(); o = bpy.data.objects.new("poly", me); bpy.context.collection.objects.link(o); o.location = loc; o.rotation_euler = rot; o.data.materials.append(m)
    if bevel: b = o.modifiers.new("b", "BEVEL"); b.width = bevel; b.segments = 2; b.limit_method = "ANGLE"
    return o
def text(loc, body, size, m, rot=(pi / 2, 0, 0), ext=.01, align="CENTER"):
    cu = bpy.data.curves.new("t", "FONT"); cu.body = body; cu.size = size; cu.extrude = ext; cu.align_x = align; cu.align_y = "CENTER"; o = bpy.data.objects.new("t", cu); bpy.context.collection.objects.link(o); o.location = loc; o.rotation_euler = rot; cu.materials.append(m); return o
def area(loc, to, size, energy, col="#FFFFFF"):
    l = bpy.data.lights.new("a", "AREA"); l.size = size; l.energy = energy; l.color = lin(col); o = bpy.data.objects.new("a", l); bpy.context.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
def spot(loc, to, energy, ang=40, col="#FFFFFF", soft=.3):
    l = bpy.data.lights.new("s", "SPOT"); l.energy = energy; l.spot_size = rad(ang); l.spot_blend = .6; l.shadow_soft_size = soft; l.color = lin(col); o = bpy.data.objects.new("s", l); bpy.context.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o
class Cam:
    def __init__(s, lens=50, fstop=0.): d = bpy.data.cameras.new("c"); d.lens = lens; s.o = bpy.data.objects.new("c", d); bpy.context.collection.objects.link(s.o); bpy.context.scene.camera = s.o; s.f = fstop
    def at(s, p, to, focus=None):
        s.o.location = p; s.o.rotation_euler = (Vector(to) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
        if s.f: s.o.data.dof.use_dof = True; s.o.data.dof.aperture_fstop = s.f; s.o.data.dof.focus_distance = (Vector(focus or to) - Vector(p)).length
def mix(a, b, t): return tuple(x + (y - x) * t for x, y in zip(a, b))
def render(path, spp=8): S = bpy.context.scene; S.cycles.samples = spp; S.render.resolution_percentage = int(os.environ.get("FILM_SCALE", 80)); S.render.image_settings.file_format = "JPEG"; S.render.image_settings.quality = 94; S.render.filepath = str(path); bpy.ops.render.render(write_still=True)
import os
def main(shots, seconds=4.5, fps=10):
    """a shot is a function that builds its scene and returns update(t), t from 0 to 1.
    FILM_FINE=1 renders the frames in between as well: for shots in which things move too fast to be interpolated"""
    if sys.argv[1] == "--still":
        out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); want = sys.argv[4:] or list(shots)
        for k in want: M.clear(); MESH.clear(); shots[k]()(float(sys.argv[3]) if len(sys.argv) > 3 else .6); render(out / f"{k}.jpg", 8)
        return
    k, out = sys.argv[1], pathlib.Path(sys.argv[2]); n = int(seconds * fps); n = 2 * n - 1 if os.environ.get("FILM_FINE") else n; a, b, st = (int(v) for v in (sys.argv[3:6] or (0, n, 1))); out.mkdir(parents=True, exist_ok=True); up = shots[k]()
    for i in range(a, min(b, n), st):
        f = out / f"{i:04d}.jpg"
        if not f.exists(): up(i / (n - 1)); render(f, 8)
