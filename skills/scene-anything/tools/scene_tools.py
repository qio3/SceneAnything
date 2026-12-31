"""Inside Blender:  blender -b scene.blend --python scene_tools.py -- <what> <run> [...]     (or the project's own queueing launcher in front)

  cameras <run> [--save out.blend]             camera "FilmCam" keyed on every frame from cameras.json (needs `world` done), size, lens, time
  silhouettes <run> <frames 1,30,72>           which thing owns every pixel: ids/f_0001.png + ids/legend.json, built/<thing>/f_0001.png for level.py. Thing = custom property "thing", else the object's name
  render <run> <dir> <frames> [--samples 64] [--linear]   pictures at the film's cameras, <dir>/f_0001.png; --linear also the light itself, f_0001.npy
  audit <run> [--against audit.json]           counts of what cannot be: writes audit.json; --leafy wood,verge: components of leaves and needles, open by nature; with --against exit code 1 when any kind has grown
What an object says about itself (custom properties, set by its generator): component (else its top collection), thing, support ("ground", "water", or the name of what holds it), inferred (true), light (true for a real luminaire), moves (true)."""
import bpy, json, math, os, sys
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

A = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
opt = lambda k, d=None: A[A.index(k) + 1] if k in A else d
sc = bpy.context.scene
def meshes(): return [o for o in sc.objects if o.type == "MESH" and not o.hide_render and len(o.data.polygons)]
def comp(o):
    if o.get("component"): return o["component"]
    c = o.users_collection[0] if o.users_collection else None
    up = {k.name: p for p in bpy.data.collections for k in p.children}
    while c and c.name in up: c = up[c.name]
    return c.name if c and c != sc.collection else o.name
def number(n): return int("".join(q for q in n if q.isdigit()))

def cameras(run):
    c = json.load(open(run + "/cameras.json")); t = json.load(open(run + "/times.json")); assert c.get("metres"), "cameras.py world first"
    if not bpy.data.filepath:                                                                           # Blender's own first scene: its cube, and a lamp of 1000 W that nobody asked for
        for n in ("Cube", "Light", "Camera"):
            if n in bpy.data.objects: bpy.data.objects.remove(bpy.data.objects[n])
    d = bpy.data.cameras.get("FilmCam") or bpy.data.cameras.new("FilmCam"); o = bpy.data.objects.get("FilmCam") or bpy.data.objects.new("FilmCam", d)
    if o.name not in sc.collection.all_objects: sc.collection.objects.link(o)
    d.sensor_fit = "HORIZONTAL"; d.sensor_width = 36.0; d.lens = c["f"] / c["w"] * 36.0; d.shift_x = -(c["cx"] - c["w"] / 2) / c["w"]; d.shift_y = (c["cy"] - c["h"] / 2) / c["w"]; o.rotation_mode = "QUATERNION"; last = None
    for f in c["frames"]:
        l, q, _ = Matrix(f["blender"]).decompose(); q = -q if last and q.dot(last) < 0 else q; last = q; o.location = l; o.rotation_quaternion = q; n = number(f["name"]); o.keyframe_insert("location", frame=n); o.keyframe_insert("rotation_quaternion", frame=n)
    ts = [t["times"][f["name"]] for f in c["frames"]]; sc.camera = o; sc.frame_start, sc.frame_end = number(c["frames"][0]["name"]), number(c["frames"][-1]["name"]); sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = c["w"], c["h"], 100; sc.render.fps = max(1, round((len(ts) - 1) / (ts[-1] - ts[0]))) if len(ts) > 1 else 24
    if opt("--save"): bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(opt("--save")))
    print("TOOL FilmCam: %d frames, lens %.1f mm" % (len(ts), d.lens))

def gpu():
    sc.render.engine = "CYCLES"; p = bpy.context.preferences.addons["cycles"].preferences
    for k in ("OPTIX", "CUDA", "HIP", "METAL"):
        try: p.compute_device_type = k; p.get_devices()
        except TypeError: continue
        if any(d.type == k for d in p.devices): [setattr(d, "use", d.type == k) for d in p.devices]; sc.cycles.device = "GPU"; return

def pictures(run, out, fr):
    gpu(); sc.cycles.samples = int(opt("--samples", 64)); sc.cycles.use_denoising = True; os.makedirs(out, exist_ok=True)
    for f in fr:
        sc.frame_set(f); sc.render.image_settings.file_format = "PNG"; sc.render.filepath = os.path.abspath("%s/f_%04d.png" % (out, f)); bpy.ops.render.render(write_still=True)
        if "--linear" in A:
            s = sc.render.image_settings; s.file_format = "OPEN_EXR"; s.color_depth = "32"; e = os.path.abspath("%s/f_%04d.exr" % (out, f)); bpy.data.images["Render Result"].save_render(e); im = bpy.data.images.load(e); im.colorspace_settings.name = "Non-Color"; w, h = im.size
            a = np.zeros(w * h * im.channels, np.float32); im.pixels.foreach_get(a); np.save(e[:-4] + ".npy", a.reshape(h, w, im.channels)[::-1, :, :3].astype(np.float16)); bpy.data.images.remove(im); os.remove(e)
    print("TOOL rendered", len(fr))

def silhouettes(run, fr):
    things = sorted({str(o.get("thing") or o.name) for o in meshes()}); code = {n: i + 1 for i, n in enumerate(things)}; col = lambda i: ((i % 32) * 8 + 4, (i // 32 % 32) * 8 + 4, (i // 1024 % 32) * 8 + 4)
    lin = lambda v: v / 255 / 12.92 if v / 255 <= 0.04045 else ((v / 255 + 0.055) / 1.055) ** 2.4
    for o in meshes(): o.color = (*[lin(v) for v in col(code[str(o.get("thing") or o.name)])], 1)
    s = sc.display.shading; sc.render.engine = "BLENDER_WORKBENCH"; s.light = "FLAT"; s.color_type = "OBJECT"; s.show_shadows = s.show_cavity = s.show_object_outline = s.show_specular_highlight = False; sc.display.render_aa = "OFF"; sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"; sc.view_settings.exposure = 0; sc.view_settings.gamma = 1; sc.render.film_transparent = True; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"; sc.render.use_compositing = False; os.makedirs(run + "/ids", exist_ok=True); json.dump(code, open(run + "/ids/legend.json", "w"), indent=0)
    for f in fr:
        sc.frame_set(f); p = os.path.abspath("%s/ids/f_%04d.png" % (run, f)); sc.render.filepath = p; bpy.ops.render.render(write_still=True); im = bpy.data.images.load(p); im.colorspace_settings.name = "Non-Color"; w, h = im.size; a = np.zeros(w * h * 4, np.float32); im.pixels.foreach_get(a); a = np.rint(a.reshape(h, w, 4)[::-1] * 255).astype(int); bpy.data.images.remove(im); q = a[..., :3] // 8; ids = np.where(a[..., 3] > 127, q[..., 0] + 32 * q[..., 1] + 1024 * q[..., 2], 0)
        for n, i in code.items():
            m = ids == i
            if m.any():
                d = "%s/built/%s" % (run, n); os.makedirs(d, exist_ok=True); g = bpy.data.images.new("m", w, h); g.pixels.foreach_set(np.repeat(m[::-1].astype(np.float32).ravel(), 4)); g.filepath_raw = os.path.abspath("%s/f_%04d.png" % (d, f)); g.file_format = "PNG"; g.save(); bpy.data.images.remove(g)
    print("TOOL silhouettes of %d things in %d frames" % (len(things), len(fr)))

def audit(run):
    dg = bpy.context.evaluated_depsgraph_get(); sc.frame_set(sc.frame_start); F = {k: [] for k in ("floats", "sinks_in", "glows", "stray_light", "paint", "footage", "nameless", "open_mesh", "no_support")}; T = {}; green = set((opt("--leafy") or "").split(",")) - {""}; leafy = lambda o: bool(o.get("leafy")) or comp(o) in green; wet = lambda o: any(m and "glass" in m.name.lower() for m in o.data.materials); sea = lambda o: any(m and any(w in m.name.lower() for w in ("water", "sea", "river")) for m in o.data.materials)
    F["stray_light"] += ["%s %s %g W" % (o.name, o.data.type, o.data.energy) for o in sc.objects if o.type == "LIGHT" and not o.hide_render and not (o.get("light") or o.get("component"))]
    for o in meshes():
        e = o.evaluated_get(dg); m = e.to_mesh(); m.calc_loop_triangles(); M = np.array(o.matrix_world); v = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", v); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; t = np.empty(len(m.loop_triangles) * 3, int); m.loop_triangles.foreach_get("vertices", t); t = t.reshape(-1, 3); ed = np.sort(np.array([q.vertices[:] for q in m.edges]), 1) if len(m.edges) < 400000 else None
        if ed is not None and not o.get("flat"): l = np.empty(len(m.loops), int); m.loops.foreach_get("edge_index", l); n = np.bincount(l, minlength=len(m.edges)); b = n == 1; z = np.array([q.co.z for q in m.vertices]) if b.any() else None
        if ed is not None and not o.get("flat") and not leafy(o) and b.mean() > 0.02 and not (z[np.array([q.vertices[:] for q in m.edges])[b]].max(1) < z.min() + 0.02 * max(np.ptp(z), 1e-6)).all(): F["open_mesh"].append(o.name)            # open below, where it stands on something, is allowed
        T[o.name] = (o, v, t, BVHTree.FromPolygons(v.tolist(), t.tolist(), epsilon=0.0), v.min(0), v.max(0)); e.to_mesh_clear()
        if o.name.split(".")[0] in ("Cube", "Plane", "Cylinder", "Cone", "Sphere", "Icosphere", "Torus", "Mesh", "Object", "Grid", "Circle"): F["nameless"].append(o.name)
        if not o.get("support"): F["no_support"].append(o.name)
    names = list(T); low = np.array([T[n][4] for n in names]); hi = np.array([T[n][5] for n in names])
    for n, (o, v, t, bvh, lo, up) in T.items():                                                         # what holds it: the first thing below its lowest points, or the named support
        s = o.get("support")
        if s == "water": k = [i for i in range(len(names)) if sea(T[names[i]][0])]; k and lo[2] > max(hi[i][2] for i in k) + 0.1 and F["floats"].append("%s: %.0f cm over the water" % (n, 100 * (lo[2] - max(hi[i][2] for i in k)))); continue
        if s in ("none", "world") or (up - lo)[:2].max() > 60: continue
        if s and s != "ground" and s in T:
            k = v[np.linspace(0, len(v) - 1, min(len(v), 1500)).astype(int)]; b = T[s][3]; d = min((q[3] for q in (b.find_nearest(Vector(p), 0.5) for p in k) if q[3] is not None), default=9.0); d = 0.0 if bvh.overlap(b) else d
            if d > 0.03: F["floats"].append("%s: %.0f cm from %s" % (n, 100 * d, s))
            continue
        k = v[v[:, 2] < lo[2] + max(0.01, 0.02 * (up - lo)[2])]; k = k[np.linspace(0, len(k) - 1, min(len(k), 60)).astype(int)]; gap = []; near = [i for i in range(len(names)) if names[i] != n and not wet(T[names[i]][0]) and (low[i][:2] <= up[:2] + 0.02).all() and (hi[i][:2] >= lo[:2] - 0.02).all() and low[i][2] < lo[2] + 0.05]
        for p in k:
            g = [q[3] for q in (T[names[i]][3].ray_cast(Vector(p) + Vector((0, 0, 0.05)), Vector((0, 0, -1))) for i in near) if q[3] is not None]; gap.append(min(g) - 0.05 if g else 9.0)
        touch = False
        if np.median(gap) > 0.03:                                                                       # hung or bolted on from the side: 1 cm to anything solid
            q = [Vector(p) for p in v[np.linspace(0, len(v) - 1, min(len(v), 300)).astype(int)]]
            for i in range(len(names)):
                N = names[i]
                if N == n or (low[i] > up + 0.01).any() or (hi[i] < lo - 0.01).any() or wet(T[N][0]): continue
                w = T[N][1]; touch = bool(bvh.overlap(T[N][3])) or any(T[N][3].find_nearest(p, 0.01)[0] for p in q) or any(bvh.find_nearest(Vector(p), 0.01)[0] for p in w[np.linspace(0, len(w) - 1, min(len(w), 300)).astype(int)])
                if touch: break
        if np.median(gap) > 0.03 and not touch: F["floats"].append("%s: %s over what is below" % (n, "%.0f cm" % (100 * np.median(gap)) if np.median(gap) < 9 else "nothing"))
    own, inst = {}, 0; tris = sum(len(T[n][2]) for n in names)                                         # what geometry nodes or collections place: counted, and a sample of 400 asked whether it stands
    places = [(q.object.original.name, q.matrix_world.copy()) for q in dg.object_instances if q.is_instance and q.object.type == "MESH"]; inst = len(places)              # q.object lives only inside this loop: names and matrices, nothing else
    for n in {q[0] for q in places}:
        e = bpy.data.objects[n].evaluated_get(dg); m = e.to_mesh(); own[n] = (min((v.co.copy() for v in m.vertices), key=lambda v: v.z) if len(m.vertices) else Vector(), sum(len(p.vertices) - 2 for p in m.polygons)); e.to_mesh_clear()
    tris += sum(own[n][1] for n, _ in places)
    high = []
    for n, M4 in [places[i] for i in np.linspace(0, inst - 1, min(inst, 400)).astype(int)] if inst else []:
        p = M4 @ own[n][0]; g = [t[3] for t in (T[names[i]][3].ray_cast(p + Vector((0, 0, 1.0)), Vector((0, 0, -1))) for i in range(len(names)) if (low[i][:2] <= np.array(p[:2])).all() and (hi[i][:2] >= np.array(p[:2])).all()) if t[3] is not None]; buried = not g and any(t[3] is not None and t[3] < 8 for t in (T[names[i]][3].ray_cast(p, Vector((0, 0, 1.0))) for i in range(len(names)) if (low[i][:2] <= np.array(p[:2])).all() and (hi[i][:2] >= np.array(p[:2])).all())); (min(g) - 1.0 if g else 0.0 if buried else 9.0) > 0.3 and high.append(n)
    if high: F["floats"].append("of 400 instances looked at %d stand over 30 cm above the ground: %s" % (len(high), ", ".join(sorted(set(high))[:3])))
    print("TOOL %.2f million triangles with %d instances" % (tris / 1e6, inst))
    for i, a in enumerate(names):
        for j in np.flatnonzero((low[i + 1:] <= hi[i]).all(1) & (hi[i + 1:] >= low[i]).all(1)) + i + 1:
            b = names[j]; oa, ob = T[a][0], T[b][0]
            if comp(oa) == comp(ob) or oa.get("support") == b or ob.get("support") == a or max((hi[i] - low[i])[:2].max(), (hi[j] - low[j])[:2].max()) > 60: continue
            k = len(T[a][3].overlap(T[b][3])); k > 24 and F["sinks_in"].append("%s / %s: %d triangle pairs" % (a, b, k))
    for m in bpy.data.materials:
        us = [o for o in meshes() if m.name in [q.name for q in o.data.materials if q]]
        if not us or not m.node_tree: continue
        for q in m.node_tree.nodes:
            if q.type == "BSDF_PRINCIPLED":
                c, s = q.inputs["Base Color"], q.inputs["Emission Strength"]; e = q.inputs["Emission Color"]
                if (s.is_linked or s.default_value > 0) and (e.is_linked or max(e.default_value[:3]) > 0) and not all(o.get("light") for o in us): F["glows"].append(m.name)
                if not c.is_linked and q.inputs["Metallic"].default_value < 0.5 and q.inputs["Transmission Weight"].default_value < 0.5 and not 0.02 <= sum(c.default_value[k] * w for k, w in enumerate((0.2126, 0.7152, 0.0722))) <= 1: F["paint"].append("%s: albedo %.3f" % (m.name, sum(c.default_value[k] * w for k, w in enumerate((0.2126, 0.7152, 0.0722)))))
            elif q.type == "EMISSION" and not all(o.get("light") for o in us): F["glows"].append(m.name)
            elif q.type == "TEX_IMAGE" and q.image and os.path.abspath(run).lower().replace("\\", "/") in bpy.path.abspath(q.image.filepath).lower().replace("\\", "/") and any(d in q.image.filepath.replace("\\", "/") for d in ("frames/", "regions/", "masks/")): F["footage"].append("%s uses %s" % (m.name, q.image.filepath))
    world = [q.image.filepath for q in (sc.world.node_tree.nodes if sc.world and sc.world.node_tree else []) if q.type in ("TEX_ENVIRONMENT", "TEX_IMAGE") and q.image and "frames" in q.image.filepath]; F["footage"] += ["sky uses " + w for w in world]
    inf = [n for n in names if T[n][0].get("inferred")]; print("TOOL audit of %d objects, %d components, %d of them marked inferred" % (len(names), len({comp(T[n][0]) for n in names}), len(inf))); out = {k: len(v) for k, v in F.items()}; old = json.load(open(opt("--against")))["counts"] if opt("--against") else None; bad = False
    for k, v in F.items(): worse = old is not None and out[k] > old.get(k, 0); bad |= worse; print("TOOL %-10s %4d%s  %s" % (k, len(v), "  WAS %d: WORSE" % old[k] if worse else "", "; ".join(v[:6])))
    json.dump(dict(counts=out, found=F), open(run + "/audit.json", "w"), indent=1); print("TOOL " + ("REJECT: more findings than the accepted scene" if bad else "audit done")); sys.stdout.flush(); bad and os._exit(1)

if A:
    fr = lambda s: [int(q) for q in s.split(",")]
    if A[0] == "cameras": cameras(A[1])
    elif A[0] == "silhouettes": silhouettes(A[1], fr(A[2]))
    elif A[0] == "render": pictures(A[1], A[2], fr(A[3]))
    elif A[0] == "audit": audit(A[1])
