"""Cameras of a clip, checked before anything is built on them. Needs pycolmap (pip install pycolmap).

  cameras.py frames <clip> <run> [--step 1] [--from s --to s]     run/frames/f_0001.png ... with times.json; says where cuts are: one run = one shot
  cameras.py solve <run> [--focal px | --scan 50,60,70,80] [--masks DIR]               run/cameras.json + points.npz. DIR/f_0001.png: black = leave out (people, cars, water, sky).
                                                                  --scan: angles of view in degrees to try on the same matches (drone or car going straight, small parallax)
                                                                  --straight: drone or car going straight ahead or back; starts from two far frames, --focal is only the first guess, no --scan needed
  cameras.py world <run> --ground "30:200,470;30:700,430;1:90,500" --size "door stands 2.0 30:441,381 30:441,226" --size "slab lies .6 12:80,500 12:160,498"
                                                                  gravity from upright lines, ground to z = 0, metres from TWO things of known size
  cameras.py crop <run> 1:250,460,190,130 [...]                   piece of a frame enlarged, with the pixel numbers on its edges (x,y,width,height): to read ends of sizes from
  cameras.py measure <run> <stands|lies|face|seen> 1:x,y 1:x,y     a length in space, before `world` in units of the solver
  cameras.py check <run>                                          the gate: numbers and check.jpg (grid of the ground and uprights drawn into the frames)
  cameras.py sun <run> "30:foot 30:top 30:shadow" [...]           direction of the sun from upright things: foot, top, and where the shadow of the top falls on level ground
A size: name, how it is seen, metres, two ends as frame:x,y. stands = first end on the ground, the other straight above it (door, post, barrel, man);
lies = both ends on the ground (kerb, paving, width of a lane); face = both on a flat surface with texture (window, brick courses); seen = any two places with solved points beside them (hillside).
--ground: three points or more, spread wide, each with texture round it (solved points): they give zero and show a slope. Landscape: on the water line, that level is zero, judge check.jpg there; --horizon "1:0,130,1279,128;48:..." instead of upright lines.
world always starts from what solve has written (cameras_solved.json); scale_log.txt keeps every size tried. Masks come later (masks.py): solve without them first, with --masks again if things move or check fails.
Pixels are x,y in the frames. cameras.json: K, and for every frame R, t (OpenCV, world to camera) and `blender` (matrix_world, z up)."""
import json, os, subprocess, sys
import numpy as np

THREADS = max(2, (os.cpu_count() or 4) - 2)
def opt(a, k, d=None): return a[a.index(k) + 1] if k in a else d
def opts(a, k): return [a[i + 1] for i, x in enumerate(a) if x == k]
def load(run): c = json.load(open(run + "/cameras.json")); [f.update(R=np.array(f["R"]), t=np.array(f["t"])) for f in c["frames"]]; return c, np.load(run + "/points.npz")
def save(run, c):
    flip = np.diag([1.0, -1.0, -1.0]); out = dict(c, frames=[])
    for f in c["frames"]:
        R, t = np.asarray(f["R"]), np.asarray(f["t"]); M = np.eye(4); M[:3, :3] = R.T @ flip; M[:3, 3] = -R.T @ t; out["frames"].append(dict(f, R=R.tolist(), t=t.tolist(), blender=M.tolist()))
    json.dump(out, open(run + "/cameras.json", "w"))

def frames(a):
    import cv2
    clip, run = a[:2]; os.makedirs(run + "/frames", exist_ok=True); v = cv2.VideoCapture(clip); fps = v.get(5); step = int(opt(a, "--step", 1)); t0, t1 = float(opt(a, "--from", 0)), float(opt(a, "--to", 1e9)); n = k = 0; times, last, cuts = {}, None, []
    while True:
        ok, im = v.read()
        if not ok: break
        t = k / fps; k += 1
        if t < t0 or t > t1 or (k - 1) % step: continue
        n += 1; name = "f_%04d" % n; cv2.imwrite("%s/frames/%s.png" % (run, name), im); times[name] = t; h = cv2.calcHist([cv2.resize(im, (160, 90))], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3); h = cv2.normalize(h, h, 1, 0, cv2.NORM_L1)
        if last is not None and cv2.compareHist(last, h, cv2.HISTCMP_BHATTACHARYYA) > 0.45: cuts.append("%.2f s" % t)
        last = h
    json.dump(dict(fps=fps, times=times), open(run + "/times.json", "w")); print("%d frames of %d x %d, %.2f a second. Cuts: %s" % (n, im.shape[1] if im is not None else v.get(3), im.shape[0] if im is not None else v.get(4), fps, ", ".join(cuts) or "none"))

def solve(a):
    import pycolmap, shutil, cv2
    run = a[0]; w = run + "/colmap"; db = w + "/db.db"; again = os.path.exists(w + "/matched") and "--fresh" not in a and not opt(a, "--masks"); again or shutil.rmtree(w, ignore_errors=True); os.makedirs(w, exist_ok=True); straight = "--straight" in a; names = sorted(os.listdir(run + "/frames")); pycolmap.logging.minloglevel = 2; h, wd = cv2.imread(run + "/frames/" + names[0]).shape[:2]; f0 = float(opt(a, "--focal", 0))
    r = pycolmap.ImageReaderOptions(); r.camera_model = "SIMPLE_RADIAL"
    if f0: r.camera_params = "%f,%f,%f,0" % (f0, wd / 2, h / 2)
    if not again:
        if opt(a, "--masks"):                                                                            # COLMAP wants <name>.png.png
            os.makedirs(w + "/masks"); [shutil.copy(os.path.join(opt(a, "--masks"), m), w + "/masks/" + m + ".png") for m in os.listdir(opt(a, "--masks"))]; r.mask_path = w + "/masks"
        e = pycolmap.FeatureExtractionOptions(); e.num_threads = THREADS; e.sift.max_num_features = 4000; e.sift.peak_threshold = 0.004; pycolmap.extract_features(db, run + "/frames", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=r, extraction_options=e, device=pycolmap.Device.cpu); print("features done, now matching (minutes on a full processor, up to 3 GB)", flush=True)
        p = pycolmap.SequentialPairingOptions(); p.overlap = 12; p.quadratic_overlap = True; m = pycolmap.FeatureMatchingOptions(); m.num_threads = THREADS; pycolmap.match_sequential(db, matching_options=m, pairing_options=p, device=pycolmap.Device.cpu) if len(names) > 80 else pycolmap.match_exhaustive(db, matching_options=m, device=pycolmap.Device.cpu)
        open(w + "/matched", "w").close()
    def build(f):
        """f held, or free when 0"""
        if f:
            with pycolmap.Database.open(db) as D:
                for q in D.read_all_cameras(): v = q.params.copy(); v[0] = f; v[3] = 0; q.params = v; q.has_prior_focal_length = True; D.update_camera(q)
        d = w + "/m%d" % f; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); o = pycolmap.IncrementalPipelineOptions(); o.num_threads = THREADS; o.ba_refine_focal_length = not f or straight
        if straight:                                                                                # the usual start (two near frames, no forward motion) ends in a wrong world here
            with pycolmap.Database.open(db) as D: ids = {q.name: q.image_id for q in D.read_all_images()}
            o.multiple_models = False; o.init_image_id1, o.init_image_id2 = ids[names[len(names) // 12]], ids[names[-1 - len(names) // 6]]; o.mapper.init_min_tri_angle = 2.0; o.mapper.init_max_forward_motion = 1.0
        return pycolmap.incremental_mapping(db, run + "/frames", d, o)
    if "--scan" in a:                                                                                 # which focal length explains the same matches best
        rows = []
        for q in opt(a, "--scan").split(","):
            g = build(round(wd / 2 / np.tan(np.radians(float(q) / 2)))); m = max(g.values(), key=lambda t: t.num_reg_images()) if g else None
            if m: rows.append((float(q), m.num_reg_images(), m.compute_mean_reprojection_error(), float(next(iter(m.cameras.values())).params[0]), g)); print("start %.0f deg: focal %.0f px in the end, %d frames, %d points, %.3f px" % (rows[-1][0], rows[-1][3], rows[-1][1], len(m.points3D), rows[-1][2]), flush=True)
        best = min((q for q in rows if q[1] == max(t[1] for t in rows)), key=lambda q: q[2]); e = [q[2] for q in rows]; f = [q[3] for q in rows]
        print("all starts meet at %.0f px: that is the focal length" % best[3] if straight and max(f) / min(f) < 1.03 else "best: %.0f px. The errors differ by %.3f px only: the frames do not know, take the camera's data" % (best[3], max(e) - min(e)) if max(e) - min(e) < 0.05 else "best: %.0f px" % best[3]); got = best[4]; f0 = best[3]
    else: got = build(f0)
    if not got: sys.exit("no solution. A camera that only turns has no parallax: hold the focal length (--focal), take depth from a depth model and sizes, solve rotations only")
    rec = max(got.values(), key=lambda q: q.num_reg_images()); cam = next(iter(rec.cameras.values())); P = [(q.xyz, q.error, q.color, q.track.length()) for q in rec.points3D.values() if q.track.length() >= 4 and q.error < 2]
    for q in ("cameras_solved.json", "points_solved.npz"): os.path.exists(run + "/" + q) and os.remove(run + "/" + q)
    ids = {i: k for k, (i, q) in enumerate(((i, q) for i, q in rec.points3D.items() if q.track.length() >= 4 and q.error < 2))}; fr = []; seen = []
    for im in rec.images.values():
        if not im.has_pose: continue
        T = im.cam_from_world(); fr.append(dict(name=im.name[:-4], R=T.rotation.matrix(), t=T.translation)); seen += [(int(im.name[2:6]), ids[q.point3D_id], *q.xy) for q in im.points2D if q.has_point3D() and q.point3D_id in ids]
    fr.sort(key=lambda f: f["name"]); np.savez_compressed(run + "/points.npz", xyz=np.array([q[0] for q in P]), error=np.array([q[1] for q in P]), rgb=np.array([q[2] for q in P]), seen=np.array(seen)); pr = cam.params
    save(run, dict(w=wd, h=h, f=float(pr[0]), cx=float(pr[1]), cy=float(pr[2]), k=float(pr[3]), focal_held=bool(f0) and not straight, frames=fr, metres=False)); print("%d of %d frames solved, %d points, focal length %.1f px%s, reprojection error %.2f px" % (len(fr), len(names), len(P), pr[0], " (held)" if f0 and not straight else "", rec.compute_mean_reprojection_error()))
    fov = np.degrees(2 * np.arctan(wd / 2 / pr[0])); print("" if 25 < fov < 100 else "ANGLE OF VIEW %.0f DEGREES: no ordinary camera. The path (straight ahead or back) does not tell the focal length: solve again with --scan 50,60,70,80,90" % fov, end="\n" if not 25 < fov < 100 else "")
    par = parallax(run); print("parallax of the middle point over the shot: %.0f px%s" % (par, "" if par >= 30 else ". BELOW 30: the frames do not tell the focal length. Take it from the camera's data or a model and solve again with --focal"))

def parallax(run):
    """how far points move once the turning of the camera is taken out: median over points of the largest shift, px"""
    c, z = load(run); X = z["xyz"]; s = z["seen"]; C = {int(f["name"][2:]): -f["R"].T @ f["t"] for f in c["frames"]}; k = sorted(C); order = np.argsort(s[:, 1], kind="stable"); s = s[order]; cut = np.flatnonzero(np.diff(s[:, 1])) + 1; out = []
    for g in np.split(s, cut):
        d = np.array([C[int(i)] for i in g[:, 0]]) - X[int(g[0, 1])]; d /= np.linalg.norm(d, axis=1)[:, None]; out.append(np.arccos(np.clip((d @ d[0]).min(), -1, 1)))
    return float(np.median(out) * c["f"])

def ray(c, f, px): d = np.array([(px[0] - c["cx"]) / c["f"], (px[1] - c["cy"]) / c["f"], 1.0]); return -f["R"].T @ f["t"], f["R"].T @ d
def project(c, f, X): q = (f["R"] @ np.atleast_2d(X).T).T + f["t"]; return np.c_[c["f"] * q[:, 0] / q[:, 2] + c["cx"], c["f"] * q[:, 1] / q[:, 2] + c["cy"]], q[:, 2]

def on_surface(c, z, frame, px, near=30):
    """3D place seen at a pixel: the plane through the solved points round it, robustly, met by the ray"""
    f = next(q for q in c["frames"] if int(q["name"][2:]) == frame); s = z["seen"]; s = s[s[:, 0] == frame]; d = np.hypot(s[:, 2] - px[0], s[:, 3] - px[1]); i = np.argsort(d)[:near]; P = z["xyz"][s[i, 1].astype(int)]; o, v = ray(c, f, px); best = None; r = np.random.default_rng(0); dep = np.median((f["R"] @ P.T).T[:, 2] + f["t"][2])
    for _ in range(300):
        a, b, e = P[r.choice(len(P), 3, replace=False)]; n = np.cross(b - a, e - a); L = np.linalg.norm(n)
        if L < 1e-9 or abs(n @ v) / L / np.linalg.norm(v) < 0.08: continue
        n /= L; hit = np.abs((P - a) @ n) < 0.004 * dep; w = (hit / (1 + d[i] / 20)).sum()
        if best is None or w > best[0]: best = (w, hit)
    Q = P[best[1]]; m = Q.mean(0); n = np.linalg.svd(Q - m)[2][2]; return o + v * ((m - o) @ n) / (v @ n), int(best[1].sum()), float(np.median(d[i]))

def upright(run, c):
    """direction of gravity: the point where upright lines meet, all frames together. Starts from the mean up of the pictures"""
    import cv2
    up = -np.mean([f["R"][1] for f in c["frames"]], 0); up /= np.linalg.norm(up); N, W = [], []
    for f in c["frames"][:: max(1, len(c["frames"]) // 16)]:
        g = cv2.imread("%s/frames/%s.png" % (run, f["name"]), 0); l = cv2.createLineSegmentDetector().detect(g)[0]
        if l is None: continue
        for x0, y0, x1, y1 in l.reshape(-1, 4):
            L = np.hypot(x1 - x0, y1 - y0)
            if L < max(11.0, 0.016 * c["h"]): continue
            n = np.cross(ray(c, f, (x0, y0))[1], ray(c, f, (x1, y1))[1]); N.append(n / np.linalg.norm(n)); W.append(L)
    N, W = np.array(N), np.array(W)
    for lim in (0.17, 0.10, 0.05, 0.025, 0.012, 0.012):                                                     # sine of the angle between a line and the direction
        k = np.abs(N @ up) < lim
        if k.sum() < 6: break
        w = W[k] / (1 + (N[k] @ up / lim * 2) ** 2); up2 = np.linalg.eigh((N[k] * w[:, None]).T @ N[k])[1][:, 0]; up = up2 * np.sign(up2 @ up)
    return up, int(k.sum()), float(np.degrees(np.sqrt(np.average((N[k] @ up) ** 2, weights=W[k]))))

def drift(run, c):
    """gravity from the first and from the last third of the shot: in a true solution it is one and the same"""
    k = max(3, len(c["frames"]) // 3); v = []
    for part in (c["frames"][:k], c["frames"][-k:]):
        try: up, n, _ = upright(run, dict(c, frames=part))
        except (ZeroDivisionError, UnboundLocalError, IndexError, ValueError): return None
        if n < 12: return None
        v.append(up)
    return float(np.degrees(np.arccos(np.clip(v[0] @ v[1], -1, 1))))

def ends(c, z, up, o, how, p1, p2):
    """the two ends of a length in space, and how far they can be trusted"""
    fr = lambda n: next(f for f in c["frames"] if int(f["name"][2:]) == n); floor = lambda n, q: (lambda O, v: O + v * ((o - O) @ up) / (v @ up))(*ray(c, fr(n), q)); warn = lambda *d: "solved points within %s px%s" % (" and ".join("%.0f" % q for q in d), ", TOO FAR to trust" if max(d) > 25 else "")
    if how == "stands":
        A = floor(*p1); O, v = ray(c, fr(p2[0]), p2[1]); w = O - A; k1, k2, k3 = up @ up, up @ v, v @ v; B = A + up * ((k3 * (up @ w) - k2 * (v @ w)) / (k1 * k3 - k2 * k2)); q = np.linalg.norm(np.cross(B - O, v)) / np.linalg.norm(v) / np.linalg.norm(B - O) * c["f"]; return A, B, "the upright passes the line of sight at %.1f px%s" % (q, ", TOO FAR to trust" if q > 5 else "")
    if how == "lies": return floor(*p1), floor(*p2), "both on the level of --ground"
    if how not in ("face", "seen"): sys.exit("how is it seen? stands, lies, face or seen, not '%s'" % how)
    (A, n1, d1), (B, n2, d2) = [on_surface(c, z, *p, near=30 if how == "face" else 12) for p in (p1, p2)]; return A, B, warn(d1, d2)

pixel = lambda s: (int(s.split(":")[0]), tuple(map(float, s.split(":")[1].split(","))))
def world(a):
    import shutil, time
    run = a[0]
    for q, b in (("cameras.json", "cameras_solved.json"), ("points.npz", "points_solved.npz")): shutil.copy(*((run + "/" + b, run + "/" + q) if os.path.exists(run + "/" + b) else (run + "/" + q, run + "/" + b)))      # always from what solve has written
    c, z = load(run); X = z["xyz"]; dip = 0.0; log = run + "/scale_log.txt"; loud = lambda *q: None
    for turn in range(3 if opt(a, "--horizon") else 1):                                                    # the sea horizon lies below level by 0.0293 degrees x root of the height in metres: height, dip and scale settle in three rounds
        if turn == (2 if opt(a, "--horizon") else 0): loud = print
        if opt(a, "--horizon"):
            N = []
            for q in opt(a, "--horizon").split(";"): f = next(t for t in c["frames"] if int(t["name"][2:]) == int(q.split(":")[0])); x = list(map(float, q.split(":")[1].split(","))); m = np.cross(ray(c, f, x[:2])[1], ray(c, f, x[2:])[1]); m *= np.sign(-(f["R"] @ m)[1]) / np.linalg.norm(m); g = f["R"][2] - (f["R"][2] @ m) * m; g /= np.linalg.norm(g); N.append(m * np.cos(dip) - g * np.sin(dip))
            up = np.mean(N, 0); up /= np.linalg.norm(up); loud("gravity from the horizon in %d frames, they agree within %.2f degrees; the horizon lies %.2f degrees below level" % (len(N), max(np.degrees(np.arccos(np.clip(np.array(N) @ up, -1, 1)))), np.degrees(dip)))
        else: up, n, spread = upright(run, c); loud("gravity from %d upright lines, they agree within %.2f degrees" % (n, spread))
        G = [on_surface(c, z, *pixel(s)) for s in opt(a, "--ground").split(";")]; far = [q[2] for q in G]; G = np.array([q[0] for q in G]); o = G.mean(0)
        if max(far) > 25: loud("--ground: a point has no solved points within %.0f px, choose another" % max(far))
        if len(G) >= 3: q = np.linalg.svd(G - o)[2][2]; q *= np.sign(q @ up); loud("the ground there leans %.1f degrees from level (a slope, points in a row, or wrong points)" % np.degrees(np.arccos(np.clip(q @ up, -1, 1))))
        else: loud("fewer than three ground points: their level cannot be checked")
        sizes = []
        for s in opts(a, "--size"): q = s.split(); A, B, note = ends(c, z, up, o, q[-4], pixel(q[-2]), pixel(q[-1])); sizes.append(float(q[-3]) / np.linalg.norm(A - B)); loud("%s, %s m: 1 unit = %.4f m (%s)" % (" ".join(q[:-4]), q[-3], sizes[-1], note))
        if len(sizes) < 2: sys.exit("two things of known size, not one: a single one cannot be checked")
        k = float(np.exp(np.mean(np.log(sizes)))); off = max(sizes) / min(sizes) - 1; high = np.median([(-f["R"].T @ f["t"] - o) @ up for f in c["frames"]]) * k; dip = np.radians(0.0293 * np.sqrt(max(high, 0)))
    old = open(log).read().strip().split("\n") if os.path.exists(log) else []; ok = off <= 0.06; open(log, "a").write("%s  %s  %s apart %.1f %%\n" % (time.strftime("%d.%m %H:%M"), "taken  " if ok else "refused", "; ".join(" ".join(s.split()[:-2]) for s in opts(a, "--size")), 100 * off)); print("scale %.4f, the sizes disagree by %.1f %%" % (k, 100 * off))
    if not ok: sys.exit("NOT written: more than 6 %. A size is not what you think, its ends are not where you clicked, or the ground is not level there. A size may be changed only for a reason found in the pictures, never to make it fit; else take a third thing that you know better")
    if any("refused" in q for q in old): print("BEFORE THIS some sizes were refused (scale_log.txt). Say so in the report, and that the scale is as good as those sizes, not as good as %.1f %%:\n  %s" % (100 * off, "\n  ".join(q for q in old if "refused" in q)))
    f0 = c["frames"][0]; y = f0["R"][2] - (f0["R"][2] @ up) * up; y /= np.linalg.norm(y); Q = np.stack([np.cross(y, up), y, up]); foot = -f0["R"].T @ f0["t"]; foot = foot - ((foot - o) @ up) * up       # x right, y ahead, z up; under the first camera is 0, 0, 0
    for f in c["frames"]: C = k * (Q @ (-f["R"].T @ f["t"] - foot)); f["R"] = f["R"] @ Q.T; f["t"] = -f["R"] @ C
    d = {q: z[q] for q in z.files}; d["xyz"] = k * ((X - foot) @ Q.T); np.savez_compressed(run + "/points.npz", **d); save(run, dict(c, metres=True, gravity="horizon" if opt(a, "--horizon") else "uprights")); h = [(-f["R"].T @ f["t"])[2] for f in c["frames"]]; print("camera %.2f to %.2f m over the ground, path %.2f m" % (min(h), max(h), sum(np.linalg.norm(np.diff([-f["R"].T @ f["t"] for f in c["frames"]], axis=0), axis=1))))

def measure(a):
    c, z = load(a[0]); m = c.get("metres"); up, o = np.array([0, 0, 1.0]), np.zeros(3)
    if not m and a[1] in ("stands", "lies"): sys.exit("before world only face and seen: there is no ground yet")
    A, B, note = ends(c, z, up, o, a[1], pixel(a[2]), pixel(a[3])); print("%.3f %s (%s)%s" % (np.linalg.norm(A - B), "m" if m else "units of the solver", note, ", from %s to %s" % (A.round(2).tolist(), B.round(2).tolist()) if m else ""))

def crop(a):
    import cv2
    run = a[0]
    for i, s in enumerate(a[1:]):
        n, (x, y, w, h) = pixel(s); x, y, w, h = map(int, (x, y, w, h)); im = cv2.imread("%s/frames/f_%04d.png" % (run, n))[y:y + h, x:x + w]; k = max(1, min(1500 // w, 1000 // h)); im = cv2.copyMakeBorder(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), 26, 0, 52, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)); st = next(q for q in (1, 2, 5, 10, 20, 50, 100, 200) if q * k >= 46)
        for v in range(-(-x // st) * st, x + w, st): p = 52 + int((v - x + 0.5) * k); cv2.line(im, (p, 20), (p, im.shape[0]), (255, 255, 255), 1) if k * st > 90 or (v // st) % 2 == 0 else None; cv2.putText(im, str(v), (p - 14, 14), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        for v in range(-(-y // st) * st, y + h, st): p = 26 + int((v - y + 0.5) * k); cv2.line(im, (46, p), (im.shape[1], p), (255, 255, 255), 1) if k * st > 90 or (v // st) % 2 == 0 else None; cv2.putText(im, str(v), (4, p + 4), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        f = "%s/crop_%d.jpg" % (run, i + 1); cv2.imwrite(f, im, [1, 93]); print("%s: frame %d, %d times larger, lines at the middle of the pixels named on the edges" % (f, n, k))

def check(a):
    import cv2
    run = a[0]; c, z = load(run); s, X = z["seen"], z["xyz"]; bad = []; t = json.load(open(run + "/times.json"))["times"]; e = []
    for f in c["frames"]: q = s[s[:, 0] == int(f["name"][2:])]; p, _ = project(c, f, X[q[:, 1].astype(int)]); r2 = (((p - [c["cx"], c["cy"]]) / c["f"]) ** 2).sum(1); p = (p - [c["cx"], c["cy"]]) * (1 + c["k"] * r2)[:, None] + [c["cx"], c["cy"]]; e.append(np.median(np.hypot(*(p - q[:, 2:]).T)))
    e = np.array(e); print("reprojection error per frame: median %.2f px, worst %.2f (%s)" % (np.median(e), e.max(), c["frames"][int(e.argmax())]["name"])); bad += ["reprojection (a wrong world can have 1 px: 0.6 is the limit)"] * int(np.median(e) > 0.6)
    C = np.array([-f["R"].T @ f["t"] for f in c["frames"]]); T = np.array([t[f["name"]] for f in c["frames"]]); v = np.diff(C, axis=0) / np.diff(T)[:, None]; j = np.linalg.norm(np.diff(v, axis=0), axis=1); lim = 8 * np.median(j) + 1e-9; J = [c["frames"][i + 1]["name"] for i in np.flatnonzero(j > lim)]; print("jumps of the path: %s" % (", ".join(J) or "none")); bad += ["jumps"] * bool(J)
    p = parallax(run); print("parallax %.0f px%s" % (p, " (focal length held)" if c["focal_held"] else "")); bad += ["parallax too small for a free focal length"] * int(p < 30 and not c["focal_held"])
    d = drift(run, c); print("tilt of the world along the shot: %s" % ("cannot tell, too few upright lines and no horizon" if d is None else "%.2f degrees" % d)); bad += ["the world tilts along the shot: wrong solution, try solve --straight"] * int(d is not None and d > 2.0)
    miss = len(t) - len(c["frames"]); print("frames without a camera: %d" % miss); bad += ["frames missing"] * int(miss > 0)
    if not c.get("metres"): bad.append("no gravity and scale yet (world)")
    else:
        up, n, sp = upright(run, c); tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1))); print("uprights lean %.2f degrees from z (%d lines)" % (tilt, n)); bad += ["uprights"] * int(tilt > (3.0 if c.get("gravity") == "horizon" else 0.7) and n >= 12)              # from high above uprights are short and tell little
        step = float(opt(a, "--grid", 0)) or [q for q in (1, 2, 5, 10, 20, 50, 100, 200) if q >= max(1, np.median([(-t["R"].T @ t["t"])[2] for t in c["frames"]]) / 2.5)][0]; rows = []
        for f in [c["frames"][i] for i in np.linspace(0, len(c["frames"]) - 1, 6).astype(int)]:
            im = cv2.imread("%s/frames/%s.png" % (run, f["name"])); o = -f["R"].T @ f["t"]
            for ax in (0, 1):
                for k in range(-20, 41):
                    L = np.zeros((80, 3)); L[:, ax] = k * step; L[:, 1 - ax] = np.linspace(-20, 40, 80) * step; q, d = project(c, f, L)
                    for a0, b0, d0, d1 in zip(q, q[1:], d, d[1:]):
                        if min(d0, d1) > 0.3 and max(np.abs(a0).max(), np.abs(b0).max()) < 9000: cv2.line(im, tuple(map(int, a0)), tuple(map(int, b0)), (80, 220, 255) if k % 5 else (0, 90, 255), 1, cv2.LINE_AA)
            for x in range(-10, 21, 5):
                q, d = project(c, f, [[x * step, 10 * step, 0], [x * step, 10 * step, 2 * step]])
                if d.min() > 0.3: cv2.line(im, tuple(map(int, q[0])), tuple(map(int, q[1])), (80, 255, 80), 2, cv2.LINE_AA)
            cv2.putText(im, f["name"], (8, 24), 0, 0.7, (255, 255, 255), 2); rows.append(cv2.resize(im, (720, round(720 * c["h"] / c["w"]))))
        cv2.imwrite(run + "/check.jpg", np.vstack([np.hstack(rows[i:i + 2]) for i in (0, 2, 4)]), [1, 92]); print("check.jpg: grid of %g m on z = 0 (red every %g m), green uprights of %g m, %g m ahead." % (step, 5 * step, 2 * step, 10 * step) + " It has to lie on the ground and stand still from frame to frame: LOOK at it")
    print("GATE: " + ("passed by the numbers, now the picture" if not bad else "NOT passed: " + "; ".join(bad))); sys.exit(bool(bad))

def sun(a):
    c, _ = load(a[0]); assert c.get("metres"), "world first"; px = lambda s: (int(s.split(":")[0]), tuple(map(float, s.split(":")[1].split(",")))); fr = lambda n: next(f for f in c["frames"] if int(f["name"][2:]) == n); z = np.array([0, 0, 1.0]); D = []
    for s in a[1:]:
        p = [px(q) for q in s.split()]; foot, tip = [(lambda O, v: O - v * O[2] / v[2])(*ray(c, fr(n), q)) for n, q in (p[0], p[2])]; O, v = ray(c, fr(p[1][0]), p[1][1]); h = np.linalg.lstsq(np.c_[z, -v], O - foot, rcond=None)[0][0]; d = foot + h * z - tip; d /= np.linalg.norm(d); D.append(d); print("%.2f m high: sun %.1f degrees up, azimuth %.1f from +y to +x" % (h, np.degrees(np.arcsin(d[2])), np.degrees(np.arctan2(d[0], d[1])) % 360))
    m = np.mean(D, 0); m /= np.linalg.norm(m); print("mean: %.1f up, azimuth %.1f, spread %.1f degrees. In Blender: sun.rotation_euler = Vector((%.4f, %.4f, %.4f)).to_track_quat('Z', 'Y').to_euler()" % (np.degrees(np.arcsin(m[2])), np.degrees(np.arctan2(m[0], m[1])) % 360, max(np.degrees(np.arccos(np.clip(np.array(D) @ m, -1, 1)))), *m))

if __name__ == "__main__":
    a = sys.argv[1:]; do = dict(frames=frames, solve=solve, world=world, check=check, sun=sun, measure=measure, crop=crop)
    if len(a) < 2 or a[0] not in do or "-h" in a or "--help" in a: sys.exit(__doc__)
    do[a[0]](a[1:])
