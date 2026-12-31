"""What the filming camera did to the light: exposure, white balance, tone curve. Fitted once, then HELD FAST while light, paint or shapes are compared:
an exposure of its own for every version hides its faults.

  film.py fit <run> <dir with f_*.npy>          from scene_tools.py render --linear; needs ids/ of the same frames (scene_tools.py silhouettes). Writes film.json
  film.py apply <run> <dir with f_*.npy>        f_*.png beside them, seen through that camera: these go into the comparison
  film.py numbers <run> <dir with png> [...]    per folder: colour difference to the frames (Lab) and how far pieces of the picture sit from their place, px. For orientation, not for acceptance
Only middle values of the sunlit and of the shaded pixels of every thing are fitted, never single pixels (that would reward flat, foggy renders); every fourth frame is kept out and tells the honest error.
I = sRGB(T(2^g * w * L)),  T(v) = v^c / (1 + v^c / s),  c within 0.9 .. 1.1, s >= 8. A fit at its bounds or a large held-out error means that LIGHT or PAINT is wrong, not the film."""
import glob, json, os, sys
import cv2, numpy as np

def oetf(v): v = np.clip(v, 0, 1); return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-9), 1 / 2.4) - 0.055)
def film(L, q): g, r, b, c, i = q; v = np.maximum(2.0 ** g * L * np.array([r, 1.0, b]), 0) ** c; return oetf(v / (1 + v * i))
def light(p): return np.load(p).astype(np.float32)
def otsu(x):
    h, e = np.histogram(x, 64); p = h / h.sum(); m = (e[:-1] + e[1:]) / 2; w = np.cumsum(p); u = np.cumsum(p * m); t = u[-1]; s = np.where((w > 0) & (w < 1), (t * w - u) ** 2 / np.maximum(w * (1 - w), 1e-12), 0); i = int(s.argmax()); return e[i + 1], s[i] / max(x.var(), 1e-12)

def samples(run, d):
    out = []
    for f in sorted(glob.glob(d + "/f_*.npy")):
        n = os.path.basename(f)[:-4]; L = light(f); I = cv2.imread("%s/frames/%s.png" % (run, n))[..., ::-1] / 255.0; q = cv2.imread("%s/ids/%s.png" % (run, n), cv2.IMREAD_UNCHANGED); assert q is not None, "silhouettes of %s first" % n
        ids = np.where(q[..., 3] > 127, (q[..., 2] // 8).astype(int) + 32 * (q[..., 1] // 8).astype(int) + 1024 * (q[..., 0] // 8).astype(int), 0); y = L @ [0.2126, 0.7152, 0.0722]
        for i in np.unique(ids):
            m = cv2.erode((ids == i).astype(np.uint8), np.ones((5, 5))) > 0
            if m.sum() < 400: continue
            t, sep = otsu(np.log(y[m] + 1e-4)); parts = [m & (np.log(y + 1e-4) > t), m & (np.log(y + 1e-4) <= t)] if sep > 0.75 else [m]
            for p in parts:
                if p.sum() >= 200: out.append((n, int(i), np.median(L[p], 0), np.median(I[p], 0), int(p.sum())))
    return out

def fit(run, d):
    from scipy.optimize import least_squares
    S = samples(run, d); fr = sorted({s[0] for s in S}); held = set(fr[3::4]); a = [s for s in S if s[0] not in held]; h = [s for s in S if s[0] in held]; L, I, w = np.array([s[2] for s in a]), np.array([s[3] for s in a]), np.sqrt(np.sqrt([s[4] for s in a])); w /= w.mean(); g0 = float(np.clip(np.median(np.log2(np.maximum(I, 0.02) ** 2.2 / np.maximum(L, 1e-4))), -3.9, 3.9)); ok = (I.max(1) < 0.985) & (I.min(1) > 0.004)
    r = least_squares(lambda q: ((film(L[ok], q) - I[ok]) * w[ok, None]).ravel(), [g0, 1, 1, 1, 0.02], bounds=([-4, 0.4, 0.4, 0.9, 0], [4, 2.5, 2.5, 1.1, 0.125]), loss="soft_l1", f_scale=0.03); q = r.x; err = lambda s: float(np.median(np.abs(film(np.array([x[2] for x in s]), q) - np.array([x[3] for x in s])).mean(1)) * 255) if s else float("nan")
    json.dump(dict(exposure=q[0], white=[q[1], 1.0, q[2]], curve=q[3], shoulder=1 / max(q[4], 1e-6), q=q.tolist()), open(run + "/film.json", "w")); print("%d values of %d frames. Exposure %+.2f stops, white %.2f 1 %.2f, curve %.3f, shoulder %s\nmiddle error: %.1f of 255 on the fitted frames, %.1f on the frames kept out" % (len(a), len(fr), q[0], q[1], q[2], q[3], "none" if q[4] < 1e-3 else "%.1f" % (1 / q[4]), err(a), err(h)))
    if min(q[3] - 0.9, 1.1 - q[3]) < 1e-3 or q[4] > 0.124: print("AT ITS BOUNDS: do not trust it, look for the fault in light or paint")
    leg = {v: k for k, v in json.load(open(run + "/ids/legend.json")).items()}; e = {}
    for s in S: e.setdefault(leg.get(s[1], "sky"), []).append(film(s[2], q) - s[3])
    print("furthest off (ours minus film, of 255):\n" + "\n".join("  %-22s %+4.0f %+4.0f %+4.0f" % (k, *(255 * np.mean(v, 0))) for k, v in sorted(e.items(), key=lambda t: -np.abs(np.mean(t[1], 0)).max())[:8]))

def shift(a, b, t=48, m=20):
    """pieces of the render looked for in the frame: middle shift, 80 % below, share that was found"""
    g = [cv2.GaussianBlur(cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (0, 0), 1.0), 40, 120).astype(np.float32), (0, 0), 1.5) for x in (a, b)]; H, W = g[0].shape; d = []; n = 0
    for y in range(m, H - t - m, t):
        for x in range(m, W - t - m, t):
            p = g[0][y:y + t, x:x + t]
            if p.std() < 12: continue
            n += 1; q = cv2.matchTemplate(g[1][y - m:y + t + m, x - m:x + t + m], p, cv2.TM_CCOEFF_NORMED); _, v, _, l = cv2.minMaxLoc(q); v > 0.35 and d.append(np.hypot(l[0] - m, l[1] - m))
    return (float(np.median(d)), float(np.percentile(d, 80)), len(d) / max(n, 1)) if d else (99.0, 99.0, 0.0)

def numbers(run, ds):
    lab = lambda im: cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 2).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    for d in ds:
        q = [shift(cv2.imread(f), cv2.imread("%s/frames/%s" % (run, os.path.basename(f)))) for f in sorted(glob.glob(d + "/f_*.png"))]; print("%-40s pieces sit %.1f px off in the middle, 80 %% below %.1f, %.0f %% found again" % (d[-40:], *np.mean(q, 0)[:2], 100 * np.mean(q, 0)[2]))
        r = [(os.path.basename(f)[:-4], float(np.linalg.norm(lab(cv2.imread(f)) - lab(cv2.imread("%s/frames/%s" % (run, os.path.basename(f)))), axis=2).mean())) for f in sorted(glob.glob(d + "/f_*.png"))]; print("%-40s %.2f   %s" % (d[-40:], np.mean([x[1] for x in r]), " ".join("%s %.1f" % x for x in r)))

if __name__ == "__main__":
    a = sys.argv[1:]
    if "--help" in a or "-h" in a: sys.exit(__doc__)
    if len(a) < 3: sys.exit(__doc__)
    if a[0] == "fit": fit(a[1], a[2])
    elif a[0] == "apply": q = json.load(open(a[1] + "/film.json"))["q"]; [cv2.imwrite(f[:-4] + ".png", np.rint(film(light(f), q)[..., ::-1] * 255).astype(np.uint8)) for f in glob.glob(a[2] + "/f_*.npy")]; print("done")
    else: numbers(a[1], a[2:])
