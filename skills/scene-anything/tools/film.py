"""What the filming camera did to the light: exposure, white balance, tone curve. Fitted once, then HELD FAST while light, paint or shapes are compared:
an exposure of its own for every version hides its faults.

  film.py drift <run>                           first, when the camera changed its exposure while filming (a wood, a tunnel, a window): the curve is read off the FILM ALONE, from the brightness of the same
                                                solved points in frames close to each other; film_drift.json, used by fit and apply from then on. Less than 0.15 stops from end to end: written as none
  film.py fit <run> <dir with f_*.npy>          from scene_tools.py render --linear; needs ids/ of the same frames (scene_tools.py silhouettes). Writes film.json
                                                --share: things that never sit pixel on pixel (leaves, grass, crowns): fits how much of the picture is how dark, not pairs of places. Pairs that miss each other
                                                always give a flat, foggy curve. Also finds the black level of a broadcast. Look whether single frames stay off: that is paint
  film.py apply <run> <dir with f_*.npy>        f_*.png beside them, seen through that camera: these go into the comparison
  film.py numbers <run> <dir with png> [...]    per folder: colour difference to the frames (Lab) and how far pieces of the picture sit from their place, px. For orientation, not for acceptance
Only middle values of the sunlit and of the shaded pixels of every thing are fitted, never single pixels (that would reward flat, foggy renders); every fourth frame is kept out and tells the honest error.
I = sRGB(T(2^g * w * L)),  T(v) = v^c / (1 + v^c / s),  c within 0.9 .. 1.1, s >= 8. A fit at its bounds or a large held-out error means that LIGHT or PAINT is wrong, not the film."""
import glob, json, os, sys
import cv2, numpy as np

def oetf(v): v = np.clip(v, 0, 1); return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-9), 1 / 2.4) - 0.055)
def veil(L):
    """light that the lens and a windscreen throw over the whole picture from its bright parts: the picture itself, very blurred"""
    h, w = L.shape[:2]; k = 8; q = cv2.resize(np.minimum(L, 4.0).astype(np.float32), (w // k, h // k), interpolation=cv2.INTER_AREA); return cv2.resize(0.6 * cv2.GaussianBlur(q, (0, 0), w / k * 0.03) + 0.4 * cv2.GaussianBlur(q, (0, 0), w / k * 0.15), (w, h), interpolation=cv2.INTER_LINEAR)
def film(L, q, V=None): g, r, b, c, i = q[:5]; L = L + (q[5] * V if len(q) > 5 and V is not None else 0); v = np.maximum(2.0 ** g * L * np.array([r, 1.0, b]) - (q[6] if len(q) > 6 else 0), 0) ** c; return oetf(v / (1 + v * i))
def light(p): return np.load(p).astype(np.float32)
def otsu(x):
    h, e = np.histogram(x, 64); p = h / h.sum(); m = (e[:-1] + e[1:]) / 2; w = np.cumsum(p); u = np.cumsum(p * m); t = u[-1]; s = np.where((w > 0) & (w < 1), (t * w - u) ** 2 / np.maximum(w * (1 - w), 1e-12), 0); i = int(s.argmax()); return e[i + 1], s[i] / max(x.var(), 1e-12)

def drifted(run, n):
    p = run + "/film_drift.json"; return 2.0 ** json.load(open(p))["stops"].get(n, 0.0) if os.path.exists(p) else 1.0

def drift(run):
    """log brightness of a point in frame i = its own + e(i) + v r^2 (the darker corners of the lens: a camera driving ahead pushes every point outward, without v that reads as falling exposure)"""
    c = json.load(open(run + "/cameras.json")); N = [f["name"] for f in c["frames"]]; k = {int(n[2:]): i for i, n in enumerate(N)}; s = np.load(run + "/points.npz")["seen"]; Y = np.full(len(s), np.nan); still = os.path.isdir(run + "/still"); i = np.array([k.get(int(q), -1) for q in s[:, 0]])
    for j, n in enumerate(N):
        m = np.flatnonzero(i == j); im = cv2.GaussianBlur((cv2.imread("%s/frames/%s.png" % (run, n)).astype(np.float32) / 255), (0, 0), 3); y = im @ np.float32([0.0722, 0.7152, 0.2126]); x, w = np.clip(s[m, 2].astype(int), 0, c["w"] - 1), np.clip(s[m, 3].astype(int), 0, c["h"] - 1); v = y[w, x]; v = np.where((v > 0.09) & (v < 0.85), v, np.nan)
        if still: v = np.where(cv2.erode(cv2.imread("%s/still/%s.png" % (run, n), 0), np.ones((15, 15)))[w, x] > 0, v, np.nan)
        Y[m] = np.log2(np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4))
    r2 = ((s[:, 2] - c["cx"]) ** 2 + (s[:, 3] - c["cy"]) ** 2) / (c["w"] / 2) ** 2; o = np.lexsort((i, s[:, 1])); A = []
    for g in (1, 2, 4, 8):
        P = {}; ok = np.isfinite(Y) & (i >= 0); key = {(int(p), int(q)): t for t, (p, q) in enumerate(zip(s[:, 1], i)) if ok[t]}; a = [(t, key[(p, q + g)]) for (p, q), t in key.items() if (p, q + g) in key]
        if a: a = np.array(a); A.append(np.c_[i[a[:, 0]], i[a[:, 1]], Y[a[:, 1]] - Y[a[:, 0]], r2[a[:, 1]] - r2[a[:, 0]]])
    A = np.vstack(A); n = len(N); w = np.ones(len(A)); e = np.zeros(n); v = 0.0
    for _ in range(25):                                                                                 # robust: a point beside a dark trunk changes for other reasons
        H = np.zeros((n + 1, n + 1)); b = np.zeros(n + 1); a0, a1 = A[:, 0].astype(int), A[:, 1].astype(int); d, q = A[:, 2], A[:, 3]
        np.add.at(H, (a1, a1), w); np.add.at(H, (a0, a0), w); np.add.at(H, (a0, a1), -w); np.add.at(H, (a1, a0), -w); np.add.at(H[n], a1, w * q); np.add.at(H[n], a0, -w * q); H[:n, n] = H[n, :n]; H[n, n] = (w * q * q).sum(); np.add.at(b, a1, w * d); np.add.at(b, a0, -w * d); b[n] = (w * q * d).sum(); H[:n, :n] += 1e-3 * np.eye(n) + 5 * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)); x = np.linalg.solve(H, b); e, v = x[:n], x[n]; z = d - (e[a1] - e[a0]) - v * q; sg = 1.48 * np.median(np.abs(z)); w = 1 / (1 + (z / (1.5 * sg)) ** 2)
    e -= np.median(e); big = e.max() - e.min(); print("%d pairs of points; exposure from %+.2f to %+.2f stops over the shot, corners %.2f stops darker; every eighth frame: %s" % (len(A), e.min(), e.max(), -v * (1 + (c["h"] / c["w"]) ** 2), " ".join("%+.2f" % q for q in e[::8])))
    if big < 0.15: e[:] = 0; print("less than 0.15 stops: the camera held its exposure")
    json.dump(dict(stops={q: round(float(t), 3) for q, t in zip(N, e)}, corner=float(v)), open(run + "/film_drift.json", "w"))

def samples(run, d):
    out = []
    for f in sorted(glob.glob(d + "/f_*.npy")):
        n = os.path.basename(f)[:-4]; L = light(f) * drifted(run, n); I = cv2.imread("%s/frames/%s.png" % (run, n))[..., ::-1] / 255.0; q = cv2.imread("%s/ids/%s.png" % (run, n), cv2.IMREAD_UNCHANGED); assert q is not None, "silhouettes of %s first" % n
        ids = np.where(q[..., 3] > 127, (q[..., 2] // 8).astype(int) + 32 * (q[..., 1] // 8).astype(int) + 1024 * (q[..., 0] // 8).astype(int), 0); V = veil(L); y = L @ [0.2126, 0.7152, 0.0722]; free = cv2.erode(cv2.imread("%s/still/%s.png" % (run, n), 0), np.ones((9, 9))) > 0 if os.path.isdir(run + "/still") else np.ones(ids.shape, bool)      # bonnet and captions are no part of the scene
        for i in np.unique(ids):
            m = (cv2.erode((ids == i).astype(np.uint8), np.ones((5, 5))) > 0) & free
            if m.sum() < 400: continue
            t, sep = otsu(np.log(y[m] + 1e-4)); parts = [m & (np.log(y + 1e-4) > t), m & (np.log(y + 1e-4) <= t)] if sep > 0.75 else [m]
            for p in parts:
                if p.sum() >= 200: out.append((n, int(i), np.median(L[p], 0), np.median(I[p], 0), int(p.sum()), np.median(V[p], 0)))
    return out

def fit(run, d):
    from scipy.optimize import least_squares
    S = samples(run, d); fr = sorted({s[0] for s in S}); held = set(fr[3::4]); a = [s for s in S if s[0] not in held]; h = [s for s in S if s[0] in held]; VL, L, I, w = np.array([s[5] for s in a]), np.array([s[2] for s in a]), np.array([s[3] for s in a]), np.sqrt(np.sqrt([s[4] for s in a])); w /= w.mean(); g0 = float(np.clip(np.median(np.log2(np.maximum(I, 0.02) ** 2.2 / np.maximum(L, 1e-4))), -3.9, 3.9)); ok = (I.max(1) < 0.985) & (I.min(1) > 0.004)
    r = least_squares(lambda q: ((film(L[ok], q, VL[ok]) - I[ok]) * w[ok, None]).ravel(), [g0, 1, 1, 1, 0.02, 0.01], bounds=([-4, 0.4, 0.4, 0.9, 0, 0], [4, 2.5, 2.5, 1.1, 0.125, 0.15]), loss="soft_l1", f_scale=0.03); q = r.x; err = lambda s: float(np.median(np.abs(film(np.array([x[2] for x in s]), q, np.array([x[5] for x in s])) - np.array([x[3] for x in s])).mean(1)) * 255) if s else float("nan")
    json.dump(dict(exposure=q[0], white=[q[1], 1.0, q[2]], curve=q[3], veil=q[5], shoulder=1 / max(q[4], 1e-6), q=q.tolist()), open(run + "/film.json", "w")); print("%d values of %d frames. Exposure %+.2f stops, white %.2f 1 %.2f, curve %.3f, veil %.3f, shoulder %s\nmiddle error: %.1f of 255 on the fitted frames, %.1f on the frames kept out" % (len(a), len(fr), q[0], q[1], q[2], q[3], q[5], "none" if q[4] < 1e-3 else "%.1f" % (1 / q[4]), err(a), err(h)))
    if min(q[3] - 0.9, 1.1 - q[3]) < 1e-3 or q[4] > 0.124: print("AT ITS BOUNDS: do not trust it, look for the fault in light or paint")
    leg = {v: k for k, v in json.load(open(run + "/ids/legend.json")).items()}; e = {}
    for s in S: e.setdefault(leg.get(s[1], "sky"), []).append(film(s[2], q, s[5]) - s[3])
    print("furthest off (ours minus film, of 255):\n" + "\n".join("  %-22s %+4.0f %+4.0f %+4.0f" % (k, *(255 * np.mean(v, 0))) for k, v in sorted(e.items(), key=lambda t: -np.abs(np.mean(t[1], 0)).max())[:8]))

def share(run, d):
    from scipy.optimize import least_squares
    P = np.r_[2, 5, 10, 18, 27, 37, 47, 57, 67, 77, 86, 93]; row = []; lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    for f in sorted(glob.glob(d + "/f_*.npy")):
        n = os.path.basename(f)[:-4]; L = light(f) * drifted(run, n); V = veil(L); I = cv2.imread("%s/frames/%s.png" % (run, n))[..., ::-1].astype(np.float32) / 255; ok = np.ones(L.shape[:2], bool)
        if os.path.isdir(run + "/still"): ok = cv2.erode(cv2.imread("%s/still/%s.png" % (run, n), 0), np.ones((9, 9))) > 0
        g = np.zeros_like(ok); g[2::4, 2::4] = 1; g &= ok; b = lambda q: cv2.GaussianBlur(q.astype(np.float32), (0, 0), 2)[g]; row.append((n, b(L), b(V), b(I)))
    held = {q[0] for q in row[3::4]}
    def curve(q, rows):
        a = np.concatenate([film(x[1], q, x[2]) for x in rows]); b = np.concatenate([x[3] for x in rows]); y = lambda t: t @ np.array([0.2126, 0.7152, 0.0722]); ya, yb = y(a), y(b); sky = lambda t: (t > 0.86).mean(); return np.percentile(ya[ya < 0.86], P) - np.percentile(yb[yb < 0.86], P), [np.median(a[(ya > 0.12) & (ya < 0.6), i] - ya[(ya > 0.12) & (ya < 0.6)]) - np.median(b[(yb > 0.12) & (yb < 0.6), i] - yb[(yb > 0.12) & (yb < 0.6)]) for i in (0, 2)], sky(ya) - sky(yb)
    A, B = [q for q in row if q[0] not in held], [q for q in row if q[0] in held]
    def cost(q): a, w, k = curve(q, A); return np.r_[a * 3, np.array(w) * 6, k * 1.5, (q[3] - 1) * 0.3, q[5] * 0.5]
    best = min((least_squares(cost, [g0, 1, 1, 1, 0.05, 0.005, 0.005], bounds=([-4, 0.4, 0.4, 0.9, 0, 0, 0], [4, 2.5, 2.5, 1.35, 0.3, 0.15, 0.05]), diff_step=0.02) for g0 in (-0.3, 0.6)), key=lambda t: t.cost); q = best.x; e = lambda rows: 255 * np.abs(curve(q, rows)[0]).mean() if rows else float("nan")
    json.dump(dict(exposure=q[0], white=[q[1], 1.0, q[2]], curve=q[3], veil=q[5], black=q[6], shoulder=1 / max(q[4], 1e-6), q=q.tolist(), by="share"), open(run + "/film.json", "w")); print("by share, %d frames. Exposure %+.2f stops, white %.2f 1 %.2f, curve %.3f, veil %.3f, black %.4f, shoulder %.1f\nshares of dark and light off by %.1f of 255 on the fitted frames, %.1f on the frames kept out" % (len(row), q[0], q[1], q[2], q[3], q[5], q[6], 1 / max(q[4], 1e-6), e(A), e(B)))
    for x in row: a = curve(q, [x])[0] * 255; print("  %s dark %+4.0f  middle %+4.0f  light %+4.0f   sky %+.2f%s" % (x[0], a[:4].mean(), a[4:8].mean(), a[8:].mean(), curve(q, [x])[2], "  kept out" if x[0] in held else ""))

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
    if a[:1] == ["drift"] and len(a) > 1: drift(a[1]); sys.exit()
    if len(a) < 3: sys.exit(__doc__)
    if a[0] == "fit": (share if "--share" in a else fit)(a[1], a[2])
    elif a[0] == "apply":
        q = json.load(open(a[1] + "/film.json"))["q"]
        for f in glob.glob(a[2] + "/*.npy"): L = light(f) * drifted(a[1], os.path.basename(f)[:-4]); cv2.imwrite(f[:-4] + ".png", np.rint(film(L, q, veil(L))[..., ::-1] * 255).astype(np.uint8))
        print("done")
    else: numbers(a[1], a[2:])
