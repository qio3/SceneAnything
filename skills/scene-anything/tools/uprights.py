"""Trunks, posts, poles, masts from above: every upright line of every frame is a ray on the plan, a thing that stands is where the rays of many frames meet.
Carries the layout where the plan of depth.py stays empty: a drive through a wood, a street with lamps. Needs cameras.json after `world` and depth.py sweep of every second to fourth frame:
a line votes only as far away as the depth beside it says (rays alone cross everywhere when the camera drives ahead).

  uprights.py find <run> [--reach 70] [--least 6]      uprights.json: x, y, foot and top seen (m), width, frames; uprights.jpg: the plan with the path; uprights_check.jpg: found things drawn into the frames. LOOK at both
Foot and top are what the lines showed, not the ends of the tree: a foot behind grass is higher, a top above the picture is cut. <run>/still masks bonnet and captions."""
import json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cameras import load, project, opt

def lines(run, c):
    out = []; det = cv2.createLineSegmentDetector()
    for i, f in enumerate(c["frames"]):
        g = cv2.imread("%s/frames/%s.png" % (run, f["name"]), 0); l = det.detect(g)[0]
        if l is None: continue
        l = l.reshape(-1, 4); up = l[:, 1] < l[:, 3]; l = np.where(up[:, None], l, l[:, [2, 3, 0, 1]])                          # x0,y0 is the upper end
        n = np.hypot(l[:, 2] - l[:, 0], l[:, 3] - l[:, 1]); mid = (l[:, :2] + l[:, 2:]) / 2
        a = np.c_[(l[:, 0] - c["cx"]) / c["f"], (l[:, 1] - c["cy"]) / c["f"], np.ones(len(l))] @ f["R"]; b = np.c_[(l[:, 2] - c["cx"]) / c["f"], (l[:, 3] - c["cy"]) / c["f"], np.ones(len(l))] @ f["R"]
        q = np.cross(a, b); lean = np.degrees(np.arcsin(np.clip(np.abs(q[:, 2]) / np.linalg.norm(q, axis=1), 0, 1))); k = (n > max(14, 0.02 * c["h"])) & (lean < 3.5)
        if os.path.isdir(run + "/still"): m = cv2.erode(cv2.imread("%s/still/%s.png" % (run, f["name"]), 0), np.ones((25, 25))); k &= m[np.clip(mid[:, 1], 0, c["h"] - 1).astype(int), np.clip(mid[:, 0], 0, c["w"] - 1).astype(int)] > 0
        g = cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32); s = np.clip(mid[:, 0:1] + [[-4, 4]], 0, c["w"] - 1).astype(int); my = np.clip(mid[:, 1], 0, c["h"] - 1).astype(int); side = np.sign(g[my, s[:, 1]] - g[my, s[:, 0]])      # +1: brighter to the right = right edge of a dark thing
        d = (a + b) / 2; d[:, 2] = 0; o = -f["R"].T @ f["t"]
        z = "%s/depth/%s.npz" % (run, f["name"]); z = np.load(z)["inv"] if os.path.exists(z) else None; zi = z; zs = 1.0 if z is None else z.shape[1] / c["w"]
        for j in np.flatnonzero(k):
            far = 0.0
            if z is not None:                                                                          # depth on the darker, that is the wooden, side of the line
                v = np.linspace(0.08, 0.92, 24); px = l[j, 0] + (l[j, 2] - l[j, 0]) * v; py = l[j, 1] + (l[j, 3] - l[j, 1]) * v; w = -side[j] * np.array([2, 4, 6]); xx, yy = np.clip(px[:, None] + w, 0, c["w"] - 1).astype(int), np.clip(np.repeat(py[:, None], 3, 1), 0, c["h"] - 1).astype(int); q = zi[(yy * zs).astype(int), (xx * zs).astype(int)].ravel(); q = q[q > 0]
                if len(q) > 20:
                    m = np.median(q)
                    if np.mean(np.abs(q / m - 1) < 0.12) > 0.6: far = float(np.linalg.norm(a[j, :2]) / m)
            out.append((i, *o, *(d[j, :2] / np.linalg.norm(d[j, :2])), n[j], side[j], a[j, 2] / np.linalg.norm(a[j, :2]), b[j, 2] / np.linalg.norm(b[j, :2]), far))
    return np.array(out)

def find(a):
    run = a[0]; c, _ = load(run); reach, least = float(opt(a, "--reach", 70)), int(opt(a, "--least", 6)); L = lines(run, c); cell = 0.25; C = np.array([-f["R"].T @ f["t"] for f in c["frames"]]); lo = C[:, :2].min(0) - reach; size = np.ceil((C[:, :2].max(0) + reach - lo) / cell).astype(int); fr, o, d, n, side, far_ = L[:, 0].astype(int), L[:, 1:3], L[:, 4:6], L[:, 6], L[:, 7], L[:, 10]; left0 = far_ > 0; print("%d of %d lines know how far they are" % (left0.sum(), len(L)))
    T = np.arange(3, reach, cell * 0.8); left = np.ones(len(L), bool); found = []
    def vote(k):
        V = np.zeros(size[::-1], np.float32)
        for i in np.unique(fr[k]):                                                                     # a frame votes once for a place, whatever the number of its lines there
            j = k & (fr == i); p = ((o[j][:, None] + d[j][:, None] * T[None, :, None] - lo) / cell).astype(int); w = np.minimum(n[j], 120)[:, None] / 60 * np.exp(-0.5 * ((T[None] / far_[j][:, None] - 1) / 0.07) ** 2); w[w < 0.05] = 0; ok = (p >= 0).all(2) & (p < size).all(2); F = np.zeros_like(V); np.maximum.at(F, (p[..., 1][ok], p[..., 0][ok]), w[ok].astype(np.float32)); V += F
        return cv2.GaussianBlur(V, (0, 0), 1.0)
    V0 = V = vote(left & left0)
    for turn in range(400):
        y, x = np.unravel_index(int(V.argmax()), V.shape); p = lo + (np.array([x, y]) + 0.5) * cell; ok = False
        for _ in range(6):
            r = p - o; t = (r * d).sum(1); e = r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]; k = left & (t > 2) & (np.abs(e) < 0.12 + 0.006 * t) & (~left0 | (np.abs(t / np.maximum(far_, 0.1) - 1) < 0.2))
            if len(np.unique(fr[k & left0])) < 3 or len(np.unique(fr[k])) < least: break
            N = np.c_[d[k][:, 1], -d[k][:, 0]]; w = n[k] / t[k]; q = np.linalg.lstsq(N * w[:, None], (N * o[k]).sum(1) * w, rcond=None)[0]
            if np.linalg.norm(q - p) > 3: break
            p = q; ok = True
        F = np.unique(fr[k]) if ok else []; far = np.linalg.norm(C[F][:, :2] - p, axis=1) if ok else np.array([0]); u = (C[F][:, :2] - p) / far[:, None] if ok else None; turn_ = np.degrees(np.arccos(np.clip((u @ u.T).min(), -1, 1))) if ok else 0
        if ok and len(F) >= least and turn_ > 4:
            tt, ee, ss = t[k], e[k], side[k]; z = np.c_[L[k][:, 3] + tt * L[k][:, 8], L[k][:, 3] + tt * L[k][:, 9]]; R_, L_ = ee[ss > 0], ee[ss < 0]; wd = abs(float(np.median(R_) - np.median(L_))) if len(R_) > 2 and len(L_) > 2 else 0.0
            found.append(dict(x=round(float(p[0]), 2), y=round(float(p[1]), 2), foot=round(float(np.percentile(z[:, 1], 10)), 2), top=round(float(np.percentile(z[:, 0], 92)), 2), width=round(wd, 2), frames=len(F), seen=[c["frames"][int(F[0])]["name"], c["frames"][int(F[-1])]["name"]], angle=round(float(turn_), 1), nearest=round(float(far.min()), 1))); left &= ~k; bx = ((p - lo) / cell).astype(int); V = vote(left & left0) if turn % 6 == 0 else V; cv2.circle(V, tuple(map(int, bx)), 5, 0, -1)
        else: cv2.circle(V, (int(x), int(y)), 3, 0, -1)
        if V.max() < 1.2: break
    found.sort(key=lambda q: q["y"]); json.dump(found, open(run + "/uprights.json", "w"), indent=0); im = cv2.applyColorMap(np.clip(V0 / np.percentile(V0, 99.8) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_BONE); s = 3; im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST); w2p = lambda p: tuple(((np.asarray(p) - lo) / cell * s).astype(int).tolist())
    for q, r in zip(C[:-1], C[1:]): cv2.line(im, w2p(q[:2]), w2p(r[:2]), (80, 220, 255), 2)
    for i, q in enumerate(found): cv2.circle(im, w2p((q["x"], q["y"])), 5, (80, 255, 80) if q["frames"] > 12 else (0, 160, 255), 2)
    im = im[::-1].copy(); cv2.line(im, (20, 20), (20 + int(20 / cell * s), 20), (255, 255, 255), 5); cv2.putText(im, "20 m", (24, 50), 0, 0.8, (255, 255, 255), 2); cv2.imwrite(run + "/uprights.jpg", im, [1, 88]); rows = []
    for i in np.linspace(0, len(C) - 1, 6).astype(int):
        f = c["frames"][i]; g = cv2.imread("%s/frames/%s.png" % (run, f["name"]))
        for j, q in enumerate(found):
            if not q["seen"][0] <= f["name"] <= q["seen"][1]: continue
            p, dep = project(c, f, [[q["x"], q["y"], q["foot"]], [q["x"], q["y"], q["top"]]])
            if dep.min() > 1: cv2.line(g, tuple(map(int, np.clip(p[0], -5000, 5000))), tuple(map(int, np.clip(p[1], -5000, 5000))), (80, 255, 80), 1, cv2.LINE_AA); cv2.putText(g, str(j), (int(np.clip(p[0][0], -5000, 5000)) + 2, int(np.clip(p[0][1], -5000, 5000))), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(g, f["name"], (8, 24), 0, 0.7, (255, 255, 255), 2); rows.append(cv2.resize(g, (900, round(900 * c["h"] / c["w"]))))
    cv2.imwrite(run + "/uprights_check.jpg", np.vstack([np.hstack(rows[i:i + 2]) for i in (0, 2, 4)]), [1, 90]); print("%d upright lines, %d things that stand (%d seen in more than 12 frames). uprights.jpg, uprights_check.jpg: LOOK at them" % (len(L), len(found), sum(q["frames"] > 12 for q in found)))

if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2 or a[0] != "find" or "-h" in a or "--help" in a: sys.exit(__doc__)
    find(a[1:])
