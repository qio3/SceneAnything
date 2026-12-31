"""Dense depth on the solved cameras and the plan of the place: ground, shore, heights of roofs and trees. For everything larger than a yard this carries the layout.
Needs torch with CUDA, about 4 GB on the card for 1280 x 720; 3 to 5 s a frame. --near and --far come from the solved points unless given. Works on cameras.json after `world` (metres, z up); before it in the solver's units.

  depth.py sweep <run> [--frames 1,8,16,24,32,40,48] [--near m --far m] [--layers 192]      depth/f_0001.npz (1/depth, cost) + depth/f_0001.jpg
  depth.py plan <run> [--cell 1.0]        what several frames agree on, seen from above: plan.npz (top, low, above, colour, count, x0, y0, cell), plan_above.jpg (height over the ground: houses, trees, posts),
                                        plan_height.jpg (height over zero: hills), plan_colour.jpg; +y is up, the bar gives metres. cloud.npz
  depth.py along <run> [--half 25] [--far 45]     a drive: the plan above stays nearly empty there. After cameras.py road: height of the ground, top of the growth and colour beside the road, metres along and across it: along.npz (mid = surface as seen: road, mown grass; low = below the growth, but noisy by 0.2 m), along.jpg
A town with hills behind it: set --far to what has to be built from the plan, the layers are then dense enough there.
Read off plan.npz: footprints, turns, roof heights (top), ground (low), shoreline. Depth near the border of the picture and on water or sky is worthless: the plan keeps only what at least three frames agree on."""
import json, os, sys, time
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def opt(a, k, d=None): return a[a.index(k) + 1] if k in a else d
def cams(run): c = json.load(open(run + "/cameras.json")); F = {int(f["name"][2:]): (np.array(f["R"]), np.array(f["t"])) for f in c["frames"]}; return c, F

def sweep(a):
    import torch, torch.nn.functional as nn
    torch.set_grad_enabled(False); run = a[0]; c, F = cams(run); k = sorted(F); dev = "cuda" if torch.cuda.is_available() else "cpu"; s = min(1.0, 1280 / c["w"]); W, H = round(c["w"] * s), round(c["h"] * s); K = np.array([[c["f"] * s, 0, c["cx"] * s], [0, c["f"] * s, c["cy"] * s], [0, 0, 1.0]]); Ki = np.linalg.inv(K); T = lambda m: torch.tensor(m, device=dev, dtype=torch.float32)
    fr = [int(q) for q in opt(a, "--frames").split(",")] if opt(a, "--frames") else [k[i] for i in np.linspace(0, len(k) - 1, min(12, len(k))).astype(int)]; X = np.load(run + "/points.npz")["xyz"]; z = np.concatenate([(X @ F[i][0].T + F[i][1])[:, 2] for i in fr]); z = z[z > 0]; near, far = float(opt(a, "--near", 0.7 * np.percentile(z, 1))), float(opt(a, "--far", 2.5 * np.percentile(z, 98))); D = int(opt(a, "--layers", 192)); inv = torch.linspace(1 / far, 1 / near, D, device=dev)
    C = {i: -F[i][0].T @ F[i][1] for i in k}; mid = float(np.median(z)); box = lambda x: nn.avg_pool2d(x, 7, 1, 3, count_include_pad=False); G = {}; os.makedirs(run + "/depth", exist_ok=True)
    def lab(i):
        if i not in G: im = cv2.resize(cv2.imread("%s/frames/f_%04d.png" % (run, i)), (W, H), interpolation=cv2.INTER_AREA); G[i] = T(cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)).permute(2, 0, 1) / 255
        return G[i]
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"); P = T(Ki) @ torch.stack([xx, yy, torch.ones_like(xx)]).float().reshape(3, -1); print("depth %.3g to %.3g, %d layers" % (near, far, D))
    def smooth(V, p2):                                                                              # semi-global matching, four ways
        S = torch.zeros_like(V)
        for ax in (1, 2):
            for rev in (0, 1):
                E = V.flip(ax) if rev else V; Q = p2[ax - 1].flip(ax - 1) if rev else p2[ax - 1]; L = torch.zeros_like(V); last = None
                for i in range(V.shape[ax]):
                    q = E.select(ax, i).float()
                    if last is not None: m = last.min(0, keepdim=True)[0]; up = torch.cat([last[1:], last[-1:] + 9]); dn = torch.cat([last[:1] + 9, last[:-1]]); q = q + torch.minimum(torch.minimum(last, torch.minimum(up, dn) + 0.05), m + Q.select(ax - 1, i)[None]) - m
                    last = q; L.select(ax, i).copy_(q)
                S += L.flip(ax) if rev else L
        return S
    for r in fr:
        t0 = time.time(); A = lab(r); mA = box(A[None])[0]; vA = (box((A ** 2)[None])[0] - mA ** 2).sum(0); d = sorted((abs(np.linalg.norm(C[i] - C[r]) / mid - q), i) for q in (0.05, 0.10, 0.18) for i in k if i != r); src = []
        for q in (0.04, 0.08, 0.14, 0.22):                                                          # partners whose distance is a fair share of the depth, on both sides
            for side in (-1, 1): g = [i for i in k if (i - r) * side > 0]; g and src.append(min(g, key=lambda i: abs(np.linalg.norm(C[i] - C[r]) / mid - q)))
        src = sorted(set(src)); V = torch.zeros((D, H, W), dtype=torch.float16, device=dev)
        for n in range(D):
            cs = []
            for i in src:
                R = F[i][0] @ F[r][0].T; t = F[i][1] - R @ F[r][1]; q = T(K @ R) @ P / inv[n] + T(K @ t)[:, None]; u = q[:2] / q[2:].clamp(min=1e-3 * near); g = torch.stack([u[0] / (W - 1) * 2 - 1, u[1] / (H - 1) * 2 - 1], -1).reshape(1, H, W, 2); B = nn.grid_sample(lab(i)[None], g, align_corners=True)[0]; ok = (g.abs() < 1).all(-1)[0] & (q[2].reshape(H, W) > 0.3 * near); mB = box(B[None])[0]; vB = (box((B ** 2)[None])[0] - mB ** 2).sum(0); e = 1 - ((box((A * B)[None])[0] - mA * mB).sum(0) + 2e-5).div(torch.sqrt((vA + 2e-5) * (vB + 2e-5))).clamp(-1, 1) + 0.5 * (mA - mB).abs().sum(0).clamp(max=0.5); cs.append(torch.where(ok, e, torch.full_like(e, 9.0)))
            e = torch.stack(cs).sort(0)[0][: max(2, len(src) // 2)]; w = (e < 8).float(); V[n] = (e * w).sum(0) / w.sum(0).clamp(min=1) + (w.sum(0) < 2) * 1.0
        gy = nn.pad((A[0][1:] - A[0][:-1]).abs()[None, None], (0, 0, 1, 0))[0, 0]; gx = nn.pad((A[0][:, 1:] - A[0][:, :-1]).abs()[None, None], (1, 0, 0, 0))[0, 0]; S = smooth(V, [(0.9 * torch.exp(-g * 14)).clamp(min=0.12) for g in (gy, gx)]); i = S.min(0)[1].clamp(1, D - 2); x, y, w = [S.gather(0, (i + o)[None])[0].float() for o in (-1, 0, 1)]; iv = inv[0] + (i + ((x - w) / (2 * (x - 2 * y + w)).clamp(min=1e-4)).clamp(-0.5, 0.5)) * (inv[1] - inv[0]); cost = V.gather(0, i[None])[0].float(); del V, S
        n = "%s/depth/f_%04d" % (run, r); np.savez_compressed(n + ".npz", inv=iv.cpu().numpy().astype(np.float32), cost=cost.half().cpu().numpy(), scale=s); q = iv.cpu().numpy(); cv2.imwrite(n + ".jpg", cv2.applyColorMap((255 * np.clip((q - 1 / far) / (np.percentile(q, 99) - 1 / far + 1e-9), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)); print("frame %d with %s: %.0f s" % (r, src, time.time() - t0), flush=True)

def plan(a):
    run = a[0]; c, F = cams(run); fr = sorted(int(f[2:6]) for f in os.listdir(run + "/depth") if f.endswith(".npz")); D = {i: np.load("%s/depth/f_%04d.npz" % (run, i)) for i in fr}; s = float(D[fr[0]]["scale"]); inv = {i: D[i]["inv"] for i in fr}; H, W = inv[fr[0]].shape; f, cx, cy = c["f"] * s, c["cx"] * s, c["cy"] * s; yy, xx = np.mgrid[0:H, 0:W]; ray = np.stack([(xx - cx) / f, (yy - cy) / f, np.ones_like(xx)], -1).reshape(-1, 3).astype(np.float32); out = []; lo = min(q.min() for q in inv.values())
    for i in fr:
        R, t = F[i]; iv = inv[i].ravel(); ok = (iv > lo * 1.3) & (D[i]["cost"].ravel() < 0.45); X = (ray[ok] / iv[ok][:, None] - t) @ R; v = np.zeros(len(X), int); n = np.zeros(len(X), int)
        for j in fr:
            if j == i: continue
            q = X @ F[j][0].T + F[j][1]; u, w = f * q[:, 0] / np.maximum(q[:, 2], 1e-6) + cx, f * q[:, 1] / np.maximum(q[:, 2], 1e-6) + cy; g = (q[:, 2] > 0) & (u >= 0) & (u < W - 1) & (w >= 0) & (w < H - 1); e = np.zeros(len(X), np.float32); e[g] = inv[j][w[g].round().astype(int), u[g].round().astype(int)]; n += g; v += g & (np.abs(e * q[:, 2] - 1) < 0.02)
        k = v >= np.maximum(min(3, len(fr) - 1), n * 0.4); im = cv2.resize(cv2.imread("%s/frames/f_%04d.png" % (run, i)), (W, H), interpolation=cv2.INTER_AREA).reshape(-1, 3)[ok][k]; out.append(np.c_[X[k], im].astype(np.float32)); print("frame %d: %d of %d agreed" % (i, k.sum(), ok.sum()))
    A = np.concatenate(out); np.savez_compressed(run + "/cloud.npz", xyz=A[:, :3], bgr=A[:, 3:].astype(np.uint8)); L = np.percentile(A[:, :2], [0.5, 99.5], axis=0); cell = float(opt(a, "--cell", max((L[1] - L[0]).max() / 900, 1e-6))); x0, y0 = L[0]; nx, ny = np.ceil((L[1] - L[0]) / cell).astype(int) + 1; ix, iy = ((A[:, 0] - x0) / cell).astype(int), ((A[:, 1] - y0) / cell).astype(int); g = (A[:, 0] >= x0) & (A[:, 1] >= y0) & (ix < nx) & (iy < ny); A, key = A[g], (iy * nx + ix)[g]; o = np.lexsort((A[:, 2], key)); A, key = A[o], key[o]; first = np.flatnonzero(np.r_[True, np.diff(key) > 0]); cnt = np.diff(np.r_[first, len(key)]); u = key[first]; top, low = np.full(ny * nx, np.nan), np.full(ny * nx, np.nan); col = np.zeros((ny * nx, 3), np.uint8); hi = first + (0.9 * (cnt - 1)).astype(int); top[u] = A[hi, 2]; low[u] = A[first + (0.1 * (cnt - 1)).astype(int), 2]; col[u] = A[hi, 3:]; N = np.zeros(ny * nx, int); N[u] = cnt; top, low, N, col = top.reshape(ny, nx), low.reshape(ny, nx), N.reshape(ny, nx), col.reshape(ny, nx, 3)
    house = float(opt(a, "--house", (25.0 if cell > 0.2 else 5.0) if c.get("metres") else 40 * cell)); b = max(2, int(house / cell / 2)); H2, W2 = -(-ny // b), -(-nx // b); g = np.full((H2, W2), np.nan)              # the ground: low values of blocks half a house wide, lone wrong ones out, smooth between
    for y in range(H2):
        for x in range(W2): q = low[y * b:(y + 1) * b, x * b:(x + 1) * b]; q = q[np.isfinite(q)]; g[y, x] = np.percentile(q, 15) if len(q) > 0.08 * b * b else np.nan
    p = np.pad(g, 2, constant_values=np.nan); near = np.stack([p[2 + dy:H2 + 2 + dy, 2 + dx:W2 + 2 + dx] for dy in range(-2, 3) for dx in range(-2, 3)])
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore"); g = np.nanpercentile(near, 30, axis=0)
    w = np.isfinite(g).astype(np.float32); blur = lambda q: cv2.GaussianBlur(q, (0, 0), 1.0); G = blur(np.nan_to_num(g).astype(np.float32)) / np.maximum(blur(w), 1e-3); G = cv2.resize(G, (W2 * b, H2 * b), interpolation=cv2.INTER_LINEAR)[:ny, :nx]; above = np.maximum(top - G, 0)
    np.savez_compressed(run + "/plan.npz", top=top, low=low, above=above, count=N, colour=col, x0=x0, y0=y0, cell=cell); unit = "m" if c.get("metres") else "u"; L10 = next(q for e in range(-3, 6) for q in (10.0 ** e, 2 * 10.0 ** e, 5 * 10.0 ** e) if q / cell > nx / 8)
    def picture(name, v, lo, hi):
        q = v[::-1].copy() if v.ndim == 3 else cv2.applyColorMap((255 * np.clip((np.nan_to_num(v[::-1], nan=lo) - lo) / (hi - lo + 1e-9), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO); q[N[::-1] == 0] = 0; q = cv2.copyMakeBorder(q, 0, 26, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)); w = int(L10 / cell); cv2.line(q, (8, ny + 13), (8 + w, ny + 13), (255, 255, 255), 3); cv2.putText(q, "%g %s%s" % (L10, unit, "" if v.ndim == 3 else "    blue %.1f, red %.1f %s" % (lo, hi, unit)), (16 + w, ny + 18), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA); cv2.imwrite(run + "/" + name, q, [1, 92])
    lo, hi = np.nanpercentile(top, [2, 98]); picture("plan_height.jpg", top, lo, hi); picture("plan_above.jpg", above, 0.0, float(np.nanpercentile(above, 97))); picture("plan_colour.jpg", col, 0, 1); print("plan %d x %d cells of %.3g %s, x from %.1f, y from %.1f, heights %.1f to %.1f, %.0f %% of the cells known. Look at plan_above.jpg and plan_colour.jpg" % (nx, ny, cell, unit, x0, y0, lo, hi, 100 * (N > 0).mean()))

def along(a):
    """what lies beside a road, in the road's own coordinates: metres along the path, metres across it (+ right), height over the road there"""
    run = a[0]; c = json.load(open(run + "/cameras.json")); [f.update(R=np.array(f["R"]), t=np.array(f["t"])) for f in c["frames"]]; R = np.load(run + "/road.npz"); S, P, N = R["along"], R["place"], R["right"]; half, sx, sw = float(opt(a, "--half", 25)), 2.0, 0.5; ns, nw = int(S[-1] / sx) + 1, int(2 * half / sw); names = {f["name"]: f for f in c["frames"]}; rows = []
    for k, n in enumerate(sorted(q[:-4] for q in os.listdir(run + "/depth") if q.endswith(".npz"))):
        f = names[n]; z = np.load(run + "/depth/" + n + ".npz"); iv = z["inv"]; cost = z["cost"]; h, w = iv.shape; q = c["w"] / w; im = cv2.resize(cv2.imread("%s/frames/%s.png" % (run, n)), (w, h), interpolation=cv2.INTER_AREA); near = cv2.medianBlur(iv, 5); ok = (cost < 0.4) & (iv > 1 / float(opt(a, "--far", 45))) & (np.abs(iv / np.maximum(near, 1e-9) - 1) < 0.03) & (np.abs(cv2.blur(iv, (9, 9)) / np.maximum(iv, 1e-9) - 1) < 0.06)
        if os.path.isdir(run + "/still"): ok &= cv2.resize(cv2.erode(cv2.imread("%s/still/%s.png" % (run, n), 0), np.ones((15, 15))), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        ok &= im.min(2) < 215                                                                       # the bright sky takes its depth from what stands before it
        y, x = np.nonzero(ok); y, x = y[::2], x[::2]; d = 1 / iv[y, x]; X = (np.c_[((x + 0.5) * q - c["cx"]) / c["f"] * d, ((y + 0.5) * q - c["cy"]) / c["f"] * d, d] - f["t"]) @ f["R"]; g = P[:: max(1, int(0.5 / (S[1] - S[0])))]; j = np.concatenate([np.linalg.norm(X[i:i + 20000, None, :2] - g[None, :, :2], axis=2).argmin(1) for i in range(0, len(X), 20000)]) * max(1, int(0.5 / (S[1] - S[0])))
        e = ((X - P[j]) * N[j]).sum(1); keep = (np.abs(e) < half) & (j > 0) & (j < len(S) - 1); rows.append(np.c_[S[j], e, X[:, 2] - P[j][:, 2], np.full(len(X), k), im[y, x]][keep].astype(np.float32))
    A = np.vstack(rows); cs, cw = (A[:, 0] / sx).astype(int), ((A[:, 1] + half) / sw).astype(int); key = cs * nw + cw; o = np.argsort(key, kind="stable"); A, key = A[o], key[o]; cut = np.flatnonzero(np.diff(key)) + 1; low, mid, top, cnt = [np.full((ns, nw), np.nan, np.float32) for _ in range(4)]; col = np.zeros((ns, nw, 3), np.uint8)
    for g in np.split(np.arange(len(A)), cut):
        q = A[g]; i, j = divmod(int(key[g[0]]), nw)
        if i < ns and j < nw and len(np.unique(q[:, 3])) >= 3 and len(q) >= 25: low[i, j], mid[i, j], top[i, j] = np.percentile(q[:, 2], [12, 50, 90]); cnt[i, j] = len(np.unique(q[:, 3])); col[i, j] = np.median(q[:, 4:], 0)
    np.savez_compressed(run + "/along.npz", low=low, mid=mid, top=top, count=cnt, colour=col, step_along=sx, step_across=sw, half=half); k = 14; rows = []
    for t, v in (("height over the road, middle of what was seen, m: blue -1, green 0, red +3", mid), ("top of what grows there, m: blue 0, red +6", top)):
        lo, hi = (-1, 3) if v is mid else (0, 6); g = cv2.applyColorMap(np.clip((np.nan_to_num(v) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); g[np.isnan(v)] = 0; rows.append((t, g))
    rows.append(("colour in the frames", col)); out = []
    for t, g in rows:
        g = cv2.resize(g.transpose(1, 0, 2), None, fx=k * 1.4, fy=k * 0.7, interpolation=cv2.INTER_NEAREST); y0 = int(half / sw * k * 0.7); cv2.line(g, (0, y0), (g.shape[1], y0), (255, 255, 255), 1)
        for m in range(0, ns * int(sx), 10): x = int(m / sx * k * 1.4); cv2.line(g, (x, y0 - 5), (x, y0 + 5), (255, 255, 255), 1); cv2.putText(g, "%d" % m, (x + 2, y0 + 16), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        for m in range(-int(half) // 5 * 5, int(half), 5): y = int((m + half) / sw * k * 0.7); cv2.putText(g, "%+d" % m, (2, y + 4), 0, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(g, t, (40, 18), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA); out += [g, np.full((8, g.shape[1], 3), 90, np.uint8)]
    cv2.imwrite(run + "/along.jpg", np.vstack(out), [1, 90]); print("along.jpg, along.npz: %d x %d cells of %g x %g m beside the road, %.0f %% known" % (ns, nw, sx, sw, 100 * np.isfinite(low).mean()))

if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("sweep", "plan", "along") or "--help" in a or "-h" in a: sys.exit(__doc__)
    dict(sweep=sweep, plan=plan, along=along)[a[0]](a[1:])
