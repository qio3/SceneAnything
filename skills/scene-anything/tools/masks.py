"""Outlines come from segmentation models, never from an agent's hand. Open weights, first call downloads them (1 to 2 GB).

  masks.py regions <run> [--every 6]                     every pixel a class (Mask2Former, ADE20K): regions/f_0001.png + regions/shares.txt + sheet. For what cannot be counted: sky, water, far town, belt of trees
  masks.py find <run> "blue barrel. door. window." --at f_0030 [--least .3]    things that can be counted (Grounding DINO boxes, SAM 2.1 outlines): masks/<class>_<nn>/f_0030.png
  masks.py box <run> <class> f_0030 x0,y0,x1,y1          one that find has missed
  masks.py parts <run> <thing> "leaf. stem." --at f_0030  the same inside one thing: masks/<thing>/parts/<part>_<nn>/
  masks.py track <run> --at f_0030 [--every 2]           follows the outlines of that frame through the shot (SAM 2.1 video), one identity each
Look at <run>/masks_<frame>.jpg against the frame after every call: wrong classes, merged neighbours, missed ones. A later key frame: find again, what overlaps a track by half is the same thing."""
import glob, json, os, sys
import cv2, numpy as np

SAM, DINO, M2F = "facebook/sam2.1-hiera-small", "IDEA-Research/grounding-dino-tiny", "facebook/mask2former-swin-small-ade-semantic"
def opt(a, k, d=None): return a[a.index(k) + 1] if k in a else d
def dev(): import torch; return "cuda" if torch.cuda.is_available() else "cpu"
def names(run): return sorted(os.path.basename(f)[:-4] for f in glob.glob(run + "/frames/f_*.png"))
def rgb(run, n): return cv2.imread("%s/frames/%s.png" % (run, n))[..., ::-1].copy()
def put(d, n, m): os.makedirs(d, exist_ok=True); cv2.imwrite("%s/%s.png" % (d, n), m.astype(np.uint8) * 255)
def get(d, n): m = cv2.imread("%s/%s.png" % (d, n), 0) if os.path.exists("%s/%s.png" % (d, n)) else None; return None if m is None else m > 127
def iou(a, b): u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0

def sheet(run, n, root):
    im = rgb(run, n)[..., ::-1].copy(); r = np.random.default_rng(3)
    for d in sorted(glob.glob(root + "/*/")):
        m = get(d, n)
        if m is None or not m.any(): continue
        col = tuple(int(x) for x in r.integers(60, 255, 3)); im[m] = (0.55 * im[m] + 0.45 * np.array(col)).astype(np.uint8); cv2.drawContours(im, cv2.findContours(m.astype(np.uint8), 0, 2)[0], -1, col, 1); y, x = np.argwhere(m).mean(0); cv2.putText(im, os.path.basename(d.rstrip("/\\")), (int(x) - 20, int(y)), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite("%s/masks_%s.jpg" % (run, n), im)

def outline(im, boxes):
    import torch
    from transformers import Sam2Model, Sam2Processor
    p, m = Sam2Processor.from_pretrained(SAM), Sam2Model.from_pretrained(SAM).to(dev()).eval(); x = p(images=im, input_boxes=[boxes], return_tensors="pt").to(dev())
    with torch.no_grad(): o = m(**x, multimask_output=False)
    return p.post_process_masks(o.pred_masks.cpu(), x["original_sizes"].cpu())[0][:, 0].numpy().astype(bool)

def boxes(im, words, least):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    p, m = AutoProcessor.from_pretrained(DINO), AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(dev()).eval(); out = []
    for w in [q.strip() for q in words.split(".") if q.strip()]:                                             # one class at a time: asked together their names run into each other
        x = p(images=im, text=w + ".", return_tensors="pt").to(dev())
        with torch.no_grad(): o = m(**x)
        r = p.post_process_grounded_object_detection(o, x["input_ids"], threshold=least, text_threshold=0.2, target_sizes=[im.shape[:2]])[0]; out += [(w.replace(" ", "_"), float(s), b.tolist()) for s, b in zip(r["scores"], r["boxes"])]
    out.sort(key=lambda q: -q[1]); keep = []
    for q in out:
        b = q[2]; A = (b[2] - b[0]) * (b[3] - b[1])
        if A > 0.8 * im.shape[0] * im.shape[1]: continue
        for k in keep:
            c = k[2]; I = max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1]))
            if I / (A + (c[2] - c[0]) * (c[3] - c[1]) - I) > 0.6: break
        else: keep.append(q)
    return keep

def add(root, n, found, ms):
    """new outlines get a folder; one that covers a known one by half is that one"""
    for (w, s, b), m in zip(found, ms):
        if m.sum() < 12: continue
        for d in sorted(glob.glob(root + "/*/")):
            o = get(d, n)
            if o is not None and iou(o, m) > 0.5: print("  %s %.2f is %s" % (w, s, os.path.basename(d.rstrip("/\\")))); break
        else:
            k = len(glob.glob("%s/%s_[0-9][0-9]*/" % (root, w))) + 1; put("%s/%s_%02d" % (root, w, k), n, m); print("  %s_%02d  score %.2f  %.2f %% of the frame" % (w, k, s, 100 * m.mean()))

def find(a, root=None, clip=None):
    run, words, n = a[0], a[1], opt(a, "--at"); im = rgb(run, n); off = (0, 0); view = im
    if clip is not None:                                                                                     # parts: the thing cut out and enlarged
        y, x = np.argwhere(clip).min(0), np.argwhere(clip).max(0); p = int(0.05 * max(x - y)) + 4; y0, x0 = np.maximum(y - p, 0); y1, x1 = np.minimum(x + p, im.shape[:2]); off = (x0, y0); view = im[y0:y1, x0:x1]; k = max(1.0, 800 / max(view.shape[:2])); view = cv2.resize(view, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    f = boxes(view, words, float(opt(a, "--least", 0.3)))
    if not f: print("nothing found; try other words or --least, or box"); return
    ms = outline(view, [q[2] for q in f])
    if clip is not None:
        full = []
        for m in ms: g = np.zeros(im.shape[:2], bool); s = cv2.resize(m.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0; g[y0:y1, x0:x1] = s; full.append(g & clip)
        ms = full
    root = root or run + "/masks"; add(root, n, f, ms); sheet(run, n, root)

def track(a):
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    run, n0 = a[0], opt(a, "--at"); ns = names(run); step = int(opt(a, "--every", 1)); i0 = ns.index(n0); ns = ns[i0 % step::step]; i0 = ns.index(n0); ds = [d for d in sorted(glob.glob(run + "/masks/*/")) if get(d, n0) is not None and get(d, n0).any()]; p, m = Sam2VideoProcessor.from_pretrained(SAM), Sam2VideoModel.from_pretrained(SAM, dtype=torch.float16 if dev() == "cuda" else None).to(dev()).eval(); size = None
    for back in (False, True):
        seq = ns[i0::-1] if back else ns[i0:]
        if len(seq) < 2: continue
        s = p.init_video_session(video=[rgb(run, n) for n in seq], inference_device=dev(), dtype=m.dtype, video_storage_device="cpu"); ids = list(range(1, len(ds) + 1)); p.add_inputs_to_inference_session(s, frame_idx=0, obj_ids=ids, input_masks=[get(d, n0) for d in ds])
        with torch.no_grad():
            m(s, frame_idx=0)
            for o in m.propagate_in_video_iterator(s):
                g = p.post_process_masks([o.pred_masks], original_sizes=[[s.video_height, s.video_width]], binarize=True)[0][:, 0].cpu().numpy()
                for d, q in zip([ds[i - 1] for i in o.object_ids] if getattr(o, "object_ids", None) is not None else ds, g):
                    if q.sum() > 12 and seq[o.frame_idx] != n0: put(d, seq[o.frame_idx], q)
    print("%d things through %d frames" % (len(ds), len(ns))); [sheet(run, n, run + "/masks") for n in (ns[0], ns[-1])]

def regions(a):
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    run = a[0]; ns = names(run)[::int(opt(a, "--every", 6))]; p, m = AutoImageProcessor.from_pretrained(M2F), Mask2FormerForUniversalSegmentation.from_pretrained(M2F).to(dev()).eval(); os.makedirs(run + "/regions", exist_ok=True); tot = {}; r = np.random.default_rng(1); pal = r.integers(40, 250, (256, 3)); rows = []
    for i, n in enumerate(ns):
        im = rgb(run, n)
        with torch.no_grad(): o = m(**p(images=im, return_tensors="pt").to(dev()))
        l = p.post_process_semantic_segmentation(o, target_sizes=[im.shape[:2]])[0].cpu().numpy().astype(np.uint8); cv2.imwrite("%s/regions/%s.png" % (run, n), l)
        for k, v in zip(*np.unique(l, return_counts=True)): tot[int(k)] = tot.get(int(k), 0) + v / l.size / len(ns)
        if i in (0, len(ns) // 2, len(ns) - 1): q = (0.5 * im[..., ::-1] + 0.5 * pal[l]).astype(np.uint8); [cv2.putText(q, m.config.id2label[int(k)].split(",")[0], tuple(int(v) for v in np.median(np.argwhere(l == k), 0)[::-1]), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA) for k in np.unique(l) if (l == k).mean() > 0.004]; rows.append(q)
    s = "\n".join("%3d %-22s %5.1f %%" % (k, m.config.id2label[k].split(",")[0], 100 * v) for k, v in sorted(tot.items(), key=lambda q: -q[1])); open(run + "/regions/shares.txt", "w").write(s); print(s); cv2.imwrite(run + "/regions.jpg", np.vstack(rows), [1, 90])

if __name__ == "__main__":
    a = sys.argv[1:]
    if "--help" in a or "-h" in a: sys.exit(__doc__)
    if len(a) < 2 or a[0] not in ("regions", "find", "box", "parts", "track"): sys.exit(__doc__)
    if a[0] == "regions": regions(a[1:])
    elif a[0] == "find": find(a[1:])
    elif a[0] == "track": track(a[1:])
    elif a[0] == "box": run, w, n, b = a[1:5]; b = list(map(float, b.split(","))); add(run + "/masks", n, [(w, 1.0, b)], outline(rgb(run, n), [b])); sheet(run, n, run + "/masks")
    else: d = "%s/masks/%s" % (a[1], a[2]); find([a[1]] + a[3:], d + "/parts", get(d, opt(a, "--at")))
