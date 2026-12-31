"""How finely each thing is built: from what the frames show of it, by a rule, not by feeling.

  level.py <run> [--built DIR] [--set barrel:w0=10,a0=.5 --why "barrel: hoops are 11 px and clean"] [--json out]
        reads masks/<thing>/f_*.png and masks/<thing>/parts/<part>/f_*.png; --built: silhouettes of the assembled scene, DIR/<thing>/f_*.png (scene_tools.py silhouettes), hidden parts hidden
  level.py test
RECIPE   from the statistics of its region: density, size, colour, stands on what carries it
FITTED   a member of its family fitted to its own outline: place, height, width, turn
PARTS    every part that shows, from its own outline and measure; the same rule again inside the part
S1: seen in n1 frames, middle share of the frame a1 %. S2: a0 % in n2 frames, middle width of the parts w0 px, m0 part outlines. F: middle overlap (IoU) of outline and built silhouette >= tau.
PARTS if S1, S2 and F; FITTED if S1; else RECIPE. Not yet built: F is open, the proposal stands. Thresholds may differ for a family, with the reason written down (--set, --why)."""
import glob, json, os, sys
import cv2, numpy as np

START = dict(n1=2, a1=0.1, a0=1.0, n2=3, w0=15.0, m0=1, a2=0.0, tau=0.6)
def stem(d): return {os.path.basename(f)[:-4]: f for f in glob.glob(d + "/f_*.png")}
def width(m): return 2.0 * float(cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5).max())      # largest circle that fits in
def rule(shares, widths, overlap, q):
    a = np.array(shares) if len(shares) else np.zeros(1); s1 = len(shares) >= q["n1"] and np.median(a) >= q["a1"]; s2 = np.median(a) >= q["a2"] and (a >= q["a0"]).sum() >= q["n2"] and len(widths) >= q["m0"] and len(widths) > 0 and np.median(widths) >= q["w0"]
    f = None if overlap is None else overlap >= q["tau"]; return ("PARTS" if s1 and s2 and f is not False else "FITTED" if s1 else "RECIPE"), bool(s1), bool(s2), f

def measure(d, built=None):
    fr = stem(d); sh, ov = [], []
    for n, p in sorted(fr.items()):
        m = cv2.imread(p, 0) > 127
        if not m.any(): continue
        sh.append(100.0 * m.mean())
        if built and os.path.exists("%s/%s.png" % (built, n)): b = cv2.imread("%s/%s.png" % (built, n), 0); b = cv2.resize(b, m.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127; ov.append((m & b).sum() / max(1, (m | b).sum()))
    ws = [width(cv2.imread(p, 0) > 127) for k in glob.glob(d + "/parts/*/") for p in stem(k).values()]; return sh, [w for w in ws if w > 2], (float(np.median(ov)) if ov else None)

def main(a):
    o = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    run, built, own, why = a[0], o("--built"), {}, [a[i + 1] for i, x in enumerate(a) if x == "--why"]
    for i, x in enumerate(a):
        if x == "--set": fam, t = a[i + 1].split(":"); own[fam] = {k: float(v) for k, v in (q.split("=") for q in t.split(","))}
    lost = [f for f in own if not any(w.startswith(f + ":") for w in why)]
    if lost: sys.exit("thresholds of %s changed without a reason: --why \"%s: ...\"" % (", ".join(lost), lost[0]))
    rec = {}; print("%-26s %6s %8s %8s %6s %6s  %s" % ("thing", "frames", "share %", "largest", "part", "IoU", "level"))
    for d in sorted(glob.glob(run + "/masks/*/")):
        n = os.path.basename(d.rstrip("/\\")); q = dict(START); [q.update(v) for k, v in own.items() if n.startswith(k)]; sh, ws, ov = measure(d, "%s/%s" % (built, n) if built else None); l, s1, s2, f = rule(sh, ws, ov, q); rec[n] = dict(level=l, frames=len(sh), share=float(np.median(sh)) if sh else 0.0, parts=len(ws), part_width=float(np.median(ws)) if ws else None, iou=ov, S1=s1, S2=s2, F=f, thresholds=q, why=[w for w in why if n.startswith(w.split(":")[0])], built=None)
        big = sum(x >= q["a0"] for x in sh) >= q["n2"]; print("%-26s %6d %8.2f %8.2f %6s %6s  %s%s" % (n, len(sh), rec[n]["share"], max(sh or [0]), "%.0f" % rec[n]["part_width"] if ws else "-", "%.2f" % ov if ov is not None else "-", l, "  <- large enough for parts, no part outlines yet (masks.py parts)" if big and not ws and l == "FITTED" else "  <- built, does not cover its outline" if f is False else ""))
    json.dump(rec, open(o("--json", run + "/levels.json"), "w"), indent=1)
    print("\nWhat the rule cannot see: whether an outline is CLEAN. A small clean dormer is fitted, a large blurred row of fronts is one block with measured height, roof line and window rhythm.\nNothing found is dropped because its place is uncertain: it is built as RECIPE where its parent allows, marked inferred. Put the level really built and the reason into levels.json (built).")

def test():
    q = START; assert rule([1.2] * 5, [20, 18, 25], None, q)[0] == "PARTS" and rule([1.2] * 5, [20, 18, 25], 0.5, q)[0] == "FITTED" and rule([1.2] * 5, [20], 0.7, q)[0] == "PARTS" and rule([1.2] * 5, [9, 11], 0.9, q)[0] == "FITTED" and rule([0.4] * 9, [20], 0.9, q)[0] == "FITTED" and rule([0.4], [], None, q)[0] == "RECIPE" and rule([0.05] * 9, [], None, q)[0] == "RECIPE" and rule([], [], None, q)[0] == "RECIPE"
    m = np.zeros((60, 80), bool); m[10:30, 5:75] = True; assert 18 < width(m) < 22; print("ok")

if __name__ == "__main__":
    a = sys.argv[1:]; test() if a == ["test"] else main(a) if a else sys.exit(__doc__)
