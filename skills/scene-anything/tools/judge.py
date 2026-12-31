"""Blind comparison of two versions of a scene and the rule that keeps or drops the new one.

  python judge.py sheets <out> --ref DIR --parent DIR --new DIR --group original:primary|novel|... --names f_0001,f_0030,... [--controls 2] [--width 900]
        pictures of the same name in the three folders become sheets "reference | 1 | 2", each pair in BOTH orders, plus pairs of one and the same picture as controls.
        <out>/batch_01a.txt, batch_01b.txt ... four pairs a batch; all "a" go to one judge, all "b" to ANOTHER (the same pairs, sides swapped). key.json is for this program only
  python judge.py decide <out> [<out2> ...]
        reads <out>/verdicts*.txt, one line a sheet: "s017 2" (closer picture: 1, 2 or tie). Says KEEP, DROP, GO ON (judge the next batch) and why.
        Several folders = several view groups of one revision; exactly one is primary
  python judge.py test      the rule on trial with invented judges
A pair counts only if the same version wins in both orders. KEEP needs: primary group won (two-sided sign test, p < 0.05), all controls tie, no other group lost."""
import json, os, random, sys
from math import comb

ALPHA, SURE, LEAST, BATCH = 0.05, 0.95, 8, 4

def sign(w, l):
    """two-sided sign test"""
    n, k = w + l, max(w, l)
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)

def verdict(w, l): return "none" if sign(w, l) >= ALPHA else "won" if w > l else "lost"

def same_end(w, l, void, left, seed=1, runs=4000):
    """share of the futures in which the pairs still to be judged do not change the verdict; the rates come from what was seen (Dirichlet, one of each before)"""
    if left == 0: return 1.0
    r, now, same = random.Random(seed), verdict(w, l), 0
    for _ in range(runs):
        a, b, c = r.gammavariate(w + 1, 1), r.gammavariate(l + 1, 1), r.gammavariate(void + 1, 1); s = a + b + c; W, L = w, l
        for _ in range(left):
            u = r.random() * s; W += u < a; L += a <= u < a + b
        same += verdict(W, L) == now
    return same / runs

def group_state(key, said):
    """pairs judged in both orders -> counts; a control that gets one side in both orders spoils early stopping and the group"""
    w = l = void = done = 0; bad = []
    for p in key["pairs"]:
        got = [said.get(s) for s in p["sheets"]]
        if None in got: continue
        who = ["tie" if g == "tie" else p["order"][i][int(g) - 1] for i, g in enumerate(got)]
        if p["control"]:
            if got[0] != "tie" and got[0] == got[1]: bad.append(p["name"])          # same side twice: it chose a place, not a picture
            continue
        done += 1
        if who[0] == who[1] == "new": w += 1
        elif who[0] == who[1] == "parent": l += 1
        else: void += 1
    return dict(won=w, lost=l, void=void, done=done, left=sum(not p["control"] for p in key["pairs"]) - done, bad=bad)

def decide(groups):
    """groups: [(name, primary?, state)] -> (word, reason)"""
    lines, go_on = [], False
    for name, primary, s in groups:
        p = same_end(s["won"], s["lost"], s["void"], s["left"]); v = verdict(s["won"], s["lost"]); s["verdict"] = v
        ended = s["left"] == 0 or (s["done"] >= LEAST and p > SURE and not s["bad"]); go_on |= not ended
        lines.append("%s%s: %d : %d, %d without a winner, %d to go, p = %.3f, %s%s" % (name, " (primary)" if primary else "", s["won"], s["lost"], s["void"], s["left"], sign(s["won"], s["lost"]), v, "" if not s["bad"] else ", CONTROLS CHOSE A SIDE: " + ", ".join(s["bad"])))
    if go_on: return "GO ON", lines
    if any(s["bad"] for _, _, s in groups): return "DROP", lines + ["judges preferred a side of two identical pictures: judge again with other judges"]
    prim = [s for _, a, s in groups if a]
    if len(prim) != 1: return "DROP", lines + ["exactly one group has to be the primary one"]
    if prim[0]["verdict"] != "won": return "DROP", lines + ["primary group not won"]
    if any(s["verdict"] == "lost" for _, _, s in groups): return "DROP", lines + ["another group is lost"]
    return "KEEP", lines

def sheets(a):
    import cv2, numpy as np
    o = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    out, dirs = a[0], {k: o("--" + k) for k in ("ref", "parent", "new")}; g = o("--group", "original:primary").split(":"); names = o("--names").split(","); W = int(o("--width", 900)); r = random.Random(o("--seed") or os.urandom(8).hex()); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "key.json")): sys.exit("there is a key already: a set of pairs is declared once, before judging. Take a new folder")
    def pic(d, n):
        for e in (".png", ".jpg"):
            p = os.path.join(d, n + e)
            if os.path.exists(p): im = cv2.imread(p); return cv2.resize(im, (W, round(im.shape[0] * W / im.shape[1])), interpolation=cv2.INTER_AREA)
        sys.exit("missing %s in %s" % (n, d))
    pairs = [dict(name=n, control=False) for n in names]; pairs += [dict(name=n, control=True, side=r.choice(("parent", "new"))) for n in r.sample(names, min(int(o("--controls", 2)), len(names)))]
    r.shuffle(pairs); code = ["s%03d" % i for i in range(1, 2 * len(pairs) + 1)]; r.shuffle(code)
    for i, p in enumerate(pairs):
        p["sheets"] = [code[2 * i], code[2 * i + 1]]; f = ["parent", "new"]; r.shuffle(f); p["order"] = [f, f[::-1]]; ref = pic(dirs["ref"], p["name"]) if dirs["ref"] else None
        for s, order in zip(p["sheets"], p["order"]):
            two = [pic(dirs[p["side"] if p["control"] else k], p["name"]) for k in order]; row = []; tall = max(q.shape[0] for q in (ref, *two) if q is not None)      # a reference for a new viewpoint may be two film frames, one over the other
            for t, im in (("REFERENCE", ref), ("1", two[0]), ("2", two[1])):
                if im is None: continue
                bar = np.full((34, W, 3), 32, np.uint8); cv2.putText(bar, t, (10, 25), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA); row += [np.vstack([bar, im, np.full((tall - im.shape[0], W, 3), 32, np.uint8)]), np.full((tall + 34, 6, 3), 32, np.uint8)]
            cv2.imwrite(os.path.join(out, s + ".jpg"), np.hstack(row[:-1]), [1, 93])
    for i in range(0, len(pairs), BATCH):                                                                 # a judge who meets a pair again with its sides swapped knows it again: two judges, one for each order
        for k, who in enumerate("ab"): c = [p["sheets"][k if j % 2 == 0 else 1 - k] for j, p in enumerate(pairs[i:i + BATCH])]; r.shuffle(c); open(os.path.join(out, "batch_%02d%s.txt" % (i // BATCH + 1, who)), "w").write("\n".join(c) + "\n")
    json.dump(dict(group=g[0], primary=len(g) > 1, pairs=pairs), open(os.path.join(out, "key.json"), "w"), indent=1); print("%d pairs, %d of them controls, %d sheets, %d batches in %s" % (len(pairs), sum(p["control"] for p in pairs), 2 * len(pairs), -(-len(pairs) // BATCH), out))

def said(out):
    d = {}
    for f in sorted(os.listdir(out)):
        if f.startswith("verdicts") and f.endswith(".txt"):
            for l in open(os.path.join(out, f), encoding="utf8"):
                q = l.split()
                if len(q) >= 2 and q[0][:1] == "s" and q[1].lower().strip(".,:") in ("1", "2", "tie"): d[q[0].strip(":,")] = q[1].lower().strip(".,:")
    return d

def test():
    assert abs(sign(8, 0) - 2 / 256) < 1e-12 and verdict(5, 0) == "none" and verdict(6, 0) == "won" and verdict(0, 7) == "lost" and verdict(9, 3) == "none"
    r = random.Random(5); right = same = judged = whole = 0; N = 300
    for t in range(N):                                                     # a revision of random worth, 32 pairs, judged to the end and with early stopping
        q = r.random(); v = r.uniform(0, 0.4); seq = [("v" if r.random() < v else "w" if r.random() < q else "l") for _ in range(32)]; end = verdict(seq.count("w"), seq.count("l"))
        for n in range(LEAST, 33, BATCH):
            s = seq[:n]; w, l, o = (s.count(x) for x in "wlv")
            if n == 32 or same_end(w, l, o, 32 - n, t, 400) > SURE: break
        same += verdict(w, l) == end; judged += n; whole += 32
    print("early stopping: same verdict as full judging in %.1f %% of %d revisions, %.0f %% of the sheets" % (100 * same / N, N, 100 * judged / whole)); assert same / N > 0.95
    lazy = accepted = 0
    for t in range(400):                                                   # judges with a favourite side and no eye: must never let a revision in
        side = r.choice("12"); key = dict(pairs=[dict(name=str(i), control=i < 2, sheets=["a%d" % i, "b%d" % i], order=[["parent", "new"], ["new", "parent"]]) for i in range(14)]); talk = {s: side if r.random() < 0.9 else r.choice(("1", "2", "tie")) for p in key["pairs"] for s in p["sheets"]}
        s = group_state(key, talk); w, _ = decide([("g", True, s)]); accepted += w == "KEEP"; lazy += bool(s["bad"])
    print("judges who like one side: %d of 400 revisions let in, controls caught %d" % (accepted, lazy)); assert accepted == 0
    st = lambda w, l: dict(won=w, lost=l, void=0, done=w + l, left=0, bad=[])
    assert decide([("o", True, st(10, 0)), ("n", False, st(0, 9))])[0] == "DROP" and decide([("o", True, st(10, 0)), ("n", False, st(3, 4))])[0] == "KEEP" and decide([("o", True, st(5, 4))])[0] == "DROP"; print("ok")

if __name__ == "__main__":
    a = sys.argv[1:]
    if "--help" in a or "-h" in a: sys.exit(__doc__)
    if not a or a[0] not in ("sheets", "decide", "test"): sys.exit(__doc__)
    if a[0] == "test": test()
    elif a[0] == "sheets": sheets(a[1:])
    else:
        gs = []
        for out in a[1:]:
            k = json.load(open(os.path.join(out, "key.json"))); gs.append((k["group"], k["primary"], group_state(k, said(out))))
        word, why = decide(gs); print("\n".join(why)); print(word); sys.exit(0 if word == "KEEP" else 2 if word == "GO ON" else 1)
