"""spec_diag2.py -- (A) corrected rain-set characterisation, (B) the 9-statistic
degradation classifier refit on the actual test images. CPU only."""
from __future__ import annotations
import sys, os, json
sys.path.insert(0, "/home/minura/fyp-adair-distill")
os.chdir("/home/minura/fyp-adair-distill")
import numpy as np, torch
from pathlib import Path
from PIL import Image
from scipy.ndimage import minimum_filter
from src.data.datasets import build_dataset

DATA = Path("/home/minura/fyp-adair-distill/data")
OUT = {}

print("=" * 96)
print("A. RAIN SET CHARACTERISATION (circular angle stats, all 100 images)")
print("=" * 96)
base = DATA / "test/derain"
sets = ["rain100L", "rain100L_a0000", "rain100L_a0225",
        "rain100L_a0450", "rain100L_a0675", "rain100L_a0900"]


def grad_angle(L):
    """Dominant gradient direction of the rain layer, from the structure tensor.
    Streak direction is perpendicular to it."""
    Lp = np.clip(L, 0, None)
    gy, gx = np.gradient(Lp)
    Jxx, Jyy, Jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)


rows = {}
print("\n{:<16}{:>4}{:>9}{:>8}{:>12}{:>8}{:>12}{:>10}".format(
    "set", "n", "mean|L|", "p99 L", "streak deg", "circ.R", "corr(E,lum)", "tgt==r100L"))
for s in sets:
    ins = sorted((base / s / "input").glob("*.png"))
    ths, mags, p99s, corrs, tgt_same = [], [], [], [], 0
    for p in ins:
        a = np.asarray(Image.open(p).convert("RGB")).astype(np.float64)
        b = np.asarray(Image.open(base / s / "target" / p.name).convert("RGB")).astype(np.float64)
        if a.shape != b.shape:
            continue
        L = (a - b).mean(axis=2)
        mags.append(np.abs(L).mean())
        p99s.append(np.percentile(L, 99))
        ths.append(grad_angle(L))
        Lp = np.clip(L, 0, None)
        h, w = Lp.shape
        bs = 32
        E, Lu = [], []
        for i in range(0, h - bs + 1, bs):
            for j in range(0, w - bs + 1, bs):
                E.append(Lp[i:i + bs, j:j + bs].mean())
                Lu.append(b[i:i + bs, j:j + bs].mean())
        if len(E) > 3 and np.std(E) > 1e-9:
            corrs.append(np.corrcoef(E, Lu)[0, 1])
        r = base / "rain100L" / "target" / p.name
        if r.exists():
            rt = np.asarray(Image.open(r).convert("RGB"))
            bt = np.asarray(Image.open(base / s / "target" / p.name).convert("RGB"))
            if rt.shape == bt.shape and np.array_equal(rt, bt):
                tgt_same += 1
    ths = np.array(ths)
    C, S = np.cos(2 * ths).mean(), np.sin(2 * ths).mean()
    grad_deg = np.degrees(0.5 * np.arctan2(S, C))
    streak_deg = (grad_deg + 90.0) % 180.0
    R = float(np.hypot(C, S))
    rows[s] = dict(n=len(ths), mean_L=float(np.mean(mags)), p99=float(np.mean(p99s)),
                   streak_deg=float(streak_deg), R=R,
                   corr=float(np.mean(corrs)), tgt_same=tgt_same)
    print("{:<16}{:>4}{:>9.3f}{:>8.2f}{:>12.1f}{:>8.3f}{:>12.3f}{:>7d}/{:d}".format(
        s, len(ths), np.mean(mags), np.mean(p99s), streak_deg, R, np.mean(corrs),
        tgt_same, len(ths)))
OUT["rain_sets"] = rows
print("\n  streak deg: 90 = vertical streaks, 0/180 = horizontal.")
print("  circ.R near 1 = a single dominant orientation across the set.")

print("\n" + "=" * 96)
print("B. 9-STATISTIC DEGRADATION CLASSIFIER, refit on the actual clean test sets")
print("=" * 96)


def feats(img):
    """img: HWC float in [0,1]. The 9 statistics named in reports/channel_routing.md."""
    f = list(img.reshape(-1, 3).mean(0)) + list(img.reshape(-1, 3).std(0))
    g = img.mean(2)
    f.append(np.abs(np.diff(g, axis=1)).mean())
    f.append(np.abs(np.diff(g, axis=0)).mean())
    dc = minimum_filter(img.min(2), size=15)
    f.append(dc.mean())
    return np.array(f, dtype=np.float64)


X, y = [], []
SPECS = [("denoise", "denoise", "test/denoise/bsd68",
          [{"sigma": s, "seed_mode": "filename"} for s in (15, 25, 50)]),
         ("derain", "derain", "test/derain/rain100L", [{}]),
         ("dehaze", "dehaze", "test/dehaze/sots_clean", [{}])]
for cls, task, rel, kws in SPECS:
    for kw in kws:
        ds = build_dataset(task, DATA / rel, **kw)
        for name, deg, clean in ds:
            im = deg.numpy().transpose(1, 2, 0) if isinstance(deg, torch.Tensor) else np.asarray(deg)
            X.append(feats(np.clip(im, 0, 1)))
            y.append(cls)
X = np.asarray(X)
y = np.asarray(y)
CLASSES = ["denoise", "derain", "dehaze"]
print("\n  {} images: ".format(len(X)) + ", ".join(
    "{}={}".format(c, int((y == c).sum())) for c in CLASSES))
OUT["class_counts"] = {c: int((y == c).sum()) for c in CLASSES}

Z = (X - X.mean(0)) / (X.std(0) + 1e-12)


def loo_nearest_centroid(Z, y, classes):
    """Leave-one-out nearest-centroid -- the protocol channel_routing.md used."""
    pred = np.empty(len(y), dtype=object)
    sums = {c: Z[y == c].sum(0) for c in classes}
    cnts = {c: int((y == c).sum()) for c in classes}
    for i in range(len(y)):
        ci = y[i]
        best, bd = None, np.inf
        for c in classes:
            if c == ci:
                if cnts[c] <= 1:
                    continue
                mu = (sums[c] - Z[i]) / (cnts[c] - 1)
            else:
                mu = sums[c] / cnts[c]
            d = ((Z[i] - mu) ** 2).sum()
            if d < bd:
                bd, best = d, c
        pred[i] = best
    return pred


def report(pred, y, classes, tag):
    acc = float((pred == y).mean())
    conf = np.zeros((3, 3))
    for i, c in enumerate(classes):
        m = y == c
        for j, d in enumerate(classes):
            conf[i, j] = (pred[m] == d).mean()
    bal = float(np.mean([conf[i, i] for i in range(3)]))
    print("\n  --- {}".format(tag))
    print("      overall accuracy = {:.4f}   balanced (mean per-class recall) = {:.4f}".format(acc, bal))
    print("      confusion  P(routed to | true):")
    print("        true\\pred " + "".join("{:>11}".format(c) for c in classes))
    for i, c in enumerate(classes):
        print("        {:<10}".format(c) + "".join("{:>11.4f}".format(conf[i, j]) for j in range(3)))
    return acc, bal, conf


pred = loo_nearest_centroid(Z, y, CLASSES)
acc, bal, conf = report(pred, y, CLASSES,
                        "nearest-centroid LOO, natural class sizes (204/100/424)")
OUT["nc_natural"] = {"acc": acc, "balanced": bal, "confusion": conf.tolist()}

rng = np.random.default_rng(0)
nmin = min(int((y == c).sum()) for c in CLASSES)
accs, bals, confs = [], [], []
for rep in range(20):
    idx = np.concatenate([rng.choice(np.where(y == c)[0], nmin, replace=False) for c in CLASSES])
    Zb, yb = Z[idx], y[idx]
    p = loo_nearest_centroid(Zb, yb, CLASSES)
    a = float((p == yb).mean())
    cf = np.zeros((3, 3))
    for i, c in enumerate(CLASSES):
        m = yb == c
        for j, d in enumerate(CLASSES):
            cf[i, j] = (p[m] == d).mean()
    accs.append(a)
    bals.append(float(np.mean(np.diag(cf))))
    confs.append(cf)
cb = np.mean(confs, axis=0)
print("\n  --- nearest-centroid LOO, CLASS-BALANCED (n={} each, 20 resamples)".format(nmin))
print("      accuracy = {:.4f} +/- {:.4f}   balanced = {:.4f}".format(
    np.mean(accs), np.std(accs), np.mean(bals)))
print("        true\\pred " + "".join("{:>11}".format(c) for c in CLASSES))
for i, c in enumerate(CLASSES):
    print("        {:<10}".format(c) + "".join("{:>11.4f}".format(cb[i, j]) for j in range(3)))
OUT["nc_balanced"] = {"acc": float(np.mean(accs)), "acc_sd": float(np.std(accs)),
                      "balanced": float(np.mean(bals)), "confusion": cb.tolist(),
                      "n_per_class": int(nmin)}

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    lr = LogisticRegression(max_iter=5000)
    p = cross_val_predict(lr, Z, y, cv=StratifiedKFold(10, shuffle=True, random_state=0))
    a2, b2, c2 = report(p, y, CLASSES,
                        "multinomial logistic, 10-fold CV (stronger classifier, upper bound)")
    OUT["logistic"] = {"acc": a2, "balanced": b2, "confusion": c2.tolist()}
except Exception as e:
    print("  (sklearn unavailable: {})".format(e))

json.dump(OUT, open("/tmp/spec_diag2.json", "w"), indent=2)
print("\nwrote /tmp/spec_diag2.json")
