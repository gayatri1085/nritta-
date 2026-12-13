"""Train the mudra models from the Jisha Raj R Bharatanatyam Mudra Dataset.
pip install mediapipe==0.10.21 scikit-learn numpy opencv-python
git clone https://github.com/jisharajr/Bharatanatyam-Mudra-Dataset data
python train.py data            (add --per-class 0 to use every image)
"""
import argparse, glob, json, os, re, time
import cv2, numpy as np, mediapipe as mp
from sklearn.neural_network import MLPClassifier

def norm(pts):
    """One hand (21x3, pixels): wrist origin, middle knuckle up, unit size, fixed chirality. Mirrors app.js."""
    p = pts - pts[0]
    v = p[9, :2]
    s = np.linalg.norm(v) or 1.0
    c, n = -v[1] / s, -v[0] / s
    x, y = c * p[:, 0] + n * p[:, 1], -n * p[:, 0] + c * p[:, 1]
    if x[5] > x[17]:
        x = -x
    return (np.stack([x, y, p[:, 2]], 1) / s).ravel()

def feats(hands):
    if len(hands) == 1:
        return norm(hands[0])
    a, b = sorted(hands, key=lambda h: h[0, 0])
    s = np.linalg.norm(a[9, :2] - a[0, :2]) or 1.0
    return np.concatenate([norm(a), norm(b), (b[[0, 8, 12]] - a[[0, 8, 12]]).ravel() / s])

TWO = {"anjali","kapotham","karkatta","swastikam","pushpaputa","shivalinga","katakavardhana",
       "kartariswastika","sakata","shanka","chakra","samputa","pasha","kilaka","matsya",
       "kurma","varaha","garuda","nagabandha","khatva","berunda"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--per-class", type=int, default=110)
    ap.add_argument("--seconds", type=int, default=0)
    a = ap.parse_args()
    det = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.4)
    sets = {1: [], 2: []}
    for d in sorted(glob.glob(os.path.join(a.data, "*", ""))):
        name = re.sub(r"\(1\)$", "", os.path.basename(d[:-1]))
        need = 2 if name.lower() in TWO else 1
        files = sorted(glob.glob(d + "*"), key=lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", f)])
        if a.per_class:
            files = files[::max(1, len(files) // a.per_class)][:a.per_class]
        for i, f in enumerate(files):
            img = cv2.imread(f)
            if img is None:
                continue
            h, w = img.shape[:2]
            r = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            hs = [np.array([[l.x * w, l.y * h, l.z * w] for l in m.landmark]) for m in (r.multi_hand_landmarks or [])]
            if len(hs) == need:
                # last 20% of each folder is held out, so near-identical neighbours don't leak
                sets[need].append((feats(hs), name, i >= 0.8 * len(files)))
        print(name, len(files), flush=True)
    out = {}
    rng = np.random.default_rng(0)
    for k, rows in sets.items():
        count = {}
        for _, n, _t in rows:
            count[n] = count.get(n, 0) + 1
        rows = [r for r in rows if count[r[1]] >= 15]
        X = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); te = np.array([r[2] for r in rows])
        def fit(Xa, ya):
            Xa2 = np.concatenate([Xa] + [Xa + rng.normal(0, 0.04, Xa.shape) for _ in range(3)])
            return MLPClassifier((128, 64), alpha=1e-3, max_iter=250, random_state=0).fit(Xa2, np.tile(ya, 4))
        acc = float((fit(X[~te], y[~te]).predict(X[te]) == y[te]).mean())
        m = fit(X, y)
        print(f"{k}-hand: {len(m.classes_)} classes, {len(y)} samples, held-out accuracy {acc:.3f}")
        out[str(k)] = {"classes": m.classes_.tolist(), "accuracy": round(acc, 3),
                       "W": [np.round(w, 4).tolist() for w in m.coefs_],
                       "b": [np.round(b, 4).tolist() for b in m.intercepts_]}
    json.dump(out, open("model.json", "w"), separators=(",", ":"))

if __name__ == "__main__":
    main()
