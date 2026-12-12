"""Build the before / ground-truth / after gallery for the website from real photos.

Usage (from the project root, after export_onnx.py):
  python make_gallery.py --weights models/best.pt --images path/to/test/images --labels path/to/test/labels --n 8

--labels is optional. With labels, the script prefers photos that contain several classes and also draws the
ground truth so visitors can compare it with the model's prediction. Output goes to docs/gallery and
docs/examples (the clickable examples under the live demo)."""
import argparse, glob, json, os, shutil

import cv2
import numpy as np

from detector.evaluate import load_checkpoint
from detector.predict import detect, summary
from detector.utils import NAMES, draw

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="models/best.pt")
ap.add_argument("--images", required=True)
ap.add_argument("--labels", default=None)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--conf", type=float, default=0.30)
ap.add_argument("--out", default="docs")
ap.add_argument("--maxw", type=int, default=1100)
a = ap.parse_args()

model, ck = load_checkpoint(a.weights, "cpu")
paths = sorted(p for e in ("jpg", "jpeg", "png", "webp") for p in glob.glob(os.path.join(a.images, f"*.{e}")))
assert paths, "no images found in " + a.images


def read_gt(img_path, shape):
    if not a.labels:
        return None
    f = os.path.join(a.labels, os.path.splitext(os.path.basename(img_path))[0] + ".txt")
    if not os.path.exists(f):
        return None
    h, w = shape[:2]
    boxes, cls = [], []
    for line in open(f).read().strip().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c = int(float(v[0]))
        if len(v) == 5:
            xc, yc, bw, bh = map(float, v[1:5])
        else:  # polygon -> bounding box
            xs, ys = np.array(v[1::2], float), np.array(v[2::2], float)
            xc, yc, bw, bh = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.max() - xs.min(), ys.max() - ys.min()
        boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]); cls.append(c)
    return np.array(boxes, float).reshape(-1, 4), np.array(cls, int)


def draw_truth(img, boxes, cls):
    out = img.copy(); th = max(1, round(min(out.shape[:2]) / 300))
    for (x1, y1, x2, y2), c in zip(boxes, cls):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2)); label = NAMES[int(c)]
        cv2.rectangle(out, p1, p2, (200, 120, 0), th)
        fs = 0.4 * th + 0.2; (tw, tH), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(out, (p1[0], p1[1] - tH - 4), (p1[0] + tw + 2, p1[1]), (200, 120, 0), -1)
        cv2.putText(out, label, (p1[0] + 1, p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    return out


# choose photos: prefer variety of classes (violations first), spread over the set
cands = []
for p in paths:
    img = cv2.imread(p)
    if img is None:
        continue
    gt = read_gt(p, img.shape)
    classes = set(gt[1].tolist()) if gt else set()
    score = len(classes) + (2 if 3 in classes else 0) + (2 if 2 in classes else 0) if gt else 0
    cands.append((score, p))
if a.labels:
    cands.sort(key=lambda t: -t[0])
    chosen = [p for _, p in cands[: a.n]]
else:
    step = max(1, len(paths) // a.n)
    chosen = paths[::step][: a.n]

gdir, edir = os.path.join(a.out, "gallery"), os.path.join(a.out, "examples")
for d in (gdir, edir):
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)

items = []
for i, p in enumerate(chosen, 1):
    img = cv2.imread(p)
    h, w = img.shape[:2]
    if w > a.maxw:
        img = cv2.resize(img, (a.maxw, round(h * a.maxw / w)), interpolation=cv2.INTER_AREA)
    gt = read_gt(p, cv2.imread(p).shape)
    b, s, c = detect(model, img, ck["imgsz"], a.conf)
    counts, violation = summary(c)
    name = f"{i:02d}"
    cv2.imwrite(os.path.join(gdir, name + "_before.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(os.path.join(gdir, name + "_after.jpg"), draw(img, b, s, c), [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(os.path.join(edir, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    item = {"before": f"gallery/{name}_before.jpg", "after": f"gallery/{name}_after.jpg", "violation": bool(violation),
            "found": {k: v for k, v in counts.items() if v}}
    if gt is not None:
        sc = img.shape[1] / cv2.imread(p).shape[1]
        gb = gt[0] * sc
        cv2.imwrite(os.path.join(gdir, name + "_truth.jpg"), draw_truth(img, gb, gt[1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        item["truth"] = f"gallery/{name}_truth.jpg"
    items.append(item)

json.dump(items, open(os.path.join(gdir, "manifest.json"), "w"), indent=1)
json.dump([f"{i:02d}.jpg" for i in range(1, len(items) + 1)], open(os.path.join(edir, "manifest.json"), "w"))
print(f"wrote {len(items)} examples to {gdir} and {edir}")
