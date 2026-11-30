import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import STRIDE, letterbox

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAXN = 64  # max objects per image


def find_split(root, split):
    """Supports root/images/<split> + root/labels/<split>  or  root/<split>/images + root/<split>/labels
    (Roboflow exports use 'valid' instead of 'val'; both are accepted)."""
    names = ["val", "valid", "validation"] if split in ("val", "valid") else [split]
    for n in names:
        for img_dir, lbl_dir in [(f"{root}/images/{n}", f"{root}/labels/{n}"),
                                 (f"{root}/{n}/images", f"{root}/{n}/labels")]:
            if os.path.isdir(img_dir):
                return img_dir, lbl_dir
    raise FileNotFoundError(f"No '{split}' split found under {root}")


def read_labels(path, w, h):
    boxes, cls = [], []
    if os.path.exists(path):
        for line in open(path).read().strip().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c = int(float(v[0]))
            vals = list(map(float, v[1:]))
            if len(vals) == 4:
                cx, cy, bw, bh = vals
                x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            else:  # polygon label -> bounding box
                xs, ys = vals[0::2], vals[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            boxes.append([x1 * w, y1 * h, x2 * w, y2 * h])
            cls.append(c)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(cls, np.int64)


def clip_filter(boxes, cls, x0, y0, x1, y1, orig_area=None, min_size=3, min_vis=0.3):
    """Clip boxes to a region; drop tiny/mostly-cropped ones."""
    if len(boxes) == 0:
        return boxes, cls
    if orig_area is None:
        orig_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    b = boxes.copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(x0, x1)
    b[:, [1, 3]] = b[:, [1, 3]].clip(y0, y1)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    keep = (w > min_size) & (h > min_size) & (w * h / (orig_area + 1e-6) > min_vis)
    return b[keep], cls[keep]


def random_affine(img, boxes, cls, out_S, scale=(0.6, 1.4), translate=0.15):
    h, w = img.shape[:2]
    s = np.random.uniform(*scale)
    tx = np.random.uniform(0.5 - translate, 0.5 + translate) * out_S
    ty = np.random.uniform(0.5 - translate, 0.5 + translate) * out_S
    M = np.array([[s, 0, tx - s * w / 2], [0, s, ty - s * h / 2]], np.float32)
    img = cv2.warpAffine(img, M, (out_S, out_S), borderValue=(114, 114, 114))
    if len(boxes):
        b = boxes.copy()
        b[:, [0, 2]] = b[:, [0, 2]] * s + M[0, 2]
        b[:, [1, 3]] = b[:, [1, 3]] * s + M[1, 2]
        orig_area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        boxes, cls = clip_filter(b, cls, 0, 0, out_S, out_S, orig_area)
    return img, boxes, cls


def augment_hsv(img, hg=0.015, sg=0.6, vg=0.35):
    r = np.random.uniform(-1, 1, 3) * [hg, sg, vg] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(256, dtype=np.float64)
    lh = ((x * r[0]) % 180).astype(np.uint8)
    ls = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lv = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(hue, lh), cv2.LUT(sat, ls), cv2.LUT(val, lv)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_gaussian(hm, ix, iy, sx, sy):
    H, W = hm.shape
    rx, ry = max(int(3 * sx), 1), max(int(3 * sy), 1)
    x0, x1 = max(0, ix - rx), min(W, ix + rx + 1)
    y0, y1 = max(0, iy - ry), min(H, iy + ry + 1)
    xs, ys = np.arange(x0, x1) - ix, np.arange(y0, y1) - iy
    g = np.exp(-(xs[None, :] ** 2 / (2 * sx * sx) + ys[:, None] ** 2 / (2 * sy * sy)))
    np.maximum(hm[y0:y1, x0:x1], g, out=hm[y0:y1, x0:x1])


def make_targets(boxes, cls, S, nc, alpha=0.54):
    H = W = S // STRIDE
    hm = np.zeros((nc, H, W), np.float32)
    ind = np.zeros(MAXN, np.int64)
    mask = np.zeros(MAXN, np.float32)
    wh = np.zeros((MAXN, 2), np.float32)
    reg = np.zeros((MAXN, 2), np.float32)
    for k, (b, c) in enumerate(zip(boxes[:MAXN], cls[:MAXN])):
        x1, y1, x2, y2 = b / STRIDE
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix, iy = min(max(int(cx), 0), W - 1), min(max(int(cy), 0), H - 1)
        draw_gaussian(hm[c], ix, iy, max(alpha * w / 6, 0.8), max(alpha * h / 6, 0.8))
        ind[k], mask[k] = iy * W + ix, 1
        wh[k] = (w, h)
        reg[k] = (cx - ix, cy - iy)
    return hm, ind, mask, wh, reg


class YoloDataset(Dataset):
    def __init__(self, root, split, imgsz=512, augment=False, mosaic=0.5, nc=4):
        self.S, self.augment, self.mosaic, self.nc = imgsz, augment, mosaic, nc
        img_dir, lbl_dir = find_split(root, split)
        files = sorted(f for f in glob.glob(f"{img_dir}/*") if f.lower().endswith(IMG_EXT))
        self.imgs, self.boxes, self.cls, self.files = [], [], [], files
        for f in files:  # cache resized images in RAM (long side = imgsz)
            im = cv2.imread(f)
            h, w = im.shape[:2]
            b, c = read_labels(os.path.join(lbl_dir, os.path.splitext(os.path.basename(f))[0] + ".txt"), w, h)
            r = imgsz / max(h, w)
            im = cv2.resize(im, (max(1, round(w * r)), max(1, round(h * r))))
            self.imgs.append(im); self.boxes.append(b * r); self.cls.append(c)
        print(f"[{split}] {len(files)} images, {sum(len(c) for c in self.cls)} boxes")

    def __len__(self):
        return len(self.imgs)

    def load(self, i):
        return self.imgs[i], self.boxes[i].copy(), self.cls[i].copy()

    def load_mosaic(self, i):
        S = self.S
        yc, xc = [int(random.uniform(0.5 * S, 1.5 * S)) for _ in range(2)]
        canvas = np.full((2 * S, 2 * S, 3), 114, np.uint8)
        all_b, all_c = [], []
        for k, idx in enumerate([i] + random.choices(range(len(self)), k=3)):
            img, boxes, cls = self.load(idx)
            h, w = img.shape[:2]
            if k == 0:
                a = (max(xc - w, 0), max(yc - h, 0), xc, yc)
                b = (w - (a[2] - a[0]), h - (a[3] - a[1]), w, h)
            elif k == 1:
                a = (xc, max(yc - h, 0), min(xc + w, 2 * S), yc)
                b = (0, h - (a[3] - a[1]), min(w, a[2] - a[0]), h)
            elif k == 2:
                a = (max(xc - w, 0), yc, xc, min(2 * S, yc + h))
                b = (w - (a[2] - a[0]), 0, w, min(a[3] - a[1], h))
            else:
                a = (xc, yc, min(xc + w, 2 * S), min(2 * S, yc + h))
                b = (0, 0, min(w, a[2] - a[0]), min(a[3] - a[1], h))
            canvas[a[1]:a[3], a[0]:a[2]] = img[b[1]:b[3], b[0]:b[2]]
            if len(boxes):
                boxes[:, [0, 2]] += a[0] - b[0]
                boxes[:, [1, 3]] += a[1] - b[1]
                boxes, cls = clip_filter(boxes, cls, a[0], a[1], a[2], a[3])
                all_b.append(boxes); all_c.append(cls)
        if all_b:
            return canvas, np.concatenate(all_b), np.concatenate(all_c)
        return canvas, np.zeros((0, 4), np.float32), np.zeros(0, np.int64)

    def get_eval(self, i):
        """Letterboxed image (RGB uint8) + ground truth boxes in letterboxed pixel space."""
        img, boxes, cls = self.load(i)
        h, w = img.shape[:2]
        out, _, left, top = letterbox(img, self.S)
        if len(boxes):
            boxes[:, [0, 2]] += left; boxes[:, [1, 3]] += top
        return out[:, :, ::-1].copy(), boxes, cls

    def __getitem__(self, i):
        S = self.S
        if not self.augment:
            img, boxes, cls = self.get_eval(i)
            img = img[:, :, ::-1]
        else:
            if random.random() < self.mosaic:
                img, boxes, cls = self.load_mosaic(i)
                img, boxes, cls = random_affine(img, boxes, cls, S, scale=(0.5, 1.5))
            else:
                img, boxes, cls = self.load(i)
                h, w = img.shape[:2]
                img, _, left, top = letterbox(img, S)
                if len(boxes):
                    boxes[:, [0, 2]] += left; boxes[:, [1, 3]] += top
                img, boxes, cls = random_affine(img, boxes, cls, S)
            img = augment_hsv(img)
            if random.random() < 0.5:
                img = img[:, ::-1]
                if len(boxes):
                    boxes = boxes.copy()
                    boxes[:, [0, 2]] = S - boxes[:, [2, 0]]
        img = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)))  # BGR->RGB, CHW uint8
        hm, ind, mask, wh, reg = make_targets(boxes, cls, S, self.nc)
        return img, torch.from_numpy(hm), torch.from_numpy(ind), torch.from_numpy(mask), \
            torch.from_numpy(wh), torch.from_numpy(reg)
