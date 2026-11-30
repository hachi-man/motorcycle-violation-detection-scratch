import argparse

import cv2
import numpy as np
import torch

from .evaluate import load_checkpoint
from .utils import NAMES, VIOLATIONS, decode, draw, letterbox, nms


@torch.no_grad()
def detect(model, img_bgr, imgsz, conf=0.25, agnostic=True, iou=0.5, device="cpu"):
    """Returns boxes (xyxy in original image px), scores, class ids."""
    lb, r, left, top = letterbox(img_bgr, imgsz)
    x = torch.from_numpy(np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1))).float().div(255)[None].to(device)
    b, s, c = decode(model(x), K=100, thr=conf)[0]
    if len(b) and agnostic:
        k = nms(b, s, iou); b, s, c = b[k], s[k], c[k]
    if len(b):
        b = b.copy()
        b[:, [0, 2]] = ((b[:, [0, 2]] - left) / r).clip(0, img_bgr.shape[1])
        b[:, [1, 3]] = ((b[:, [1, 3]] - top) / r).clip(0, img_bgr.shape[0])
    return b, s, c


def summary(cls):
    names = [NAMES[int(c)] for c in cls]
    return {n: names.count(n) for n in NAMES}, any(n in VIOLATIONS for n in names)


def process_video(model, imgsz, src, dst, conf=0.25, every=1, device="cpu", max_frames=None):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i, last = 0, (np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        if i % every == 0:
            last = detect(model, frame, imgsz, conf, device=device)
        out.write(draw(frame, *last))
        i += 1
    cap.release(); out.release()
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="pred.jpg")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(a.weights, dev)
    if a.source.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        process_video(model, ck["imgsz"], a.source, a.out if a.out.endswith(".mp4") else "pred.mp4", a.conf, device=dev)
    else:
        img = cv2.imread(a.source)
        b, s, c = detect(model, img, ck["imgsz"], a.conf, device=dev)
        cv2.imwrite(a.out, draw(img, b, s, c))
        print(summary(c))
