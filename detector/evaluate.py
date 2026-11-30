import argparse
import json

import numpy as np
import torch

from .data import YoloDataset
from .model import Detector
from .utils import NAMES, compute_map, decode, nms


@torch.no_grad()
def evaluate(model, ds, device, batch=16, agnostic=False):
    model.eval()
    preds, gts = [], []
    for s in range(0, len(ds), batch):
        items = [ds.get_eval(i) for i in range(s, min(s + batch, len(ds)))]
        x = torch.from_numpy(np.stack([it[0] for it in items])).permute(0, 3, 1, 2).float().div(255).to(device)
        for (b, sc, c), it in zip(decode(model(x), K=100, thr=0.01), items):
            if agnostic and len(b):
                k = nms(b, sc, 0.5); b, sc, c = b[k], sc[k], c[k]
            preds.append((b, sc, c)); gts.append((it[1], it[2]))
    return compute_map(preds, gts, ds.nc)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = Detector(**ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def print_report(r, title=""):
    print(f"\n=== {title} ===")
    print(f"mAP@0.5 {r['map50']:.3f} | mAP@0.5:0.95 {r['map5095']:.3f} | P {r['precision']:.3f} | R {r['recall']:.3f}")
    for n, a, b in zip(NAMES, r["ap50"], r["ap5095"]):
        print(f"  {n:24s} AP50 {a:.3f}  AP50-95 {b:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--agnostic", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(a.weights, dev)
    ds = YoloDataset(a.data, a.split, ck["imgsz"], nc=ck["cfg"]["nc"])
    r = evaluate(model, ds, dev, agnostic=a.agnostic)
    print_report(r, f"{a.split} set")
    print(json.dumps(r))
