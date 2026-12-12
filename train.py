"""Train the from-scratch detector.  Example:
python train.py --data dataset --model small --epochs 300 --imgsz 512 --batch 16 --out runs/small
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from detector.data import YoloDataset
from detector.evaluate import evaluate, print_report
from detector.model import EMA, build, count_params
from detector.utils import detection_loss


def worker_init(_):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed); random.seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="small", choices=["tiny", "small"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mosaic", type=float, default=0.5)
    ap.add_argument("--close_mosaic", type=int, default=20)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert a.imgsz % 32 == 0, "imgsz must be divisible by 32"

    train_ds = YoloDataset(a.data, "train", a.imgsz, augment=True, mosaic=a.mosaic)
    val_ds = YoloDataset(a.data, "val", a.imgsz)
    model = build(a.model).to(dev)
    ema = EMA(model)
    print(f"model={a.model} params={count_params(model) / 1e6:.2f}M device={dev}")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim > 1 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0}], lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")

    loader_kw = dict(batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                     pin_memory=dev == "cuda", worker_init_fn=worker_init)
    steps_per_epoch = max(1, len(train_ds) // a.batch)
    total, warm = a.epochs * steps_per_epoch, a.warmup * steps_per_epoch
    step, best, log_rows = 0, -1.0, []
    t0 = time.time()

    for ep in range(a.epochs):
        train_ds.mosaic = 0.0 if ep >= a.epochs - a.close_mosaic else a.mosaic
        model.train()
        sums = np.zeros(4); n = 0
        for img, hm, ind, mask, wh, reg in DataLoader(train_ds, **loader_kw):
            lr = a.lr * (step / warm if step < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g in opt.param_groups:
                g["lr"] = lr
            img = img.to(dev, non_blocking=True).float().div(255)
            hm, ind, mask, wh, reg = [t.to(dev, non_blocking=True) for t in (hm, ind, mask, wh, reg)]
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                out = model(img)
            loss, parts = detection_loss(out, hm, ind, mask, wh, reg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update()
            ema.update(model)
            step += 1; n += 1
            sums += [loss.item(), *parts]
        row = dict(epoch=ep + 1, loss=sums[0] / n, hm=sums[1] / n, wh=sums[2] / n, off=sums[3] / n, lr=lr)
        msg = f"ep {ep + 1}/{a.epochs} loss {row['loss']:.3f} (hm {row['hm']:.3f} wh {row['wh']:.2f} off {row['off']:.3f}) {time.time() - t0:.0f}s"
        if (ep + 1) % a.eval_every == 0 or ep >= a.epochs - 5:
            r = evaluate(ema.ema, val_ds, dev)
            row.update(map50=r["map50"], map5095=r["map5095"])
            fit = 0.1 * r["map50"] + 0.9 * r["map5095"]
            msg += f" | val mAP50 {r['map50']:.3f} mAP50-95 {r['map5095']:.3f}"
            ck = dict(model=ema.ema.state_dict(), cfg=model.cfg, imgsz=a.imgsz, epoch=ep + 1, metrics=r)
            if fit > best:
                best = fit; torch.save(ck, f"{a.out}/best.pt"); msg += " *"
        print(msg, flush=True)
        log_rows.append(row)
        torch.save(dict(model=ema.ema.state_dict(), cfg=model.cfg, imgsz=a.imgsz, epoch=ep + 1), f"{a.out}/last.pt")

    keys = sorted({k for r in log_rows for k in r}, key=lambda k: ["epoch", "loss", "hm", "wh", "off", "lr", "map50", "map5095"].index(k))
    with open(f"{a.out}/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(log_rows)

    # final test-set report with the best checkpoint
    from detector.evaluate import load_checkpoint
    model, ck = load_checkpoint(f"{a.out}/best.pt", dev)
    for split in ("val", "test"):
        try:
            ds = YoloDataset(a.data, split, a.imgsz)
        except FileNotFoundError:
            continue
        r = evaluate(model, ds, dev)
        print_report(r, f"{split} (best.pt, epoch {ck['epoch']})")
        json.dump(r, open(f"{a.out}/{split}_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
