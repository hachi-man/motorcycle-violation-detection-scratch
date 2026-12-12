import cv2
import numpy as np
import torch
import torch.nn.functional as F

STRIDE = 4
NAMES = ["helmet", "motorcycle_normal", "motorcycle_overloaded", "no_helmet"]
VIOLATIONS = {"no_helmet", "motorcycle_overloaded"}


# ---------------------------------------------------------------- image helpers
def letterbox(img, S):
    """Resize so the long side is S, pad to SxS with gray. Returns img, scale, left, top."""
    h, w = img.shape[:2]
    r = S / max(h, w)
    nh, nw = max(1, round(h * r)), max(1, round(w * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((S, S, 3), 114, np.uint8)
    top, left = (S - nh) // 2, (S - nw) // 2
    out[top:top + nh, left:left + nw] = img
    return out, r, left, top


# ---------------------------------------------------------------- loss
def focal_loss(logits, gt):
    """CenterNet penalty-reduced focal loss on the class heatmap."""
    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * (1 - pos)
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)


def gather_feat(pred, ind):
    B, C, H, W = pred.shape
    p = pred.float().reshape(B, C, H * W).permute(0, 2, 1)
    return p.gather(1, ind.unsqueeze(2).expand(-1, -1, C))


def l1_at_centers(pred, ind, mask, target):
    p = gather_feat(pred, ind)
    m = mask.unsqueeze(2)
    return F.l1_loss(p * m, target * m, reduction="sum") / (m.sum() * 2 + 1e-4)


def detection_loss(out, hm, ind, mask, wh, reg, w_wh=0.1, w_off=1.0):
    hm_p, wh_p, off_p = out
    l_hm = focal_loss(hm_p, hm)
    l_wh = l1_at_centers(wh_p, ind, mask, wh)
    l_off = l1_at_centers(off_p, ind, mask, reg)
    return l_hm + w_wh * l_wh + w_off * l_off, (l_hm.item(), l_wh.item(), l_off.item())


# ---------------------------------------------------------------- decoding
@torch.no_grad()
def decode(out, K=100, thr=0.25, stride=STRIDE):
    """Heatmap peaks -> boxes. Returns per image (boxes xyxy in input px, scores, classes)."""
    hm, wh, off = out
    B, C, H, W = hm.shape
    heat = hm.float().sigmoid()
    heat = heat * (F.max_pool2d(heat, 3, 1, 1) == heat).float()  # keep local maxima only
    scores, idx = heat.reshape(B, -1).topk(min(K, C * H * W))
    cls = idx // (H * W)
    pix = idx % (H * W)
    ys, xs = (pix // W).float(), (pix % W).float()
    whf, offf = wh.float().reshape(B, 2, -1), off.float().reshape(B, 2, -1)
    g = lambda t, c: t[:, c].gather(1, pix)
    cx, cy = (xs + g(offf, 0)) * stride, (ys + g(offf, 1)) * stride
    w, h = g(whf, 0).clamp(min=0) * stride, g(whf, 1).clamp(min=0) * stride
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
    res = []
    for b in range(B):
        m = scores[b] > thr
        res.append((boxes[b][m].cpu().numpy(), scores[b][m].cpu().numpy(), cls[b][m].cpu().numpy()))
    return res


def box_iou(a, b):
    """a: (N,4), b: (M,4) xyxy -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def nms(boxes, scores, iou_thr=0.5):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=int)


# ---------------------------------------------------------------- mAP
def _ap(rec, pre):
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], pre, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def compute_map(preds, gts, nc, conf_for_pr=0.25):
    """preds: list of (boxes, scores, cls); gts: list of (boxes, cls). Same coordinate space.
    Returns dict with map50, map5095, per-class ap50/ap5095, precision, recall (at conf_for_pr, IoU .5)."""
    thrs = np.linspace(0.5, 0.95, 10)
    ap = np.full((nc, 10), np.nan)
    prec = np.full(nc, np.nan); rec_ = np.full(nc, np.nan)
    for c in range(nc):
        gtc = [g[0][g[1] == c] for g in gts]
        n_gt = sum(len(g) for g in gtc)
        if n_gt == 0:
            continue
        dets = []
        for i, (b, s, cl) in enumerate(preds):
            for bb, ss in zip(b[cl == c], s[cl == c]):
                dets.append((ss, i, bb))
        dets.sort(key=lambda d: -d[0])
        n_sel = sum(1 for d in dets if d[0] >= conf_for_pr)
        for ti, t in enumerate(thrs):
            if not dets:
                ap[c, ti] = 0.0
                continue
            matched = [np.zeros(len(g), bool) for g in gtc]
            tp = np.zeros(len(dets))
            for di, (s, i, bb) in enumerate(dets):
                if len(gtc[i]) == 0:
                    continue
                ious = box_iou(bb[None], gtc[i])[0]
                j = ious.argmax()
                if ious[j] >= t and not matched[i][j]:
                    tp[di] = 1
                    matched[i][j] = True
            tpc, fpc = np.cumsum(tp), np.cumsum(1 - tp)
            ap[c, ti] = _ap(tpc / n_gt, tpc / (tpc + fpc + 1e-9))
            if ti == 0:
                if n_sel > 0:
                    prec[c], rec_[c] = tpc[n_sel - 1] / n_sel, tpc[n_sel - 1] / n_gt
                else:
                    prec[c], rec_[c] = 0.0, 0.0
    return dict(map50=float(np.nanmean(ap[:, 0])), map5095=float(np.nanmean(ap)),
                ap50=ap[:, 0].tolist(), ap5095=np.nanmean(ap, 1).tolist(),
                precision=float(np.nanmean(prec)), recall=float(np.nanmean(rec_)))


# ---------------------------------------------------------------- drawing
def draw(img_bgr, boxes, scores, cls, names=NAMES):
    out = img_bgr.copy()
    th = max(1, round(min(out.shape[:2]) / 300))
    for (x1, y1, x2, y2), s, c in zip(boxes, scores, cls):
        name = names[int(c)]
        color = (0, 0, 255) if name in VIOLATIONS else (0, 180, 0)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, th)
        label = f"{name} {s:.2f}"
        fs = 0.4 * th + 0.2
        (tw, tH), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(out, (p1[0], p1[1] - tH - 4), (p1[0] + tw + 2, p1[1]), color, -1)
        cv2.putText(out, label, (p1[0] + 1, p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    return out
