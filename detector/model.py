"""Own detector: small ResNet-style backbone + FPN-style neck + CenterNet-style heads.
Written from scratch in PyTorch. No pretrained weights are used anywhere."""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 4  # output feature map is 1/4 of the input size

PRESETS = {
    # ~1.4M params
    "tiny": dict(widths=(16, 32, 64, 128, 256), depths=(1, 1, 2, 2), neck=48),
    # ~2.8M params
    "small": dict(widths=(24, 48, 96, 192, 320), depths=(1, 2, 3, 2), neck=64),
}


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class ResBlock(nn.Module):
    """Bottleneck residual block: 1x1 reduce -> 3x3 -> add skip."""

    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(ConvBNAct(c, c // 2, 1), ConvBNAct(c // 2, c, 3))

    def forward(self, x):
        return x + self.body(x)


def stage(cin, cout, n):
    return nn.Sequential(ConvBNAct(cin, cout, 3, 2), *[ResBlock(cout) for _ in range(n)])


class Detector(nn.Module):
    def __init__(self, nc=4, widths=(24, 48, 96, 192, 320), depths=(1, 2, 3, 2), neck=64):
        super().__init__()
        self.cfg = dict(nc=nc, widths=tuple(widths), depths=tuple(depths), neck=neck)
        w = widths
        self.stem = ConvBNAct(3, w[0], 3, 2)                 # stride 2
        self.s1 = stage(w[0], w[1], depths[0])              # stride 4
        self.s2 = stage(w[1], w[2], depths[1])              # stride 8
        self.s3 = stage(w[2], w[3], depths[2])              # stride 16
        self.s4 = stage(w[3], w[4], depths[3])              # stride 32
        # neck: top-down feature pyramid ending at stride 4
        self.lat = nn.ModuleList([nn.Conv2d(c, neck, 1) for c in w[1:]])
        self.smooth = nn.ModuleList([ConvBNAct(neck, neck, 3) for _ in range(4)])
        # heads
        def head(out):
            return nn.Sequential(ConvBNAct(neck, neck, 3), nn.Conv2d(neck, out, 1))
        self.hm = head(nc)     # class heatmap (object centers)
        self.wh = head(2)      # box width/height in feature-map pixels
        self.off = head(2)     # sub-pixel center offset
        nn.init.constant_(self.hm[-1].bias, -2.19)  # prior prob ~0.1 for stable focal-loss start
        self.register_buffer("mean", torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1))

    def forward(self, x):
        """x: float RGB tensor in [0,1], shape (B,3,H,W), H and W divisible by 32."""
        x = (x - self.mean) / self.std
        x = self.stem(x)
        c1 = self.s1(x)
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        feats = [c1, c2, c3, c4]
        p = self.smooth[3](self.lat[3](c4))
        for i in (2, 1, 0):
            p = self.lat[i](feats[i]) + F.interpolate(p, scale_factor=2, mode="nearest")
            p = self.smooth[i](p)
        return self.hm(p), self.wh(p), self.off(p)


def build(preset="small", nc=4):
    return Detector(nc=nc, **PRESETS[preset])


def count_params(m):
    return sum(p.numel() for p in m.parameters())


class EMA:
    """Exponential moving average of weights (makes from-scratch training much more stable)."""

    def __init__(self, model, decay=0.999, tau=300):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])
