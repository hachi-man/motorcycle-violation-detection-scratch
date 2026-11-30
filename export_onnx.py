"""Export a trained checkpoint to ONNX for the browser demo.
Usage (from the project root):  python export_onnx.py models/best.pt docs/model/detector.onnx
The graph includes sigmoid + 3x3 peak picking, so the browser only has to read the peaks."""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F
from detector.model import Detector

src, dst = (sys.argv + ["models/best.pt", "docs/model/detector.onnx"][len(sys.argv) - 1:])[1:3]
ck = torch.load(src, map_location="cpu", weights_only=False)
model = Detector(**ck["cfg"]); model.load_state_dict(ck["model"]); model.eval()

class Wrap(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        hm, wh, off = self.m(x)
        h = hm.sigmoid(); h = h * (F.max_pool2d(h, 3, 1, 1) == h).float()
        return h, wh, off

S = ck["imgsz"]
os.makedirs(os.path.dirname(dst), exist_ok=True)
torch.onnx.export(Wrap(model).eval(), torch.rand(1, 3, S, S), dst, input_names=["images"],
                  output_names=["heat", "wh", "off"], opset_version=17, dynamo=False)
print("saved", dst, f"({os.path.getsize(dst)/1e6:.1f} MB)")
