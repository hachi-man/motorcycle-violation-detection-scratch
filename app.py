"""Gradio demo (Hugging Face Space). Uses the from-scratch detector in ./detector and weights in ./models/best.pt"""
import os
import shutil
import subprocess
import tempfile

import cv2
import gradio as gr
import torch

from detector.evaluate import load_checkpoint
from detector.predict import detect, process_video, summary
from detector.utils import draw

torch.set_num_threads(2)
MODEL, CK = load_checkpoint(os.path.join(os.path.dirname(__file__), "models", "best.pt"), "cpu")
IMGSZ = CK["imgsz"]
MAX_FRAMES = 300  # ~10 s at 30 fps, keeps the free CPU Space responsive


def verdict(counts, violation):
    lines = [f"- {k}: {v}" for k, v in counts.items() if v]
    head = "### ⚠️ Violation detected" if violation else "### ✅ No violation detected"
    return head + "\n" + ("\n".join(lines) if lines else "- nothing detected")


def run_image(img_rgb, conf):
    if img_rgb is None:
        return None, "Upload an image first."
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    b, s, c = detect(MODEL, bgr, IMGSZ, conf)
    out = cv2.cvtColor(draw(bgr, b, s, c), cv2.COLOR_BGR2RGB)
    return out, verdict(*summary(c))


def run_video(path, conf):
    if path is None:
        return None
    raw = os.path.join(tempfile.mkdtemp(), "raw.mp4")
    process_video(MODEL, IMGSZ, path, raw, conf, every=2, max_frames=MAX_FRAMES)
    if shutil.which("ffmpeg"):  # re-encode to H.264 so browsers can play it
        final = raw.replace("raw.mp4", "out.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p", final], check=True)
        return final
    return raw


examples = [os.path.join("examples", f) for f in sorted(os.listdir("examples"))] if os.path.isdir("examples") else None

with gr.Blocks(title="Motorcycle Violation Detection") as demo:
    gr.Markdown("# 🏍️ Motorcycle Violation Detection\nDetects **no_helmet** and **motorcycle_overloaded (3+ riders)** "
                "violations. The detector is written from scratch in PyTorch and trained without any pretrained weights.")
    conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
    with gr.Tab("Image"):
        with gr.Row():
            inp = gr.Image(type="numpy", label="Input")
            out = gr.Image(label="Result")
        txt = gr.Markdown()
        gr.Button("Detect", variant="primary").click(run_image, [inp, conf], [out, txt])
        if examples:
            gr.Examples(examples=[[e] for e in examples if e.lower().endswith((".jpg", ".jpeg", ".png"))], inputs=[inp])
    with gr.Tab("Video (first ~10 s)"):
        vin, vout = gr.Video(label="Input video"), gr.Video(label="Result")
        gr.Button("Detect", variant="primary").click(run_video, [vin, conf], [vout])

if __name__ == "__main__":
    demo.launch()
