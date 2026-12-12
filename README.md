# Motorcycle Violation Detection (from scratch)

Detects two motorcycle traffic violations in images and video:

| Class | Meaning |
|---|---|
| `helmet` | compliant |
| `no_helmet` | **violation** |
| `motorcycle_normal` | compliant |
| `motorcycle_overloaded` | **violation** (3+ riders) |

**Live demo:** https://hachi-man.github.io/motorcycle-violation-detection-scratch/  
**Report:** `docs/report.html` (on the live site: `/report.html`)  
**Slides:** `docs/slides.html`  
**Video walkthrough:** [Watch on YouTube](https://youtu.be/7If8Tjuui9w)

Everything here is written from scratch in PyTorch: the network, the loss, the data pipeline, the training loop, the mAP evaluation and the demo app. **No pretrained weights are used anywhere**; every weight is learned from my own dataset of 578 hand-annotated images.

## How the model works

A single-stage, anchor-free detector in the style of CenterNet (`detector/model.py`).

1. **Backbone:** a small ResNet-style network (conv + BatchNorm + SiLU, bottleneck residual blocks) producing features at strides 4, 8, 16 and 32.
2. **Neck:** a top-down feature pyramid merges all four levels into one stride-4 feature map.
3. **Heads (3 small conv heads):**
   - *heatmap*: one channel per class; a peak marks an object center
   - *size*: box width and height
   - *offset*: sub-pixel correction of the center
4. **Decoding:** local maxima of the heatmap (3x3 max-pool) become detections, so there are no anchors. Class-agnostic NMS is applied at inference to remove duplicate classes on the same object.

| Preset | Parameters |
|---|---|
| `tiny` | ~1.4M |
| `small` | ~2.8M |

**Loss:** focal loss on the heatmap + 0.1 x L1 on size + 1.0 x L1 on offset (`detector/utils.py`).

**Training from scratch on a small dataset** needs care, so the pipeline includes: mosaic + random scale/translate + flip + HSV augmentation (mosaic switched off for the last 20 epochs), AdamW with warmup and cosine decay, gradient clipping, and an exponential moving average (EMA) of the weights, which is the model that gets evaluated and saved.

## Dataset

578 images, re-annotated by me in Roboflow, YOLO format: train 405 / val 116 / test 57, 4 classes. Source: <https://universe.roboflow.com/hassan-fc1yg/motorcycle-violation-detection>

## Results

Validation set (116 photos). Precision and recall are at confidence 0.25 and IoU 0.5. The checkpoint was chosen on this set, so the scores are slightly optimistic.

| Model | Params | Pretrained | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| This project, `small` | 2.8M | no | 0.840 | 0.546 |
| This project, `tiny` | 1.4M | no | 0.812 | 0.511 |
| YOLOv8n (earlier experiment, [repo](https://github.com/hachi-man/motorcycle-violation-detection)) | 3M | yes | 0.926 | 0.688 |

Metrics are computed by my own implementation (`compute_map` in `detector/utils.py`, all-point interpolated AP, IoU 0.5 to 0.95).

## Run it

```bash
pip install -r requirements.txt
# train (data folder contains images/{train,val,test} + labels/{train,val,test}, or Roboflow's train/valid/test layout)
python train.py --data path/to/dataset --model small --epochs 300 --imgsz 512 --batch 16 --out runs/small
# evaluate
python -m detector.evaluate --weights runs/small/best.pt --data path/to/dataset --split test
# predict on an image or video
python -m detector.predict --weights models/best.pt --source photo.jpg --out result.jpg
# web demo
python app.py
```

Training on Google Colab: open `train_colab.ipynb` (T4 GPU).

## Project structure

```
detector/model.py     network + EMA
detector/data.py      dataset, augmentation, target generation
detector/utils.py     loss, decoding, NMS, mAP, drawing
detector/evaluate.py  evaluation CLI
detector/predict.py   image/video inference
train.py              training loop
app.py                Gradio demo (Hugging Face Space)
train_colab.ipynb     Colab notebook
models/best.pt        trained weights
```

## Limitations

- Small dataset (578 images): the model is sensitive to camera angle, lighting and image quality it has not seen.
- Helmets and heads are small objects; expect the weakest results on `helmet` / `no_helmet`.
- Overloading is judged from the whole motorcycle's appearance, not by counting individual riders.
- Educational/research project, not a certified enforcement system.

## License

Code: MIT. Dataset: CC BY 4.0 (Roboflow).

## Website

The demo site in `docs/` is static: the model is exported to ONNX (`python export_onnx.py models/best.pt docs/model/detector.onnx`) and runs in the browser with ONNX Runtime Web, so nothing is uploaded and there is no server. Serve it locally with `cd docs && python -m http.server 8000`, then open http://localhost:8000. Publish it with GitHub Pages (Settings, Pages, branch `main`, folder `/docs`). `python make_gallery.py --images <test images> --labels <test labels>` builds the before/after gallery.
