# Publish the website (free, always on)

This folder is the complete project: code, weights (`models/`), and the website (`docs/`).

## 1. New GitHub repository
Create a **new** repository for this project (suggested name: `motorcycle-violation-detection-scratch`), because it is a different project from the pretrained YOLOv8n one. Keep the old repo and link to it as "Earlier experiment" (the website already does).

```
cd this-folder
git init
git add .
git commit -m "From-scratch motorcycle violation detector and demo website"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/motorcycle-violation-detection-scratch.git
git push -u origin main
```
(Or drag the folder's contents into the new repo with GitHub's "Add file → Upload files". Weights are 11 MB each, which is fine.)

## 2. Turn on the website
GitHub repo → **Settings → Pages → Build and deployment → Deploy from a branch → Branch `main`, folder `/docs` → Save.**
After about a minute it is live at `https://YOUR-USERNAME.github.io/motorcycle-violation-detection-scratch/`.

## 3. Fill in the links (edit `docs/config.js`, then commit and push)
- `repoUrl`: your new repo URL.
- `videoUrl`: YouTube → open your video → Share → Embed → copy the address inside `src="..."`. It looks like `https://www.youtube.com/embed/XXXXXXXXXXX`.
- Also paste the live site link and the YouTube link into `README.md` (the two TODO lines).

## 4. Add real example photos (before / after gallery)
From this folder, with your test images and labels:
```
python make_gallery.py --weights models/best.pt --images PATH/test/images --labels PATH/test/labels --n 8
```
This fills `docs/gallery` and `docs/examples`. Commit and push.

## 5. Add test-set scores (optional)
`python -m detector.evaluate --weights models/best.pt --data PATH/dataset --split test`, then save the numbers as `docs/results.json` (the `test_metrics.json` that `train.py` already wrote in `runs/small/` works as is). The site and report then show a test-set row.

## Run it on your computer first
```
cd docs
python -m http.server 8000
```
Open http://localhost:8000 (do not double-click index.html).
