# Deploying InfraSight

The target is a free Hugging Face Space: Gradio SDK, ZeroGPU hardware. **It has not been
deployed yet.** The steps below follow the Spaces documentation as read on 2026-12-20; what
only a real build can show is listed under "Not verified yet".

## What runs where

Model weights are not in this repository. They live in a Hugging Face model repo. The Space
downloads and loads them when it starts; a failed download stops the start, with the reason in
the Space's log. Locally they load with the first photo.

| Artifact | Size | Name in the weights repo |
|----------|------|--------------------------|
| YOLOv8m-seg pothole outlines | 55 MB | `pothole_outline_v2.pt` |
| YOLOv8n-seg A4 sheet | 7 MB | `reference_seg_v7.pt` |
| Depth Anything V2 Small (Apache-2.0) | about 100 MB | from `depth-anything/Depth-Anything-V2-Small-hf` |

`src/utils/weights.py` resolves each one: a local file when there is one, the Hub otherwise.

Publish no earlier weight. All of them learned partly from stock photos or from sets with an
unclear licence; `docs/TRAINING.md` lists what these two learned from.

## What the free tier allows

From the [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu):

- A free personal account can host up to 2 ZeroGPU Spaces, with a verified email and an account
  older than 30 days.
- Visitors get a daily GPU quota: 2 minutes without an account, 5 minutes with a free one. Past
  it the app says the quota is used up and points to the samples, which need no GPU.
  `gradio_app/models.py` asks for `spaces.GPU(duration=20)` (which `spaces` 0.53.0 multiplies by
  1.5 on RTX PRO 6000 hardware, reserving 30 s of an anonymous visitor's 120 s); adjust that
  duration after measuring the first real run on the Space.
- Supported PyTorch starts at 2.8.0, and Python is 3.10.13 or 3.12.12. `requirements.txt` and the
  front matter of `README.md` follow that; `tests/test_space_files.py` checks them.

## 1. Publish the weights

Create the model repo `Ihsan-p1/infrasight-weights`, then upload the two files under the names
`config/config.yaml` expects:

```bash
hf auth login

hf upload Ihsan-p1/infrasight-weights models/weights/pothole_seg/pothole_outline_v2.pt pothole_outline_v2.pt
hf upload Ihsan-p1/infrasight-weights models/weights/reference/reference_seg_v7.pt reference_seg_v7.pt
```

The YOLO weights are AGPL-3.0, so the weights repo is too. Its `README.md` starts with:

```yaml
---
license: agpl-3.0
---
```

Below it, copy the table of training data from `docs/TRAINING.md`: PothRGBD (MIT), the saras-project photos
(CC BY 4.0) and the rendered cards (Apache-2.0) have to be credited wherever the weights are published.

For a repo under another name, set `INFRASIGHT_WEIGHTS_REPO` instead of editing the config.

Check that every weight resolves:

```bash
python -m src.utils.weights
```

It prints the path found for each model and exits non-zero if one is missing. To prove the Hub
path rather than the local one, run it in a clone without `models/weights/`.

## 2. Create the Space

Merge `gradio-rebuild` into `main` and push `main` to GitHub first. The app links there as its
source, which the AGPL asks of a hosted app, so the code on GitHub has to be the code the Space
runs.

Create a Space with the Gradio SDK and ZeroGPU hardware. The front matter of `README.md`
supplies the title, the Gradio and Python versions and the start file. `requirements.txt` lists
the Python packages, `packages.txt` the Debian packages (`libgl1` and `libglib2.0-0`).

Do not push the git history to the Space: this repository and its history hold plain binary image
files without Xet/LFS, so Hugging Face will very likely refuse a direct `git push`. Export a clean
snapshot of `main` into an empty folder and upload it with the `hf` CLI instead (syntax checked
against installed `huggingface-hub==0.36.0` via `hf upload --help` and the
[Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/guides/cli); **not run
against a live Space yet**):

```bash
git checkout main
git merge gradio-rebuild
git push origin main

rm -rf /tmp/infrasight-space && mkdir -p /tmp/infrasight-space
git archive main | tar -x -C /tmp/infrasight-space
cd /tmp/infrasight-space
hf upload Ihsan-p1/InfraSight . --repo-type space
```

A private weights repo also needs `HF_TOKEN`, set as a secret in the Space settings.

## 3. Check it by hand

- The five samples open at once, without using GPU time.
- A photo with an A4 sheet, taken from about 1 m, gives an area and a cost; typing a depth adds the
  class and the volume.
- A photo without a reference shows the potholes and refuses to give centimetres.
- The PDF prints and the CSV opens.
- Compare one uploaded sample with its stored result. The Space runs a newer PyTorch than the
  machine the stored figures came from.

## Not verified yet

- **The numbers on PyTorch 2.8.** Everything measured so far used 2.6.0.
- **Loading at start-up.** The models load before any GPU is there, through ZeroGPU's stand-in for
  CUDA. On the laptop, with that stand-in switched on by hand, a photo gave the same area as with
  normal loading. The fork into a GPU worker has not been run.
- **The build itself.** pip resolves the pinned packages for Linux and Python 3.12; nothing was
  installed or started there.

## What this deployment does not do

**It keeps nothing.** There is no history. The uploaded original is deleted once it is read. Its
copies in the temporary folder (without EXIF or location data) are deleted before a new upload is
saved once they are older than 24 hours, or when the Space restarts. The PDF and the CSV are how
a result leaves the app.

**It measures one photo at a time.** Measuring has its own queue, so other visitors can still
open samples and change options meanwhile, but two uploads wait for each other.

## Updating

New weights: upload under the same name and restart the Space. New code: merge into `main`, push
to GitHub, export a fresh `git archive main` into an empty folder, and run
`hf upload Ihsan-p1/InfraSight . --repo-type space` (add `--delete "*"` if files were removed);
the Space rebuilds automatically.
