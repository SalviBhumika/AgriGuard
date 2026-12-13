# AgriGuard recruiter demonstration

## What the demo shows

A ready-to-run [Google Colab notebook](https://colab.research.google.com/github/SalviBhumika/AgriGuard/blob/main/notebooks/04_recruiter_demo_and_robustness.ipynb) mounts Drive, updates the repository, generates the image and video artifacts, and runs an initial 20-image robustness stress test.


The visual demo runs the trained segmentation checkpoint on a field image, then passes the three-class prediction and pixel probabilities into the crop-protection spraying simulator. It produces four side-by-side views:

1. Original field image.
2. Background/crop/weed segmentation.
3. Simulated spray, no-spray, reinspection and crop-buffer decision map.
4. The simulated decisions overlaid on the field image.

The JSON sidecar records the input size, device, confidence threshold, crop-buffer size, predicted class pixel counts and simulated spray-area percentage.

**Important:** this is a software simulation. No physical sprayer, robot, nozzle, live camera or actuator is connected. The default demo does not use MC-dropout uncertainty, so the reinspection mask will normally be empty unless uncertainty is supplied by a future integration. The crop buffer is a pixel radius, not a calibrated distance on the ground.

## Reproducible environment

Use Python 3.10 or 3.11 and install the repository training requirements. Keep the checkpoint and dataset outside Git.

```bash
git clone https://github.com/SalviBhumika/AgriGuard.git
cd AgriGuard
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Prepare the PhenoBench manifest using the documented dataset adapter and use the trained checkpoint. For the Colab workflow, see the [T4 notebook](https://colab.research.google.com/github/SalviBhumika/AgriGuard/blob/main/notebooks/00_colab_t4_gpu_training.ipynb).

## Generate a single-image demonstration

```bash
python -m src.robotics.spraying_demo \
  --image /path/to/field_image.png \
  --checkpoint /path/to/best.pt \
  --out results/spraying_demo.png \
  --json-out results/spraying_demo.json \
  --confidence 0.80 \
  --crop-buffer 3
```

The output is a 4-panel PNG plus a JSON report. Confidence and crop buffer are configurable so their effect can be explored; record these settings with any screenshots or reported numbers.

## Generate a short MP4 video

Install the optional video writer:

```bash
pip install -r requirements-demo.txt
```

Then create a deterministic sample video from the validation manifest:

```bash
python -m scripts.create_spraying_demo_video \
  --manifest data/processed/phenobench/val.csv \
  --checkpoint /path/to/best.pt \
  --out results/agriguard_spraying_demo.mp4 \
  --summary-json results/agriguard_spraying_demo_video.json \
  --max-frames 12 --fps 2 --seed 42 \
  --confidence 0.80 --crop-buffer 3
```

The script selects a reproducible random subset of manifest images and writes both an MP4 and a JSON summary. Because the clips are sampled from validation data, label the video as a validation demonstration—not as an independent test benchmark or proof of field performance.

## Architecture

See [docs/architecture.md](architecture.md) for the component diagram, data flow, simulator decision rules and safety limitations.

## Kilter relevance

Kilter's AX-1 uses camera-based AI perception to distinguish weeds from crops and target weeds with its Single Drop Technology. AgriGuard is a relevant portfolio prototype because it demonstrates semantic crop/weed perception, confidence-thresholded target selection, crop-protection buffers, software-generated spray/no-spray masks, model evaluation, and an inference/deployment path.

It is not a replica of AX-1 and has not been integrated with Kilter hardware, nozzle control, robot navigation or field operations. Use it to discuss transferable perception-to-action engineering, not to imply access to Kilter's internal design.
