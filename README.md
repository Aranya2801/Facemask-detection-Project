# Face Mask Detection: what actually works, and where it breaks

Real-time face mask detection (with mask / no mask / mask worn incorrectly)
with a MobileNetV2 classifier on top of OpenCV's res10 SSD face detector, plus
a small Flask dashboard.

The bigger part of this repo is an evaluation study. The first version of this
project (the notebooks in `notebooks/early_experiments/`) reported high accuracy
on an image-level random split, like most mask-detection repos do. When I went
back to it I found that 83% of those "test" images had a duplicate, a mirrored
copy or the same person in the training set, and that the model had never been
tested on a real crowd scene. So I rebuilt it around a cleaner protocol:

- three public datasets merged into one face-crop set, with **near-duplicate
  detection** (perceptual hash + thumbnail correlation) and **group-aware
  splits** (no person, duplicate or scene on both sides of the split)
- a 3-class model, with confidence intervals that resample whole groups
- **cross-dataset** tests (train on one source, test on the others)
- **calibration** (temperature scaling), **robustness** to blur, noise, JPEG,
  low light and tiny faces, and **class activation maps**
- an **end-to-end** evaluation on full street scenes, which turned out to be the
  most useful result: the classifier is not the weak part, the face detector is

![detections on held-out FMD scenes](reports/figures/demo_fmd_test.jpg)
<sub>Held-out FMD test scenes. Note the masked faces in the back that get no box at all: see "end-to-end" below.</sub>

## Results in short

All numbers are on the group-aware test split (1,330 face crops, none of them
sharing a person, duplicate or scene with training). Full tables, intervals
and plots are in [`reports/RESULTS.md`](reports/RESULTS.md).

| model | test acc. | balanced acc. [95% CI] | recall: no mask | recall: incorrect | FMD (in the wild) acc. |
|---|---|---|---|---|---|
| v1 model (2-class, 224px) from the old notebooks | – | – | – | – | 60.6% (2-class) |
| MobileNetV2, frozen backbone | 92.0% | 81.0 [71.9, 90.2] | 91.2% | 10/17 | 83.0% |
| MobileNetV2 0.35, fine-tuned | 97.0% | 89.9 [80.8, 96.7] | 94.3% | 13/17 | 93.5% |
| MobileNetV2 1.0, fine-tuned, no class weights | **98.0%** | 92.9 [84.9, 98.9] | 98.3% | 14/17 | **96.1%** |
| **MobileNetV2 1.0, fine-tuned, class weights (default)** | 96.6% | **95.8 [91.2, 98.4]** | 96.6% | **16/17** | 93.9% |

What I took away from it:

1. **The face detector is the bottleneck.** On 125 held-out crowd scenes
   (627 faces), the classifier gets 92 to 96% of annotated masked and
   unmasked faces right, but
   the stock SSD (300px input) only finds 20% of the unmasked faces, because
   most faces in those scenes are under 24px. End to end, only 19% of the
   people without a mask get flagged. Running the SSD at 600px raises that to
   46%, at 3x the detector cost and 5x more false boxes. `--face-input 600`
   exposes that setting.
2. **Leakage is everywhere in the data, but here it barely moved the score.**
   The RMFD-mix folder that most tutorials use contains most of SMFD (1,647
   duplicate pairs), and a random split leaks 83% of the test set. Comparing
   both models on the same 195 images, the random-split model is about 1.5
   points better on images whose duplicates it trained on, and identical on
   unseen ones. The task is easy enough on these curated crops that
   memorisation doesn't buy much. The real overestimate came from never
   testing on in-the-wild faces: the v1 model drops to 60.6% there.
3. **Class weights trade precision for violations caught.** "Mask worn
   incorrectly" is 1.3% of the data. Weighting catches 16/17 of them in test
   (vs 14/17) but labels 22 correctly-masked faces as incorrect. With only 17
   test examples that difference is 2 images, so treat it as a direction, not a
   result. Shifting the logit on validation data gives the other operating
   point without retraining (see RESULTS.md).
4. **Synthetic masks don't transfer.** A model trained only on SMFD (masks
   pasted onto photos) is near-perfect on SMFD and much worse on real
   photos. See the cross-dataset matrix in RESULTS.md.
5. Calibration is already decent (ECE 0.032, 0.021 after temperature scaling),
   tiny faces are handled well (balanced acc. 0.87 at 12px), and heavy JPEG,
   noise and low light are the real weaknesses. The incorrect-mask class
   collapses first under every corruption.

## Quick start

```bash
git clone https://github.com/Aranya2801/Facemask-detection-Project.git
cd Facemask-detection-Project
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The trained classifier (`models/mask_classifier.keras`, 9.6 MB) and the face
detector are in the repo, so this works without training anything:

```bash
python detect.py image photo.jpg --out result.jpg
python detect.py folder photos/ --out annotated/ --csv summary.csv
python detect.py video clip.mp4 --out clip_annotated.mp4
python detect.py webcam --log-dir logs --beep              # q quit, s snapshot, p pause
python detect.py image crowd.jpg --face-input 600          # better for small faces
```

Dashboard (live stream, counts, compliance rate, alert log) at http://127.0.0.1:5000:

```bash
python app/server.py                         # webcam 0
python app/server.py --source rtsp://...     # IP camera or video file
docker compose up                            # same, in Docker
```

REST API: `POST /api/detect` (multipart field `image`), `GET /api/stats`,
`GET /api/logs`, `PUT /api/config` (`alerts_enabled`, `min_confidence`).

From Python:

```python
import cv2
from facemask.pipeline import MaskDetector

det = MaskDetector()                       # or MaskDetector("models/mask_classifier_int8.tflite")
for d in det(cv2.imread("photo.jpg")):
    print(d.label, round(d.confidence, 3), d.bbox)
```

Predictions under `min_confidence` (0.6 by default, after temperature scaling)
come back as `uncertain` instead of being forced into a class.

## Reproducing the study

Everything runs on CPU. I used a 2-core machine; the whole thing takes about
2.5 hours, most of it training.

```bash
make data     # clone the 3 datasets, build crops + manifest, dedupe, split  (~10 min)
make train    # the 9 training runs in scripts/run_all.sh                    (~1.5 h)
make eval     # metrics, CIs, calibration, robustness, CAMs, end-to-end, TFLite export
make test
```

Datasets and how the crops and groups are built: [`docs/DATASETS.md`](docs/DATASETS.md).
The main config is `configs/main.yaml`. Any key can be overridden, e.g.
`python scripts/train.py --name test --set alpha=0.35 finetune_epochs=4`.

## Repo layout

```
facemask/            library: face detector, classifier, pipeline, data, dedup, metrics, alerts
scripts/             dataset build, training, evaluation and analysis scripts
configs/main.yaml    training config for the final model
app/                 Flask server + dashboard (templates/, static/)
detect.py            command line: image / folder / video / webcam
models/              res10 SSD, final classifier (.keras + TFLite), calibration.json, v1 model
reports/             RESULTS.md, json outputs of every script, figures/
docs/DATASETS.md     data sources, cropping, dedup and split details
notebooks/early_experiments/   the original v1 notebooks, kept for history
tests/               pytest (core logic + API with a stub model)
```

## Limitations

- Only 112 "incorrect" faces exist across all three datasets (17 in test), so
  anything said about that class has a wide interval.
- FMD is the only in-the-wild source and it is mostly East Asian street
  scenes from 2020. I have not measured performance across demographics,
  and there's no reason to assume it's uniform.
- The res10 SSD is from 2017 and misses small faces. Swapping in a modern
  detector (RetinaFace, YuNet, SCRFD) is the obvious next step and should help
  more than any change to the classifier.
- Labels are used as given. I saw a few wrong ones while looking at errors and
  didn't fix them by hand.

## References

- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017
- Zhou et al., *Learning Deep Features for Discriminative Localization* (CAM), CVPR 2016
- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions*, ICLR 2019
- Wang et al., *Masked Face Recognition Dataset and Application* (RMFD), 2020
- Datasets: see [`docs/DATASETS.md`](docs/DATASETS.md)

## License

MIT. Dataset images belong to their respective sources and are not
redistributed here (only scripts to download them).
