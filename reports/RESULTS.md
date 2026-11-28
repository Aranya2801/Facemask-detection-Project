# Results

Every number here is produced by a script in `scripts/`, and the raw outputs sit
next to this file as json (`results.json`, `robustness.json`,
`pipeline_fmd.json`, `export_benchmark.json`, `cam_stats.json`,
`legacy_baseline.json`). Hardware: a 2-core x86 CPU, no GPU. Single runs with
seed 42. I did not repeat runs with other seeds, so differences of a point or
two between models are within noise. The bootstrap intervals give a sense of
how much.

## 1. Data

![dataset overview](figures/dataset_overview.png)

8,845 face crops from three sources (details in `docs/DATASETS.md`), merged
into 2,388 groups (same person, same scene, near-duplicate or pasted-mask
pair). Group-aware split: 6,187 / 1,328 / 1,330 crops (1,701 / 340 / 347
groups) for train / val / test. The val split is used for checkpoint
selection, temperature fitting and the threshold experiment. Test is only
used for the numbers below.

Two things came out of building the dataset before any training:

* **RMFD-mix contains SMFD.** 1,647 of the 3,251 verified duplicate pairs are
  between those two sources, and 94.5% of SMFD crops have a copy in the RMFD-mix
  folder. Many tutorials evaluate "on RMFD" and "on SMFD" as if they were two
  datasets.
* **A random split leaks most of the test set.** With a stratified image-level
  split, 83.1% of test crops share a duplicate, person or scene group with a
  training crop. With the group split it is 0% by construction.

Confidence intervals resample whole test groups (1,000 bootstrap draws), since
faces from one scene or one person are not independent.

## 2. Classifier comparison

All models take 128x128 crops, are trained with the same augmentation
(flip, scale/shift, color jitter, random down-up sampling) and use label
smoothing 0.05. The MobileNetV2 models start from ImageNet weights.
Fine-tuning unfreezes block 12 onwards with BatchNorm kept frozen, AdamW, cosine
decay. The checkpoint with the best val balanced accuracy is kept.

Test set, 3 classes, 1,330 crops (837 with mask / 476 without / 17 incorrect):

| model | params | train time | acc. | balanced acc. [95% CI] | macro-F1 [95% CI] | recall with / without / incorrect | ms per crop* |
|---|---|---|---|---|---|---|---|
| small CNN, from scratch (v1 notebook architecture) | 0.81 M | 2.9 min | 91.7% | 89.2 [79.9, 95.3] | 0.759 [0.675, 0.824] | 89.8 / 95.4 / 14 of 17 | 1.3 |
| MobileNetV2 1.0, frozen backbone | 2.26 M | 5.4 min | 92.0% | 81.0 [71.9, 90.2] | 0.706 [0.655, 0.748] | 93.1 / 91.2 / 10 of 17 | 9.1 |
| MobileNetV2 0.35, fine-tuned | 0.41 M | 7.2 min | 97.0% | 89.9 [80.8, 96.7] | 0.847 [0.757, 0.908] | 98.9 / 94.3 / 13 of 17 | 6.2 |
| MobileNetV2 1.0, fine-tuned, no class weights | 2.26 M | 9.7 min | **98.0%** | 92.9 [84.9, 98.9] | **0.879** [0.800, 0.930] | 98.1 / 98.3 / 14 of 17 | 9.1 |
| **MobileNetV2 1.0, fine-tuned, sqrt-inverse class weights (default)** | 2.26 M | 14.0 min | 96.6% | **95.8** [91.2, 98.4] | 0.821 [0.754, 0.876] | 96.7 / 96.6 / **16 of 17** | 9.1 |

\* Keras in graph mode, batch 1, 2 CPU threads. TFLite numbers are in section 7.

Per source, accuracy of the same models:

| model | RMFD-mix (616) | SMFD (207) | FMD (507, 3-class) | FMD balanced acc. |
|---|---|---|---|---|
| v1 model from the old notebooks (2-class, 224px)** | 94.8% | 100% | 60.6% (2-class, 490) | 75.4 |
| small CNN | 90.4% | 94.7% | 92.1% | 86.9 |
| MobileNetV2 frozen | 96.8% | 99.5% | 83.0% | 67.8 |
| MobileNetV2 0.35 fine-tuned | 99.0% | 99.5% | 93.5% | 82.6 |
| MobileNetV2 fine-tuned, no weights | 98.9% | 100% | 96.1% | 91.1 |
| **MobileNetV2 fine-tuned, weighted** | 97.9% | 99.5% | 93.9% | **92.0** |

\*\* The v1 model was trained with a random split on data that overlaps
RMFD-mix/SMFD, so its first two columns are probably optimistic. It never saw
FMD. On FMD it calls most real masked faces "no mask" (with-mask recall 53%).
That column is the honest one, and it is the main reason the old README's
numbers didn't mean much.

Observations:

* **Fine-tuning matters more than model size.** The frozen ImageNet backbone is
  fine on the curated crops but falls apart on FMD (67.8 balanced). Even the
  0.35-width model, fine-tuned, is far better.
* **The from-scratch CNN is a surprisingly decent baseline** on balanced
  accuracy, but it has the lowest plain accuracy of all models: it calls 60
  masked faces "no mask" and 35 faces "incorrect" that aren't.
* **Class weights: a recall/precision trade on 17 examples.** Weighting gets
  16/17 incorrect masks instead of 14/17, but marks 22 correct masks as
  incorrect (precision for that class: 16/46). The difference in recall is two
  images and the intervals overlap heavily, so I'd call this a direction
  rather than a result. I kept the weighted model as the default because for
  a compliance tool a missed violation costs more than a false flag.

Confusion matrix of the default model (test, all sources and FMD only):

<p><img src="figures/confusion_all.png" width="45%"> <img src="figures/confusion_fmd.png" width="45%"></p>

### Choosing the operating point without retraining

Instead of training twice, the decision rule can be moved: add a bias to the
"incorrect" logit, chosen on val to maximise macro-F1. The best val bias was
-3.9 (close to the end of the search range, so the val set is basically
saying "never predict incorrect unless very sure"). On test:

| | balanced acc. | macro-F1 [95% CI] | recall with / without / incorrect |
|---|---|---|---|
| default (bias 0) | 95.8 | 0.821 [0.754, 0.876] | 96.7 / 96.6 / 16 of 17 |
| bias -3.9 (val-tuned for macro-F1) | 81.3 | 0.860 [0.766, 0.926] | 99.2 / 97.7 / 8 of 17 |

With 17 val examples of the rare class, tuning on val is itself noisy. The
bias is saved in `models/calibration.json` for reference but is **not**
applied by default.

## 3. Does the split actually change the score?

Same config trained twice: once on the group split, once on a stratified
image-level random split. Naively the random-split model reports 96.8%
accuracy on its own test set and the group-split model 96.6%, so it looks like
nothing happened. That comparison is on different test sets, though. A fairer
check takes the 195 crops that are in the test set under **both** splits and
compares the two models on exactly those images, grouped by what the
random-split model saw in training:

![paired leakage comparison](figures/leakage.png)

| test images (in test under both splits) | n | random-split model | group-split model |
|---|---|---|---|
| has a verified near-duplicate in the random-split train set | 35 | 100% | 97.1% |
| same person/scene in train, no duplicate | 125 | 98.4% | 96.8% |
| group not seen in train | 35 | 100% | 100% |
| all | 195 | 99.0% | 97.4% |

The direction is what you would expect from memorisation: the random-split
model is better exactly where it has seen a copy or the same person, and
identical where it hasn't. The size is small (about 1.5 points, n=195, well
inside the noise). My reading: on curated crops this task is easy enough that
leakage does not buy much accuracy. **The real overestimate in v1 was
not the split, it was testing only on the same kind of data the model was
trained on** (see section 4 and the 60.6% FMD number above). The group split is
still the right protocol, since there's no way to know in advance how much a
leak will matter.

## 4. Cross-dataset generalisation

One 2-class model per source, same recipe with fewer epochs (2 head + 6
fine-tune). Since RMFD-mix contains most of SMFD, the RMFD model drops all
groups that also contain SMFD crops (so it's trained on the real photos only),
and the RMFD test column also uses only its real-photo part.

![cross-dataset matrix](figures/cross_dataset.png)

| trained on \ tested on | RMFD real part | SMFD | FMD in the wild |
|---|---|---|---|
| RMFD real part (1,861 train) | 99.2 | 95.2 | 84.4 |
| SMFD synthetic (962 train) | 90.5 | 99.0 | **76.6** |
| FMD in the wild (2,282 train) | **99.1** | **99.5** | 98.3 |

* **Synthetic masks don't transfer.** The SMFD model is near-perfect on
  SMFD but labels 43% of real masked faces in FMD as "no mask" (with-mask recall
  56.9%). It most likely learns the paste boundary and the few mask templates.
* **Training on the hard, small, in-the-wild faces transfers to the easy
  ones, not the other way round.** The FMD model is at 99% on both curated
  sets; the RMFD model drops to 84% on FMD.
* If you can only label one kind of data, label crops from the cameras you
  will deploy on.

## 5. Calibration

Temperature fitted on val by NLL grid search. Test, default model:

| | ECE (15 bins) | NLL |
|---|---|---|
| raw | 0.032 | 0.102 |
| temperature scaled (T = 0.82) | 0.021 | 0.092 |

<img src="figures/reliability.png" width="45%">

T < 1 means the model is slightly *under*-confident overall, which is expected with
label smoothing and class weights. About 95% of predictions have confidence
above 0.9 and are well calibrated there. The few low-confidence predictions are
right less often than their confidence suggests, which is what the
`uncertain` cutoff (0.6 by default) is for. Every model in the table ends
up with T between 0.5 and 0.82.

## 6. What does the model look at?

The head is global average pooling + one dense layer, so Grad-CAM reduces
exactly to CAM: map_c = sum_k W[k, c] * A_k over the last 4x4x1280 feature map.
Share of the positive evidence for the predicted class that falls in the lower
half of the crop (correctly classified test crops):

| class | n | lower-half share (mean) |
|---|---|---|
| without mask | 459 | 0.90 |
| mask incorrect | 16 | 0.73 |
| with mask | 813 | 0.49 |

![CAM examples](figures/cam_examples.png)

"No mask" is decided almost entirely from the mouth/nose region, which is
what we want. "With mask" evidence is spread over the whole mask including
its upper edge across the nose, which sits near the middle of the crop
because of the extra bottom padding. The errors are informative: a **hand
over the mouth** is called "incorrect", and a blurry, incorrectly worn mask
is called "with mask". Hands covering the face are rare in all three
sources, so the first one is a gap in the training data rather than
something the model could have learned.

## 7. Robustness

Corruptions applied to the test crops before resizing, default model,
balanced accuracy (clean: 0.959; slightly different from the 0.958 above
because this path uses OpenCV resizing instead of tf.image):

| corruption | mild | medium | severe |
|---|---|---|---|
| Gaussian blur, sigma 1 / 2 / 3 | 0.900 | 0.837 | 0.748 |
| Gaussian noise, std 0.04 / 0.08 / 0.16 | 0.826 | 0.719 | 0.597 |
| JPEG quality 30 / 15 / 5 | 0.919 | 0.847 | 0.500 |
| low light, gain 0.5 / 0.25 / 0.12 (+ sensor noise) | 0.842 | 0.729 | 0.605 |
| face resolution 32 / 20 / 12 px | 0.935 | 0.929 | 0.866 |

![robustness](figures/robustness.png)

* **Small faces are handled well.** 0.87 balanced accuracy at 12 px, thanks
  to the random down/up-sampling augmentation. So the small-face problem
  in section 8 is the detector's, not the classifier's.
* **The incorrect-mask class goes first** under every corruption. It depends
  on fine detail (is the nose covered?), which is exactly what blur, noise and
  low light remove.
* **Heavy JPEG is dangerous for the use case.** At quality 5, recall for
  "no mask" drops to 21%: blocky unmasked faces are called masked. CCTV
  streams at low bitrate can get close to this.

## 8. End to end on full scenes (detector + classifier)

The FMD test split has 125 full scenes with 627 annotated faces (including
the tiny ones excluded from the crop set). Each annotated face counts. If the
SSD does not produce a box with IoU >= 0.3, it's a miss.

| | with mask | without mask | incorrect |
|---|---|---|---|
| classifier on the annotated boxes (perfect detector) | 96.3% | 92.4% | 78.9% |
| SSD recall, 300px input (stock) | 39.1% | 20.0% | 52.6% |
| **end to end, 300px** | 37.8% | **18.6%** | 31.6% |
| SSD recall, 600px input | 56.8% | 47.6% | 68.4% |
| **end to end, 600px** | 54.4% | **45.5%** | 47.4% |

False boxes over the 125 scenes: 18 at 300px, 91 at 600px.

SSD recall by face size (300px input): under 24 px 5% (356 faces, 57% of
all faces in these scenes), 24-48 px 61%, 48-96 px 91%, over 96 px 100%.

![end to end](figures/pipeline_fmd.png)

**This is the most useful result in the project.** The classifier is good
on any face it is given, but in crowd scenes the stock detector never sees
most faces. Unmasked faces fare worst partly because they are smaller in this
data (median 27 px wide vs 32 px for masked faces), so it is mostly a size
effect, not something about masks. Feeding the SSD a 600px input more than
doubles end-to-end recall for unmasked people, at about 3x the detector cost
(85 ms vs 27 ms per 640x480 frame on this CPU).
A modern small-face detector is where the next improvement would come from.

## 9. Deployment size and speed

Default model, converted with `scripts/export_tflite.py` (int8 uses 300
training crops for calibration), test balanced accuracy and latency on the
same 2-core CPU:

| format | size | balanced acc. | ms per face crop |
|---|---|---|---|
| Keras (.keras), graph mode | 9.6 MB | 0.959 | 9.1 |
| TFLite fp32 | 8.9 MB | 0.959 | 1.5 |
| TFLite fp16 weights | 4.5 MB | 0.960 | 1.5 |
| TFLite int8 | 2.7 MB | 0.956 | 1.0 |

The res10 SSD takes about 24 ms per 640x480 frame at 300px input. With the
int8 classifier, a frame with 5 faces is about 24 + 5 x 1 = 29 ms of compute
(roughly 30 fps before video decoding and drawing). Int8 quantization costs
0.3 points of balanced accuracy.

## Reproduce

```
make data && make train && make eval
```

Runs and their configs: `scripts/run_all.sh` and `configs/main.yaml`.
