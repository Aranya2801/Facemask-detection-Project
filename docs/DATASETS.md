# Datasets

All three are public. `scripts/fetch_data.sh` clones them into `data/raw/`,
`scripts/build_dataset.py` turns them into face crops + `data/manifest.csv`,
and `scripts/make_splits.py` writes `data/splits.csv`.

| name in code | where it comes from | what it is | classes |
|---|---|---|---|
| `rmfd` | [chandrikadeb7/Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection) `dataset/` | 4,095 images, mostly real masked faces from RMFD plus web images, many augmented copies (`0_0_3 copy 12.jpg`) | with / without |
| `smfd` | [prajnasb/observations](https://github.com/prajnasb/observations) `experiements/data/` | 1,376 images; the "with mask" half is the "without" half with a mask pasted on | with / without |
| `fmd` | Kaggle [andrewmvd/face-mask-detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection), via the [GitHub mirror](https://github.com/iAmEthanMai/mask-detection-dataset) | 853 street/crowd scenes, 4,072 boxed faces in PASCAL VOC xml | with / without / worn incorrectly |

The original version of this repo trained on a 2-class RMFD/SMFD-style folder (some
of its images are the same files as the `rmfd` source above).

## How crops are made

* `fmd`: every VOC box is cropped with the same asymmetric padding used at
  inference (`facemask.config.CROP_PAD`). Boxes with a side under 12 px are
  dropped (698 of 4,072; most are background faces in crowds).
* `rmfd` / `smfd`: these are mostly face crops already. If an image is larger
  than 200 px and the SSD finds a face that covers less than 60% of it, the
  SSD crop is used instead, so wide shots look like what the detector produces
  at run time (31% of `rmfd` and 80% of `smfd` images were re-cropped).
* Stored crops are capped at 192 px on the long side. Training uses 128x128.

## Duplicates and groups

Every crop gets a 64-bit difference hash (and the hash of its mirror image).
Candidate pairs within Hamming distance 8 are then checked with the
correlation of 32x32 grayscale thumbnails (>= 0.92). Without that second check,
tiny blurry FMD faces and very symmetric frontal portraits match each other and
union-find chains them into one group of 2,000+ crops.

Verified pairs, together with

* RMFD identity (the person name in `1_0_anhu_0087.jpg`),
* the base name of augmented copies (`0_0_3 copy 12` -> `0_0_3`),
* SMFD pairs (`17.jpg` and `17-with-mask.jpg` are the same photo),
* FMD scene id (all faces from one image),

are merged with union-find into groups. Splits are made over groups (70/15/15,
roughly stratified per source and class, with the rare incorrect-mask class
balanced first).

Numbers from the current build: 8,845 crops, 3,251 verified duplicate pairs,
**1,647 of them between `rmfd` and `smfd`**: the RMFD-mix folder contains most
of SMFD. For the cross-dataset experiment, groups that span more than one
source are removed (`exclude_shared_groups: true`).

## Known problems

* `mask_incorrect` only exists in FMD: 112 usable crops (78 / 17 / 17 across
  train / val / test). Any per-class number for it has a wide interval.
* SMFD masks are pasted on, so models can learn the paste edge rather than
  the mask. It is useful as a stress test, not as a target domain.
* Some labels are wrong (a few FMD "without_mask" faces have a mask under the
  chin, a few RMFD "with_mask" images are drawings). Not cleaned by hand, to
  keep the pipeline reproducible.
