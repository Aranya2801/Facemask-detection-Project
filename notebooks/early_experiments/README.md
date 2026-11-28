# Early experiments (v1)

These are the notebooks from the first version of the project, kept as-is for
history. They are not used by the current code.

| notebook | what it was |
|---|---|
| `01_simple_cnn_colab.ipynb` | first try: 2-conv CNN, Colab, random split |
| `02_simple_cnn_local.ipynb` | same model run locally |
| `03_mobilenetv2_training.ipynb` | MobileNetV2 transfer learning at 224px (produced `models/legacy_mask_detector_2class.h5`) |
| `04_opencv_video_demo.ipynb` | res10 SSD + classifier on webcam/video |

Things these got wrong, which the current version fixes: image-level random
splits on data full of duplicate and same-person images (so the test score
could not be trusted, even if the inflation turned out to be small here), no
held-out test set separate from the early-stopping set, never testing on
in-the-wild scenes, and only two classes. See `reports/RESULTS.md`.
