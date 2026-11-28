from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

# Class index order is fixed here and used everywhere (training, export, inference).
# Earlier versions relied on flow_from_directory, which sorts folder names
# alphabetically, so index 0 silently became "mask_weared_incorrect".
CLASSES = ("with_mask", "without_mask", "mask_incorrect")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# 128px is what all reported experiments use. On FMD the median face box is
# ~30px wide, so 224px mostly upsamples blur, and it is ~4x slower to train on CPU.
IMG_SIZE = 128

FACE_PROTO = MODELS_DIR / "deploy.prototxt"
FACE_WEIGHTS = MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
DEFAULT_CLASSIFIER = MODELS_DIR / "mask_classifier.keras"
DEFAULT_CALIBRATION = MODELS_DIR / "calibration.json"

# Context added around the detector box before cropping. A bit more at the
# bottom so the chin and the lower edge of the mask stay inside the crop.
CROP_PAD = (0.10, 0.10, 0.10, 0.20)  # left, top, right, bottom (fraction of box)
