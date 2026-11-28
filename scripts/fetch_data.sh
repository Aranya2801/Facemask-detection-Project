#!/usr/bin/env bash
# Clone the raw public datasets into data/raw (about 1.4 GB in total).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw

clone() {
  [ -d "$2" ] && { echo "skip $2 (exists)"; return; }
  git clone --depth 1 "$1" "$2"
}

clone https://github.com/chandrikadeb7/Face-Mask-Detection.git chandrika
clone https://github.com/prajnasb/observations.git observations
# mirror of the Kaggle andrewmvd/face-mask-detection set (images + VOC xml)
clone https://github.com/iAmEthanMai/mask-detection-dataset.git kaggle853

echo "done. next: python scripts/build_dataset.py"
