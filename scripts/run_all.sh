#!/usr/bin/env bash
# All training runs reported in reports/RESULTS.md, in the order they were run.
set -e
cd "$(dirname "$0")/.."
run() { n=$1; shift; [ -f runs/$n/preds.npz ] && { echo "skip $n"; return; }
        python scripts/train.py --name "$n" "$@" | tee "runs/$n.log"; }
mkdir -p runs

run mnv2_ft                                              # main model
run mnv2_ft_leaky      --set split_col=split_random      # same, image-level random split
run mnv2_frozen        --set finetune_epochs=0 head_epochs=10
run mnv2_035_ft        --set alpha=0.35
run small_cnn          --set model=small_cnn lr_head=1e-3
run mnv2_ft_noweights  --set class_weight=none

# cross-dataset: one 2-class model per source. RMFD-mix contains ~95% of SMFD,
# so the RMFD model drops those shared groups (= trained on real photos only)
run x_rmfd --set "sources=[rmfd]" num_classes=2 exclude_shared_groups=true head_epochs=2 finetune_epochs=6
run x_smfd --set "sources=[smfd]" num_classes=2 head_epochs=2 finetune_epochs=6
run x_fmd  --set "sources=[fmd]"  num_classes=2 head_epochs=2 finetune_epochs=6
python -c "import keras; keras.models.load_model('runs/mnv2_ft/model.keras', compile=False).save('models/mask_classifier.keras')"  # drops optimizer state
