# full reproduction, roughly 2.5 h on a 2-core CPU
.PHONY: data train eval test

data:
	bash scripts/fetch_data.sh
	python scripts/build_dataset.py
	python scripts/make_splits.py

train:
	bash scripts/run_all.sh

eval:
	python scripts/evaluate.py --main mnv2_ft
	python scripts/legacy_baseline.py
	python scripts/robustness.py
	python scripts/gradcam.py
	python scripts/eval_pipeline.py
	python scripts/export_tflite.py
	python scripts/make_figures.py

test:
	python -m pytest -q
