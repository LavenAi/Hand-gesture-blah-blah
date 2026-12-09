PYTHON ?= python3
MODEL_REPO := https://huggingface.co/anira-project/mediapipe-gesture-recognizer
MODEL_DIR := models/mediapipe-gesture-recognizer
INPUT ?= $(MODEL_DIR)/test
OUTPUT_DIR ?= outputs

.PHONY: help setup clone-model install run webcam web test clean \
        seed-data prepare train export-web crisp-ml proposal proposal-short

help:
	@echo "Core targets:"
	@echo "  make setup          Clone MediaPipe ONNX weights and install Python deps"
	@echo "  make run            Run Python inference on INPUT (default: bundled test images)"
	@echo "  make webcam         Run live Python webcam inference (requires opencv-python)"
	@echo "  make web            Serve the browser Hand Gesture Studio locally on port 8000"
	@echo "  make test           Run full pytest verification suite"
	@echo ""
	@echo "CRISP-ML pipeline & report targets (Lao Sign Language):"
	@echo "  make seed-data      Generate seed dataset in data/raw/seed_dataset.json"
	@echo "  make prepare        Phase 3: validate, split, and augment data/raw/*.json -> data/processed/"
	@echo "  make train          Phases 4-5: train/compare 4 models, generate charts, export ONNX"
	@echo "  make export-web     Phase 6: copy trained lsl_classifier.onnx + metadata.json into docs/models/"
	@echo "  make crisp-ml       Run full pipeline: prepare -> train -> export-web"
	@echo "  make proposal       Regenerate detailed NUOL Project Design Proposal .docx"
	@echo "  make proposal-short Regenerate concise (3-4 lines/section) NUOL Proposal .docx"

clone-model:
	@if [ ! -d "$(MODEL_DIR)/onnx" ]; then \
		mkdir -p models; \
		git lfs install --skip-repo >/dev/null 2>&1 || true; \
		git clone $(MODEL_REPO) $(MODEL_DIR); \
	else \
		echo "Model already cloned at $(MODEL_DIR)"; \
	fi

install:
	$(PYTHON) -m pip install -r requirements.txt

setup: clone-model install

seed-data: clone-model
	$(PYTHON) -m ml.collect_from_images --from-bundled-test --out data/raw/seed_dataset.json

prepare:
	$(PYTHON) -m ml.prepare_data --raw-dir data/raw --out-dir data/processed

train:
	$(PYTHON) -m ml.train_and_evaluate --processed-dir data/processed --artifacts-dir artifacts/lsl_classifier --reports-dir reports

export-web:
	mkdir -p docs/models
	cp artifacts/lsl_classifier/lsl_classifier.onnx docs/models/lsl_classifier.onnx
	cp artifacts/lsl_classifier/metadata.json docs/models/metadata.json
	@echo "Deployed custom LSL ONNX model -> docs/models/"

crisp-ml: prepare train export-web

proposal:
	$(PYTHON) reports/generate_proposal_docx.py

proposal-short:
	PYTHONPATH=. $(PYTHON) reports/generate_proposal_short_docx.py

run: clone-model
	$(PYTHON) run.py "$(INPUT)" --model-dir "$(MODEL_DIR)" --output-dir "$(OUTPUT_DIR)"

webcam: clone-model
	$(PYTHON) run.py --webcam --model-dir "$(MODEL_DIR)"

web:
	$(PYTHON) -m http.server 8000 --directory docs

test: clone-model
	$(PYTHON) -m pytest -v

clean:
	rm -rf "$(OUTPUT_DIR)" data/processed
