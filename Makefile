PYTHON ?= python3
MODEL_REPO := https://huggingface.co/anira-project/mediapipe-gesture-recognizer
MODEL_DIR := models/mediapipe-gesture-recognizer
INPUT ?= $(MODEL_DIR)/test
OUTPUT_DIR ?= outputs

.PHONY: help setup clone-model install run webcam web test clean

help:
	@echo "Targets:"
	@echo "  make clone-model   Clone anira-project/mediapipe-gesture-recognizer into $(MODEL_DIR)"
	@echo "  make install       Install Python dependencies from requirements.txt"
	@echo "  make setup         Clone model weights and install dependencies"
	@echo "  make run           Run gesture recognition on INPUT (default: bundled test images)"
	@echo "  make webcam        Run live webcam gesture recognition (requires opencv-python)"
	@echo "  make web           Serve the browser Hand Gesture Studio locally on port 8000"
	@echo "  make test          Run pytest verification suite"
	@echo "  make clean         Remove generated outputs/"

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

run: clone-model
	$(PYTHON) run.py "$(INPUT)" --model-dir "$(MODEL_DIR)" --output-dir "$(OUTPUT_DIR)"

webcam: clone-model
	$(PYTHON) run.py --webcam --model-dir "$(MODEL_DIR)"

web:
	$(PYTHON) -m http.server 8000 --directory docs

test: clone-model
	$(PYTHON) -m pytest -v

clean:
	rm -rf "$(OUTPUT_DIR)"
