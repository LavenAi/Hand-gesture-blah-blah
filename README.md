# Lao Sign Language Recognition & Hand Gesture Studio (CRISP-ML)

End-to-end **CRISP-ML** project for **Lao Sign Language (`ພາສາມືລາວ`)** recognition, interactive sign coaching, and webcam gesture games — built on top of [`anira-project/mediapipe-gesture-recognizer`](https://huggingface.co/anira-project/mediapipe-gesture-recognizer) (ONNX Runtime & ONNX Runtime Web).

Live Browser App (GitHub Pages): **https://lavenai.github.io/Hand-gesture-blah-blah/**

## CRISP-ML Pipeline Mapping (NUOL AI Project Design)

1. **Phase 1 — Problem & Goal Definition**: Address background/signer overfitting in RGB-based Lao Sign Language recognition by extracting background-invariant 21 3D hand landmarks + 128-dim MediaPipe pose embeddings (`192-d` canonical features) and deploying lightweight client-side ONNX models.
2. **Phase 2 — Data Understanding & Collection**:
   - **Browser Webcam Collector** (`docs/` → **Collect LSL** tab): Record single frames or 30-frame bursts per Lao sign (`config/lsl_classes.json` + custom signs), track signer IDs (`signer_01`, `signer_02`, …), sanity-check live with in-browser cosine k-NN, and export clean JSON.
   - **Image Folder Extractor** (`ml/collect_from_images.py`): Extract 192-d features from labeled photo folders (`--images-dir <dir>`), or generate a seed verification dataset (`make seed-data`).
3. **Phase 3 — Data Preparation (`src/features.py`, `ml/prepare_data.py`)**:
   - Validate finite 192-d features (`128-d` embedding + `63-d` wrist-centered unit-span 3D world landmarks + `1-d` handedness).
   - Leak-free Stratified (or `--group-by-signer`) train/test split; offline 3D landmark augmentation (horizontal mirroring, ±12° 3D rotation, scale jitter, noise) applied strictly to training splits.
4. **Phase 4 — Modeling & Training (`ml/train_and_evaluate.py`, `ml/export_onnx.py`)**:
   - Trains and compares **4 models**: MLP Neural Network (`192 → 128 → 64 → C`), SVM (RBF), Random Forest, and k-NN (Cosine) with leak-free Stratified K-Fold CV + hold-out test evaluation.
   - Exports the trained StandardScaler + MLP model to a compact opset-13 ONNX graph (`artifacts/lsl_classifier/lsl_classifier.onnx`, verified against scikit-learn to `< 1e-4` parity).
5. **Phase 5 — Model Evaluation (`reports/`)**:
   - Outputs `reports/metrics_summary.json`, `reports/model_comparison.png`, `reports/confusion_matrix.png`, and `reports/training_curves.png` (Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix, and ONNX inference latency).
6. **Phase 6 — Deployment (`docs/` & `run.py`)**:
   - `make export-web` copies `lsl_classifier.onnx` + `metadata.json` into `docs/models/`, where the GitHub Pages browser app automatically detects and runs it client-side alongside **Collect LSL**, **Learn Signs**, **Arcade Games**, and **Sandbox**.

## Quick Commands

```bash
make setup       # clone base MediaPipe ONNX weights + install Python deps
make seed-data   # create seed dataset in data/raw/seed_dataset.json (if no real LSL JSON yet)
make crisp-ml    # run prepare -> train/evaluate/charts -> export-web (docs/models/)
make test        # run full pytest verification suite
make run         # run Python CLI inference on bundled test images
make web         # serve browser app locally on http://localhost:8000
```

### Training on Your Real Collected Lao Sign Language Data

1. Open **https://lavenai.github.io/Hand-gesture-blah-blah/** → **Collect LSL** tab.
2. Start Camera, enter your Signer ID (e.g., `signer_01`), select a Lao sign (or add new ones), and click **Record Burst (30)** for each sign.
3. Click **Export JSON** and save the file(s) into `data/raw/` (any `*.json` other than `seed_dataset.json` automatically supersedes the seed demo).
4. Run `make crisp-ml` to train all 4 models, regenerate `reports/*.png` charts, export `lsl_classifier.onnx`, and deploy it to `docs/models/`.
