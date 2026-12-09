#!/usr/bin/env python3
"""CRISP-ML Phases 4 & 5: Multi-Model Training, Cross-Validation, Evaluation, Charts, and ONNX Export.

Trains and benchmarks 4 classifiers on the prepared 192-d hand landmark + embedding features:
  1. MLP Neural Network (192 -> 128 -> 64 -> C, ReLU, Adam)  [exported to ONNX for Web & Python]
  2. Support Vector Machine (RBF Kernel)
  3. Random Forest (200 Trees)
  4. k-Nearest Neighbors (Cosine Distance)

Outputs:
  - artifacts/lsl_classifier/lsl_classifier.onnx  (validated opset-13 ONNX model)
  - artifacts/lsl_classifier/metadata.json        (labels, display names, metrics)
  - reports/metrics_summary.json                  (structured CV & test tables)
  - reports/model_comparison.png                  (publication-ready comparison bar chart)
  - reports/confusion_matrix.png                  (MLP hold-out test confusion matrix)
  - reports/training_curves.png                   (MLP training loss curve)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.export_onnx import export_mlp_to_onnx
from src.features import FEATURE_DIM, augment_sample_features


def build_candidate_models(seed: int = 42) -> dict[str, Pipeline]:
    return {
        "MLP Neural Net": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        solver="adam",
                        alpha=1e-3,
                        batch_size="auto",
                        learning_rate_init=1e-3,
                        max_iter=350,
                        n_iter_no_change=25,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=5.0, gamma="scale", random_state=seed),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
                )
            ]
        ),
        "k-NN (Cosine)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
                ),
            ]
        ),
    }


def _augment_fold(
    X_fold: np.ndarray,
    E_fold: np.ndarray,
    W_fold: np.ndarray,
    H_fold: np.ndarray,
    y_fold: np.ndarray,
    augment_factor: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if augment_factor <= 0:
        return X_fold, y_fold
    n = len(y_fold)
    aug_x = np.zeros((n * augment_factor, FEATURE_DIM), dtype=np.float32)
    aug_y = np.zeros((n * augment_factor,), dtype=np.int64)
    ptr = 0
    for i in range(n):
        for k in range(augment_factor):
            aug_x[ptr] = augment_sample_features(
                E_fold[i], W_fold[i], float(H_fold[i]), rng, mirror=(k % 2 == 1)
            )
            aug_y[ptr] = y_fold[i]
            ptr += 1
    return np.concatenate([X_fold, aug_x], axis=0), np.concatenate([y_fold, aug_y], axis=0)


def run_cv_leak_free(
    model_name: str,
    X_raw: np.ndarray,
    E_raw: np.ndarray,
    W_raw: np.ndarray,
    H_raw: np.ndarray,
    y_raw: np.ndarray,
    *,
    n_splits: int = 5,
    augment_factor: int = 2,
    seed: int = 42,
) -> dict:
    min_class_count = int(np.min(np.bincount(y_raw)))
    actual_splits = max(2, min(n_splits, min_class_count))
    skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed + 101)

    accs = []
    f1s = []
    for fold_idx, (tr, va) in enumerate(skf.split(X_raw, y_raw)):
        X_tr, y_tr = _augment_fold(
            X_raw[tr], E_raw[tr], W_raw[tr], H_raw[tr], y_raw[tr], augment_factor, rng
        )
        model = build_candidate_models(seed + fold_idx)[model_name]
        model.fit(X_tr, y_tr)
        preds = model.predict(X_raw[va])
        accs.append(float(accuracy_score(y_raw[va], preds)))
        f1s.append(float(f1_score(y_raw[va], preds, average="macro", zero_division=0)))

    return {
        "folds": actual_splits,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
    }


def _benchmark_latency_ms(predict_fn, X_sample: np.ndarray, repeats: int = 80) -> float:
    x1 = X_sample[:1]
    for _ in range(5):
        predict_fn(x1)
    t0 = time.perf_counter()
    for _ in range(repeats):
        predict_fn(x1)
    return ((time.perf_counter() - t0) * 1000.0) / repeats


def _save_model_comparison_chart(results: dict[str, dict], out_path: Path) -> None:
    names = list(results.keys())
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#0f766e", "#0284c7", "#d97706", "#4f46e5"]

    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10.4, 4.9), dpi=200)
    for idx, (m_key, m_label, color) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [results[n]["test"][m_key] * 100.0 for n in names]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=m_label, color=color, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.2,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color="#1f2937",
            )

    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("CRISP-ML Model Comparison on Hold-Out Test Set", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_confusion_matrix_chart(
    cm: np.ndarray, display_names: list[str], out_path: Path, title: str
) -> None:
    n = len(display_names)
    fig_size = max(5.5, min(11.0, 0.75 * n + 2.5))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88), dpi=200)

    im = ax.imshow(cm, interpolation="nearest", cmap="YlGnBu")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Samples", fontsize=9)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(display_names, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(display_names, fontsize=8.5)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Label", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "#111827",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_training_curve_chart(loss_curve: list[float], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
    epochs = np.arange(1, len(loss_curve) + 1)
    ax.plot(epochs, loss_curve, color="#0f766e", linewidth=2.2, label="Training Cross-Entropy Loss")
    ax.fill_between(epochs, loss_curve, color="#0f766e", alpha=0.08)
    ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
    ax.set_title("MLP Neural Network Training Convergence Curve", fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def train_and_evaluate(
    processed_dir: Path,
    artifacts_dir: Path,
    reports_dir: Path,
    *,
    cv_folds: int = 5,
    cv_augment_factor: int = 2,
    seed: int = 42,
) -> dict:
    npz_path = processed_dir / "dataset.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Prepared dataset not found at {npz_path}. Run `python3 -m ml.prepare_data` first."
        )

    ds = np.load(npz_path, allow_pickle=False)
    X_train_raw = ds["X_train_raw"]
    E_train_raw = ds["E_train_raw"]
    W_train_raw = ds["W_train_raw"]
    H_train_raw = ds["H_train_raw"]
    y_train_raw = ds["y_train_raw"]
    X_train_aug = ds["X_train_aug"]
    y_train_aug = ds["y_train_aug"]
    X_test = ds["X_test"]
    y_test = ds["y_test"]
    labels = [str(x) for x in ds["labels"].tolist()]
    display_names = [str(x) for x in ds["display_names"].tolist()]

    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    candidates = build_candidate_models(seed=seed)
    all_results: dict[str, dict] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        cv_stats = run_cv_leak_free(
            name,
            X_train_raw,
            E_train_raw,
            W_train_raw,
            H_train_raw,
            y_train_raw,
            n_splits=cv_folds,
            augment_factor=cv_augment_factor,
            seed=seed,
        )

        t_fit = time.perf_counter()
        pipe.fit(X_train_aug, y_train_aug)
        train_sec = time.perf_counter() - t_fit

        preds = pipe.predict(X_test)
        cm = confusion_matrix(y_test, preds, labels=list(range(len(labels))))
        per_class = classification_report(
            y_test,
            preds,
            labels=list(range(len(labels))),
            target_names=labels,
            output_dict=True,
            zero_division=0,
        )
        latency_ms = _benchmark_latency_ms(pipe.predict_proba, X_test)

        all_results[name] = {
            "cv": cv_stats,
            "train_seconds": round(train_sec, 4),
            "test": {
                "accuracy": float(accuracy_score(y_test, preds)),
                "precision_macro": float(precision_score(y_test, preds, average="macro", zero_division=0)),
                "recall_macro": float(recall_score(y_test, preds, average="macro", zero_division=0)),
                "f1_macro": float(f1_score(y_test, preds, average="macro", zero_division=0)),
                "avg_latency_ms": round(latency_ms, 4),
                "confusion_matrix": cm.tolist(),
                "per_class": {
                    lbl: {
                        "precision": round(float(per_class[lbl]["precision"]), 4),
                        "recall": round(float(per_class[lbl]["recall"]), 4),
                        "f1": round(float(per_class[lbl]["f1-score"]), 4),
                        "support": int(per_class[lbl]["support"]),
                    }
                    for lbl in labels
                },
            },
        }
        trained_pipelines[name] = pipe

    # Export MLP Neural Net to ONNX for cross-platform deployment (Browser Web + Python Desktop)
    mlp_pipe = trained_pipelines["MLP Neural Net"]
    scaler = mlp_pipe.named_steps["scaler"]
    mlp_clf = mlp_pipe.named_steps["clf"]

    onnx_path = artifacts_dir / "lsl_classifier.onnx"
    export_info = export_mlp_to_onnx(scaler, mlp_clf, onnx_path, verify_sample=X_test)

    # Benchmark true ONNX Runtime latency
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_in = sess.get_inputs()[0].name
    onnx_latency_ms = _benchmark_latency_ms(
        lambda x: sess.run(None, {onnx_in: x}), X_test.astype(np.float32), repeats=200
    )
    export_info["onnx_avg_latency_ms"] = round(onnx_latency_ms, 4)

    # Determine best model by hold-out F1-macro (tie-break by CV F1-macro)
    best_model_name = max(
        all_results.keys(),
        key=lambda n: (all_results[n]["test"]["f1_macro"], all_results[n]["cv"]["f1_macro_mean"]),
    )

    metadata = {
        "model_name": "Lao Sign Language MLP Classifier (CRISP-ML)",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_dim": FEATURE_DIM,
        "feature_layout": "128-d gesture_embedder + 63-d normalized world_landmarks + 1-d handedness",
        "labels": labels,
        "display_names": {lbl: disp for lbl, disp in zip(labels, display_names)},
        "onnx_file": "lsl_classifier.onnx",
        "metrics": {
            "test_accuracy": round(all_results["MLP Neural Net"]["test"]["accuracy"], 4),
            "test_f1_macro": round(all_results["MLP Neural Net"]["test"]["f1_macro"], 4),
            "cv_f1_macro_mean": round(all_results["MLP Neural Net"]["cv"]["f1_macro_mean"], 4),
            "onnx_avg_latency_ms": export_info["onnx_avg_latency_ms"],
        },
    }
    (artifacts_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Generate publication-ready charts for NUOL report
    _save_model_comparison_chart(all_results, reports_dir / "model_comparison.png")
    _save_confusion_matrix_chart(
        np.asarray(all_results["MLP Neural Net"]["test"]["confusion_matrix"]),
        display_names,
        reports_dir / "confusion_matrix.png",
        title="MLP Classifier — Confusion Matrix (Hold-Out Test Set)",
    )
    _save_training_curve_chart(
        [float(v) for v in mlp_clf.loss_curve_], reports_dir / "training_curves.png"
    )

    prep_summary_path = processed_dir / "summary.json"
    prep_summary = (
        json.loads(prep_summary_path.read_text(encoding="utf-8"))
        if prep_summary_path.is_file()
        else {}
    )

    full_report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": prep_summary,
        "best_model": best_model_name,
        "exported_onnx_model": "MLP Neural Net",
        "onnx_export": export_info,
        "models": all_results,
    }
    (reports_dir / "metrics_summary.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return full_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CRISP-ML Phases 4 & 5: Train, compare, evaluate, chart, and export LSL ONNX classifier."
    )
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/lsl_classifier"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-augment-factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = train_and_evaluate(
        args.processed_dir,
        args.artifacts_dir,
        args.reports_dir,
        cv_folds=args.cv_folds,
        cv_augment_factor=args.cv_augment_factor,
        seed=args.seed,
    )

    print("=" * 84)
    print(f"{'Model':<18} | {'CV Acc':>14} | {'Test Acc':>8} | {'Prec':>7} | {'Recall':>7} | {'F1':>7}")
    print("-" * 84)
    for name, r in report["models"].items():
        cv = r["cv"]
        te = r["test"]
        print(
            f"{name:<18} | "
            f"{cv['accuracy_mean']*100:5.1f}% ± {cv['accuracy_std']*100:4.1f}% | "
            f"{te['accuracy']*100:7.2f}% | "
            f"{te['precision_macro']*100:6.2f}% | "
            f"{te['recall_macro']*100:6.2f}% | "
            f"{te['f1_macro']*100:6.2f}%"
        )
    print("=" * 84)
    exp = report["onnx_export"]
    print(
        f"Exported ONNX MLP -> {exp['onnx_path']} "
        f"({exp['size_bytes'] / 1024:.1f} KB, parity diff={exp.get('max_parity_diff', 0):.2e}, "
        f"latency={exp['onnx_avg_latency_ms']:.3f} ms/sample)"
    )
    print(f"Saved evaluation charts & metrics -> {args.reports_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
