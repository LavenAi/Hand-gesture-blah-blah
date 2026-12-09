#!/usr/bin/env python3
"""CRISP-ML Phase 3: Data Preparation, Validation, Leak-Free Split, and Landmark Augmentation.

Reads all `*.json` dataset files from `--raw-dir` (exported from the Browser LSL
Data Collector or `ml/collect_from_images.py`), validates shapes & finite values,
splits cleanly into raw training and hold-out test partitions (Stratified or
Group-by-Signer when `--group-by-signer` is enabled with >= 3 signers), and builds
an augmented training matrix for model training while keeping the hold-out test
set 100% pristine and unaugmented.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from src.features import EMBEDDING_DIM, FEATURE_DIM, augment_sample_features, build_feature_vector


def load_raw_datasets(raw_dir: Path) -> tuple[list[dict], list[str]]:
    json_files = sorted(raw_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(
            f"No dataset *.json files found in {raw_dir}. "
            "Export samples from the Browser Data Collector (docs/) or run "
            "`python3 -m ml.collect_from_images --from-bundled-test`."
        )

    # If real datasets exist alongside seed_dataset.json, exclude seed_dataset.json by default
    real_files = [p for p in json_files if p.name != "seed_dataset.json"]
    selected = real_files if real_files else json_files

    valid_samples: list[dict] = []
    source_names: list[str] = []
    dropped = 0

    for jf in selected:
        data = json.loads(jf.read_text(encoding="utf-8"))
        rows = data.get("samples", data if isinstance(data, list) else [])
        source_names.append(jf.name)
        for row in rows:
            try:
                emb = np.asarray(row["embedding"], dtype=np.float32).reshape(EMBEDDING_DIM)
                wlm = np.asarray(row["world_landmarks"], dtype=np.float32).reshape(21, 3)
                handed = float(row.get("handedness_right", 1.0))
                label = str(row["label"]).strip()
            except (KeyError, ValueError, TypeError):
                dropped += 1
                continue
            if not label or not np.all(np.isfinite(emb)) or not np.all(np.isfinite(wlm)):
                dropped += 1
                continue
            valid_samples.append(
                {
                    "label": label,
                    "display_name": str(row.get("display_name") or label),
                    "signer_id": str(row.get("signer_id") or "signer_01"),
                    "handedness_right": handed,
                    "world_landmarks": wlm,
                    "embedding": emb,
                }
            )

    if len(valid_samples) < 10:
        raise ValueError(f"Too few valid samples ({len(valid_samples)}) in {raw_dir}.")
    if dropped:
        print(f"Filtered out {dropped} malformed/NaN sample(s).")
    return valid_samples, source_names


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    *,
    test_size: float = 0.2,
    augment_factor: int = 4,
    group_by_signer: bool = False,
    seed: int = 42,
) -> dict:
    samples, source_files = load_raw_datasets(raw_dir)

    labels_sorted = sorted({s["label"] for s in samples})
    if len(labels_sorted) < 2:
        raise ValueError(f"Need at least 2 distinct sign classes, found: {labels_sorted}")

    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels_sorted)}
    display_map: dict[str, str] = {}
    for s in samples:
        display_map.setdefault(s["label"], s["display_name"])

    n = len(samples)
    X_raw = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    E_raw = np.zeros((n, EMBEDDING_DIM), dtype=np.float32)
    W_raw = np.zeros((n, 21, 3), dtype=np.float32)
    H_raw = np.zeros((n,), dtype=np.float32)
    y_raw = np.zeros((n,), dtype=np.int64)
    signers = np.array([s["signer_id"] for s in samples])

    for i, s in enumerate(samples):
        E_raw[i] = s["embedding"]
        W_raw[i] = s["world_landmarks"]
        H_raw[i] = s["handedness_right"]
        X_raw[i] = build_feature_vector(s["embedding"], s["world_landmarks"], s["handedness_right"])
        y_raw[i] = label_to_idx[s["label"]]

    unique_signers = sorted(set(signers.tolist()))
    split_strategy = "stratified_shuffle"

    if group_by_signer and len(unique_signers) >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X_raw, y_raw, groups=signers))
        split_strategy = "group_by_signer"
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X_raw, y_raw))

    # Build augmented training set strictly from train_idx (zero test leakage)
    rng = np.random.default_rng(seed)
    X_train_list = [X_raw[train_idx]]
    y_train_list = [y_raw[train_idx]]

    if augment_factor > 0:
        aug_x = np.zeros((len(train_idx) * augment_factor, FEATURE_DIM), dtype=np.float32)
        aug_y = np.zeros((len(train_idx) * augment_factor,), dtype=np.int64)
        ptr = 0
        for idx in train_idx:
            for k in range(augment_factor):
                aug_x[ptr] = augment_sample_features(
                    E_raw[idx],
                    W_raw[idx],
                    float(H_raw[idx]),
                    rng,
                    mirror=(k % 2 == 1),
                )
                aug_y[ptr] = y_raw[idx]
                ptr += 1
        X_train_list.append(aug_x)
        y_train_list.append(aug_y)

    X_train_aug = np.concatenate(X_train_list, axis=0)
    y_train_aug = np.concatenate(y_train_list, axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "dataset.npz",
        X_train_raw=X_raw[train_idx],
        E_train_raw=E_raw[train_idx],
        W_train_raw=W_raw[train_idx],
        H_train_raw=H_raw[train_idx],
        y_train_raw=y_raw[train_idx],
        signers_train_raw=signers[train_idx],
        X_train_aug=X_train_aug,
        y_train_aug=y_train_aug,
        X_test=X_raw[test_idx],
        y_test=y_raw[test_idx],
        signers_test=signers[test_idx],
        labels=np.array(labels_sorted),
        display_names=np.array([display_map[lbl] for lbl in labels_sorted]),
    )

    class_counts = Counter(s["label"] for s in samples)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_files": source_files,
        "split_strategy": split_strategy,
        "feature_dim": FEATURE_DIM,
        "num_classes": len(labels_sorted),
        "labels": labels_sorted,
        "display_names": {lbl: display_map[lbl] for lbl in labels_sorted},
        "num_signers": len(unique_signers),
        "signers": unique_signers,
        "total_raw_samples": n,
        "train_raw_samples": int(len(train_idx)),
        "train_augmented_samples": int(len(y_train_aug)),
        "augment_factor": augment_factor,
        "test_samples": int(len(test_idx)),
        "class_distribution": {lbl: int(class_counts[lbl]) for lbl in labels_sorted},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CRISP-ML Phase 3: Prepare, split, and augment LSL dataset."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--augment-factor", type=int, default=4)
    parser.add_argument(
        "--group-by-signer",
        action="store_true",
        help="Hold out entire signer(s) for test split when >= 3 signers exist.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_dataset(
        args.raw_dir,
        args.out_dir,
        test_size=args.test_size,
        augment_factor=args.augment_factor,
        group_by_signer=args.group_by_signer,
        seed=args.seed,
    )
    print(
        f"Prepared {summary['total_raw_samples']} raw samples across "
        f"{summary['num_classes']} classes ({summary['split_strategy']}): "
        f"train={summary['train_raw_samples']} -> {summary['train_augmented_samples']} (augmented), "
        f"test={summary['test_samples']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
