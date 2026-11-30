#!/usr/bin/env python
# coding=utf-8
"""
@Description   对 UNSW-NB15 原始训练集和测试集进行数据校验与规范化清洗，基于 42 维预测特征实施分层分组划分，生成训练集、验证集和官方测试集 CSV，并保存数据划分清单、类别统计及预处理元数据。
@Author        lazypanda666
@Date          2026-11-29 20:20:11
"""


from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_SOURCE = RAW_DIR / "UNSW_NB15_training-set.csv"
TEST_SOURCE = RAW_DIR / "UNSW_NB15_testing-set.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
SEED = 2026
N_SPLITS = 5
TARGET_COLUMNS = ["attack_cat", "label"]
EXCLUDED_COLUMNS = ["id", *TARGET_COLUMNS]


def read_and_clean(path: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    frame = pd.read_csv(path, low_memory=False)
    if frame.columns.duplicated().any():
        raise ValueError(f"Duplicate column names in {path.name}")
    if frame.isna().any().any():
        missing = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Unexpected missing values in {path.name}: {missing}")
    required = {"id", "attack_cat", "label", "proto", "service", "state"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Required columns missing in {path.name}: {sorted(required - set(frame.columns))}")

    # Canonicalize labels and a categorical sentinel without interpreting it as NA.
    frame["attack_cat"] = frame["attack_cat"].astype(str).str.strip()
    frame["attack_cat"] = frame["attack_cat"].replace({"Backdoor": "Backdoors"})
    frame["service"] = frame["service"].astype(str).str.strip().replace({"-": "unknown"})
    for column in ("proto", "state"):
        frame[column] = frame[column].astype(str).str.strip()

    if frame["attack_cat"].eq("").any():
        raise ValueError(f"Empty attack_cat value in {path.name}")
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected values in binary label column in {path.name}")

    features = [column for column in frame.columns if column not in EXCLUDED_COLUMNS]
    if len(features) != 42:
        raise ValueError(f"Expected 42 predictor columns in {path.name}, found {len(features)}")

    numeric = frame[features].select_dtypes(include=[np.number])
    if len(numeric.columns) != 39:
        raise ValueError(f"Expected 39 numeric predictor columns in {path.name}, found {len(numeric.columns)}")
    if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Non-finite numeric value in {path.name}")
    if (numeric.to_numpy(dtype=np.float64) < 0).any():
        raise ValueError(f"Negative numeric predictor value in {path.name}")

    categorical = [column for column in features if column not in numeric.columns]
    if set(categorical) != {"proto", "service", "state"}:
        raise ValueError(f"Unexpected non-numeric predictors in {path.name}: {categorical}")

    # Keep only model-neutral predictors and both targets. Retain source-row order.
    cleaned = frame[features + TARGET_COLUMNS].copy()
    return cleaned, features, categorical


def group_stratified_folds(
    y: pd.Series, group_codes: np.ndarray, n_splits: int, seed: int
) -> tuple[np.ndarray, list[str]]:
    """Greedy stratified group folds, supporting groups with mixed labels."""
    classes = sorted(y.astype(str).unique().tolist())
    class_codes = pd.Categorical(y.astype(str), categories=classes).codes
    if (class_codes < 0).any():
        raise ValueError("Unable to encode all attack_cat values")

    group_count = int(group_codes.max()) + 1
    group_class_counts = np.zeros((group_count, len(classes)), dtype=np.int64)
    np.add.at(group_class_counts, (group_codes, class_codes), 1)
    class_totals = group_class_counts.sum(axis=0).astype(np.float64)
    if (class_totals == 0).any():
        raise ValueError("A class has no rows in the official training file")

    rng = np.random.default_rng(seed)
    order = rng.permutation(group_count)
    # Place groups carrying the largest fraction of any class first.
    priority = (group_class_counts / class_totals).max(axis=1)
    order = order[np.argsort(-priority[order], kind="stable")]

    fold_class_counts = np.zeros((n_splits, len(classes)), dtype=np.float64)
    fold_sizes = np.zeros(n_splits, dtype=np.float64)
    assignments = np.full(group_count, -1, dtype=np.int16)

    for group_id in order:
        counts = group_class_counts[group_id]
        size = float(counts.sum())
        best_fold = None
        best_score = float("inf")
        for fold in range(n_splits):
            fold_class_counts[fold] += counts
            fold_sizes[fold] += size
            class_balance = np.std(fold_class_counts / class_totals, axis=0).mean()
            size_balance = np.std(fold_sizes / float(len(y)))
            score = class_balance + size_balance
            fold_class_counts[fold] -= counts
            fold_sizes[fold] -= size
            if score < best_score:
                best_score = score
                best_fold = fold
        assert best_fold is not None
        assignments[group_id] = best_fold
        fold_class_counts[best_fold] += counts
        fold_sizes[best_fold] += size

    if (assignments < 0).any():
        raise RuntimeError("Some feature groups were not assigned to a fold")
    return assignments, classes


def class_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {str(key): int(value) for key, value in frame["attack_cat"].value_counts().sort_index().items()}


def main() -> None:
    train, feature_columns, categorical_columns = read_and_clean(TRAIN_SOURCE)
    test, test_features, test_categorical = read_and_clean(TEST_SOURCE)
    if feature_columns != test_features or categorical_columns != test_categorical:
        raise ValueError("Official train/test predictor schemas do not match")

    # Group on predictors only, never on id or either target.
    train_hash = pd.util.hash_pandas_object(train[feature_columns], index=False).astype("uint64")
    test_hash = pd.util.hash_pandas_object(test[feature_columns], index=False).astype("uint64")
    group_codes, unique_hashes = pd.factorize(train_hash, sort=False)
    folds, classes = group_stratified_folds(train["attack_cat"], group_codes, N_SPLITS, SEED)
    val_mask = folds[group_codes] == 0
    train_fit = train.loc[~val_mask].reset_index(drop=True)
    validation = train.loc[val_mask].reset_index(drop=True)

    if set(train_hash.loc[~val_mask].tolist()).intersection(set(train_hash.loc[val_mask].tolist())):
        raise RuntimeError("Identical predictor rows crossed the train/validation split")

    test_hash_set = set(test_hash.tolist())
    train_hash_set = set(train_hash.tolist())
    test_rows_overlapping_train = int(test_hash.isin(train_hash_set).sum())
    test_unique_groups_overlapping_train = int(len(test_hash_set.intersection(train_hash_set)))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train": OUTPUT_DIR / "train_preprocessed.csv",
        "validation": OUTPUT_DIR / "validation_preprocessed.csv",
        "test": OUTPUT_DIR / "test_preprocessed.csv",
    }
    train_fit.to_csv(outputs["train"], index=False, encoding="utf-8-sig")
    validation.to_csv(outputs["validation"], index=False, encoding="utf-8-sig")
    test.to_csv(outputs["test"], index=False, encoding="utf-8-sig")

    # A non-model manifest preserves traceability without putting `id` in X.
    train_source_rows = np.arange(2, len(train) + 2, dtype=np.int64)
    manifest = pd.DataFrame(
        {
            "source_file": "UNSW_NB15_training-set.csv",
            "source_row_number": train_source_rows,
            "split": np.where(val_mask, "validation", "train"),
        }
    )
    test_manifest = pd.DataFrame(
        {
            "source_file": "UNSW_NB15_testing-set.csv",
            "source_row_number": np.arange(2, len(test) + 2, dtype=np.int64),
            "split": "official_test",
        }
    )
    pd.concat([manifest, test_manifest], ignore_index=True).to_csv(
        OUTPUT_DIR / "split_manifest.csv", index=False, encoding="utf-8-sig"
    )

    metadata = {
        "task": "model-agnostic UNSW-NB15 data cleaning and official-train 80:20 split",
        "source_files": {"train": str(TRAIN_SOURCE), "official_test": str(TEST_SOURCE)},
        "seed": SEED,
        "split_method": "5-fold greedy stratified group split; fold 0 is validation",
        "group_key": "64-bit pandas row hash of all 42 predictors after fixed string normalization; excludes id and targets",
        "preprocessing": [
            "validated matching schemas, 42 predictors, 39 numeric predictors, 3 categorical predictors",
            "validated no missing, non-finite, or negative numeric predictor values",
            "removed id from model-ready CSVs",
            "canonicalized attack_cat Backdoor to Backdoors",
            "mapped service '-' to unknown",
            "preserved raw numeric values and raw categorical string values",
            "preserved all rows; no deduplication, scaling, log transforms, clipping, or one-hot encoding",
            "kept attack_cat and label as separate target columns",
        ],
        "predictor_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "target_columns": TARGET_COLUMNS,
        "attack_cat_to_index_reference_only": {name: index for index, name in enumerate(classes)},
        "row_counts": {
            "official_training_source": int(len(train)),
            "train": int(len(train_fit)),
            "validation": int(len(validation)),
            "official_test": int(len(test)),
        },
        "class_counts": {
            "train": class_counts(train_fit),
            "validation": class_counts(validation),
            "official_test": class_counts(test),
        },
        "unique_predictor_groups": {
            "official_training": int(len(unique_hashes)),
            "train": int(train_hash.loc[~val_mask].nunique()),
            "validation": int(train_hash.loc[val_mask].nunique()),
            "train_validation_intersection": 0,
            "official_test_groups_matching_official_training": test_unique_groups_overlapping_train,
            "official_test_rows_matching_official_training": test_rows_overlapping_train,
        },
        "output_files": {key: str(value) for key, value in outputs.items()},
    }
    (OUTPUT_DIR / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(metadata["row_counts"], ensure_ascii=False))
    print(json.dumps(metadata["class_counts"], ensure_ascii=False))
    print(json.dumps(metadata["unique_predictor_groups"], ensure_ascii=False))
    print("OUTPUT_DIR=" + str(OUTPUT_DIR))


if __name__ == "__main__":
    main()
