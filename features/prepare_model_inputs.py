#!/usr/bin/env python
# coding=utf-8
"""
@Description   构建 BDS 与 HGB-ExtraTrees 模型所需的标准化输入数据，通过训练集拟合类别编码词表和稳健缩放参数，生成 60 维分类器输入矩阵及采样模块所需的统计特征与时序特征矩阵，并支持基于完整官方训练集重新拟合预处理参数。
@Author        lazypanda666
@Date          2026-11-29 20:20:11
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
ROOT = DATA_ROOT / "processed"
OUT = DATA_ROOT / "model_inputs"
OFFICIAL_TEST_CSV = ROOT / "test_preprocessed.csv"
SPLITS = {
    "train": ROOT / "train_preprocessed.csv",
    "validation": ROOT / "validation_preprocessed.csv",
    "official_test": OFFICIAL_TEST_CSV,
}
TARGETS = ["attack_cat", "label"]
CATEGORICAL_COLUMNS = ["proto", "service", "state"]
SEQUENCE_COLUMNS = ["stcpb", "dtcpb"]
BINARY_COLUMNS = ["is_sm_ips_ports", "stcpb_present", "dtcpb_present"]
TIME_COLUMNS = [
    "dur",
    "rate",
    "sload",
    "dload",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "tcprtt",
    "synack",
    "ackdat",
]
LOG1P_COLUMNS = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "response_body_len",
    "trans_depth",
    "ct_flw_http_mthd",
]
CATEGORY_THRESHOLD = 0.005
CLIP_LIMIT = 8.0


def load_splits() -> dict[str, pd.DataFrame]:
    frames = {name: pd.read_csv(path, low_memory=False) for name, path in SPLITS.items()}
    columns = frames["train"].columns.tolist()
    for name, frame in frames.items():
        if frame.columns.tolist() != columns:
            raise ValueError(f"Column mismatch in {name}")
        if frame.isna().any().any():
            raise ValueError(f"Unexpected missing values in {name}")
        if any(column not in frame.columns for column in TARGETS + CATEGORICAL_COLUMNS + SEQUENCE_COLUMNS):
            raise ValueError(f"Required columns missing in {name}")
    return frames


def fit_category_vocab(train: pd.DataFrame) -> tuple[dict[str, list[str]], dict[str, dict[str, int]]]:
    vocabularies: dict[str, list[str]] = {}
    rare_counts: dict[str, dict[str, int]] = {}
    for column in CATEGORICAL_COLUMNS:
        frequencies = train[column].astype(str).value_counts(normalize=True)
        keep = set(frequencies[frequencies >= CATEGORY_THRESHOLD].index.astype(str))
        # Preserve the semantically explicit service sentinel as its own value.
        if column == "service" and "unknown" in frequencies.index:
            keep.add("unknown")
        rare_counts[column] = {
            str(category): int((train[column].astype(str) == str(category)).sum())
            for category in frequencies.index.astype(str)
            if str(category) not in keep
        }
        vocabularies[column] = sorted(keep) + ["OTHER"]
    return vocabularies, rare_counts


def encode_categories(
    frame: pd.DataFrame, vocabularies: dict[str, list[str]]
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    columns: list[np.ndarray] = []
    names: list[str] = []
    other_counts: dict[str, int] = {}
    for column in CATEGORICAL_COLUMNS:
        vocabulary = vocabularies[column]
        other_index = vocabulary.index("OTHER")
        category_index = {category: index for index, category in enumerate(vocabulary)}
        values = frame[column].astype(str).to_numpy()
        indices = np.fromiter(
            (category_index.get(value, other_index) for value in values),
            dtype=np.int32,
            count=len(values),
        )
        encoded = np.zeros((len(frame), len(vocabulary)), dtype=np.float32)
        encoded[np.arange(len(frame)), indices] = 1.0
        columns.append(encoded)
        names.extend([f"{column}={category}" for category in vocabulary])
        other_counts[column] = int(np.count_nonzero(indices == other_index))
    return np.concatenate(columns, axis=1), names, other_counts


def fit_robust_scaler(train: pd.DataFrame, continuous_columns: list[str]) -> dict[str, dict[str, float | str]]:
    parameters: dict[str, dict[str, float | str]] = {}
    for column in continuous_columns:
        values = train[column].to_numpy(dtype=np.float64)
        if column in LOG1P_COLUMNS:
            if (values < 0).any():
                raise ValueError(f"log1p requested for negative feature {column}")
            values = np.log1p(values)
        median = float(np.median(values))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = float((q75 - q25) / 1.349)
        method = "IQR/1.349"
        if not np.isfinite(scale) or scale <= 0:
            scale = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            method = "standard_deviation_fallback"
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
            method = "unit_fallback_for_constant_feature"
        parameters[column] = {"median": median, "scale": scale, "scale_method": method}
    return parameters


def encode_frame(
    frame: pd.DataFrame,
    continuous_columns: list[str],
    scaler: dict[str, dict[str, float | str]],
    vocabularies: dict[str, list[str]],
    classes: list[str],
) -> dict[str, np.ndarray | dict[str, int]]:
    x_gaussian = np.empty((len(frame), len(continuous_columns)), dtype=np.float32)
    for index, column in enumerate(continuous_columns):
        values = frame[column].to_numpy(dtype=np.float64)
        if column in LOG1P_COLUMNS:
            values = np.log1p(values)
        params = scaler[column]
        values = (values - float(params["median"])) / float(params["scale"])
        x_gaussian[:, index] = np.clip(values, -CLIP_LIMIT, CLIP_LIMIT).astype(np.float32)

    # Binary availability flags preserve the presence information in TCP sequence fields,
    # while avoiding treating random sequence numbers as ordered continuous measurements.
    x_binary_flags = np.column_stack(
        [
            frame["is_sm_ips_ports"].to_numpy(dtype=np.float32),
            (frame["stcpb"].to_numpy() != 0).astype(np.float32),
            (frame["dtcpb"].to_numpy() != 0).astype(np.float32),
        ]
    )
    x_categories, _, other_counts = encode_categories(frame, vocabularies)
    x_bernoulli = np.concatenate([x_binary_flags, x_categories], axis=1).astype(np.float32)
    x_combined = np.concatenate([x_gaussian, x_bernoulli], axis=1).astype(np.float32)

    attack_map = {category: index for index, category in enumerate(classes)}
    y_attack = frame["attack_cat"].astype(str).map(attack_map).to_numpy(dtype=np.int16)
    if (y_attack < 0).any():
        raise ValueError("Found a target class absent from the training split")
    y_binary = frame["label"].to_numpy(dtype=np.int8)

    return {
        "X_gaussian": x_gaussian,
        "X_bernoulli": x_bernoulli,
        "X_combined": x_combined,
        "y_attack": y_attack,
        "y_binary": y_binary,
        "attack_cat_text": frame["attack_cat"].astype(str).to_numpy(dtype=str),
        "other_counts": other_counts,
    }


def build_final_refit() -> tuple[dict[str, np.ndarray | dict[str, int]], dict[str, np.ndarray | dict[str, int]], dict]:
    """Refit preprocessing on all official training rows for the locked model."""
    train = pd.read_csv(ROOT / "train_preprocessed.csv", low_memory=False)
    validation = pd.read_csv(ROOT / "validation_preprocessed.csv", low_memory=False)
    test = pd.read_csv(OFFICIAL_TEST_CSV, low_memory=False)
    full_train = pd.concat([train, validation], ignore_index=True)
    classes = sorted(full_train["attack_cat"].astype(str).unique().tolist())
    numeric_columns = [
        column
        for column in full_train.select_dtypes(include=[np.number]).columns.tolist()
        if column not in TARGETS
    ]
    continuous_columns = [
        column
        for column in numeric_columns
        if column not in SEQUENCE_COLUMNS + ["is_sm_ips_ports"]
    ]
    # Keep the feature schema selected using the train split fixed during tuning.
    # Numeric statistics are refit on all official training rows after selection.
    search_metadata_path = OUT / "model_input_metadata.json"
    if not search_metadata_path.is_file():
        raise FileNotFoundError(search_metadata_path)
    search_metadata = json.loads(search_metadata_path.read_text(encoding="utf-8"))
    vocabularies = search_metadata["feature_decisions"]["categorical_vocabulary"]
    _, rare_category_counts = fit_category_vocab(full_train)
    scaler = fit_robust_scaler(full_train, continuous_columns)
    train_inputs = encode_frame(full_train, continuous_columns, scaler, vocabularies, classes)
    test_inputs = encode_frame(test, continuous_columns, scaler, vocabularies, classes)
    if train_inputs["X_combined"].shape[1] != 60 or test_inputs["X_combined"].shape[1] != 60:
        raise ValueError("Final-refit input dimension differs from 60")

    train_x = np.concatenate([train_inputs["X_gaussian"], train_inputs["X_bernoulli"]], axis=1)
    test_x = np.concatenate([test_inputs["X_gaussian"], test_inputs["X_bernoulli"]], axis=1)
    if not np.isfinite(train_x).all() or not np.isfinite(test_x).all():
        raise ValueError("Non-finite value in final-refit input")

    OUT.mkdir(parents=True, exist_ok=True)
    train_path = OUT / "final_refit_official_train.npz"
    test_path = OUT / "final_refit_official_test.npz"
    np.savez_compressed(
        train_path,
        X_gaussian=train_inputs["X_gaussian"],
        X_bernoulli=train_inputs["X_bernoulli"],
        X_combined=train_inputs["X_combined"],
        y_attack=train_inputs["y_attack"],
        y_binary=train_inputs["y_binary"],
        attack_cat_text=train_inputs["attack_cat_text"],
    )
    np.savez_compressed(
        test_path,
        X_gaussian=test_inputs["X_gaussian"],
        X_bernoulli=test_inputs["X_bernoulli"],
        X_combined=test_inputs["X_combined"],
        y_attack=test_inputs["y_attack"],
        y_binary=test_inputs["y_binary"],
        attack_cat_text=test_inputs["attack_cat_text"],
    )
    metadata = {
        "fit_data": "numeric scaler: all official training rows; fixed categorical vocabulary: train split only; official test excluded",
        "train_rows": len(full_train),
        "test_rows": len(test),
        "output_files": {"train": str(train_path), "official_test": str(test_path)},
        "target_mapping": {category: index for index, category in enumerate(classes)},
        "categorical_vocabulary": vocabularies,
        "rare_training_category_counts": rare_category_counts,
        "gaussian_features": continuous_columns,
        "scaler_parameters": scaler,
        "clip_limit": CLIP_LIMIT,
        "log1p": LOG1P_COLUMNS,
    }
    meta_path = OUT / "final_refit_metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return train_inputs, test_inputs, metadata


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--final-refit", action="store_true", help="Refit preprocessing on all official training rows")
    args = parser.parse_args()
    if args.final_refit:
        _, _, metadata = build_final_refit()
        print(json.dumps(metadata["output_files"], ensure_ascii=False))
        return

    OUT.mkdir(parents=True, exist_ok=True)
    frames = load_splits()
    train = frames["train"]
    target_classes = sorted(train["attack_cat"].astype(str).unique().tolist())

    all_numeric_columns = [
        column
        for column in train.select_dtypes(include=[np.number]).columns.tolist()
        if column not in TARGETS
    ]
    continuous_columns = [
        column
        for column in all_numeric_columns
        if column not in SEQUENCE_COLUMNS + ["is_sm_ips_ports"]
    ]
    if len(continuous_columns) != 36:
        raise ValueError(f"Expected 36 continuous/count features after sequence handling, got {len(continuous_columns)}")
    if not set(LOG1P_COLUMNS).issubset(continuous_columns):
        raise ValueError("A log1p feature is absent from continuous inputs")
    if not set(TIME_COLUMNS).issubset(continuous_columns):
        raise ValueError("A temporal feature is absent from continuous inputs")

    vocabularies, rare_category_counts = fit_category_vocab(train)
    scaler = fit_robust_scaler(train, continuous_columns)
    arrays: dict[str, dict[str, np.ndarray | dict[str, int]]] = {
        name: encode_frame(frame, continuous_columns, scaler, vocabularies, target_classes)
        for name, frame in frames.items()
    }

    continuous_index = {column: index for index, column in enumerate(continuous_columns)}
    temporal_indices = [continuous_index[column] for column in TIME_COLUMNS]
    statistical_continuous_columns = [column for column in continuous_columns if column not in TIME_COLUMNS]
    statistical_indices = [continuous_index[column] for column in statistical_continuous_columns]
    binary_feature_names = ["is_sm_ips_ports", "stcpb_present", "dtcpb_present"]
    onehot_feature_names = [
        f"{column}={category}"
        for column in CATEGORICAL_COLUMNS
        for category in vocabularies[column]
    ]
    bernoulli_feature_names = binary_feature_names + onehot_feature_names
    combined_feature_names = continuous_columns + bernoulli_feature_names
    if len(combined_feature_names) != 60:
        raise ValueError(f"Expected 60 encoded dimensions, got {len(combined_feature_names)}")

    output_files: dict[str, str] = {}
    for name, item in arrays.items():
        arrays_to_save: dict[str, np.ndarray] = {
            "X_gaussian": item["X_gaussian"],
            "X_bernoulli": item["X_bernoulli"],
            "X_combined": item["X_combined"],
            "y_attack": item["y_attack"],
            "y_binary": item["y_binary"],
            "attack_cat_text": item["attack_cat_text"],
        }
        # The sampling module only scores or samples training records.
        if name == "train":
            x_gaussian = item["X_gaussian"]
            x_bernoulli = item["X_bernoulli"]
            arrays_to_save["X_sampler_statistical"] = np.concatenate(
                [x_gaussian[:, statistical_indices], x_bernoulli], axis=1
            ).astype(np.float32)
            arrays_to_save["X_sampler_temporal"] = x_gaussian[:, temporal_indices].astype(np.float32)
        path = OUT / f"{name}_model_inputs.npz"
        np.savez_compressed(path, **arrays_to_save)
        output_files[name] = str(path)

    # Confirm finite matrices and matching row counts before publishing metadata.
    shapes = {}
    for name, item in arrays.items():
        for key in ("X_gaussian", "X_bernoulli", "X_combined"):
            if not np.isfinite(item[key]).all():
                raise ValueError(f"Non-finite values in {name}/{key}")
        shapes[name] = {
            "rows": int(len(item["y_attack"])),
            "X_gaussian": list(item["X_gaussian"].shape),
            "X_bernoulli": list(item["X_bernoulli"].shape),
            "X_combined": list(item["X_combined"].shape),
            "OTHER_mapped": item["other_counts"],
        }

    metadata = {
        "purpose": "separate model-input adapter; source model-neutral CSVs remain unchanged",
        "fit_data": "train_preprocessed.csv only",
        "output_files": output_files,
        "rows_and_shapes": shapes,
        "target_mapping": {category: index for index, category in enumerate(target_classes)},
        "binary_target": "label is exported separately and is never included in X",
        "gaussian_features": continuous_columns,
        "bernoulli_features": bernoulli_feature_names,
        "combined_feature_order": combined_feature_names,
        "sampler_statistical_features": statistical_continuous_columns + bernoulli_feature_names,
        "sampler_temporal_features": TIME_COLUMNS,
        "feature_decisions": {
            "log1p": LOG1P_COLUMNS,
            "robust_scale": "median and IQR/1.349 fitted on train; std fallback, then unit fallback for constant columns",
            "clip": [-CLIP_LIMIT, CLIP_LIMIT],
            "sequence_numbers": "raw stcpb/dtcpb omitted from model input; represented by binary nonzero flags",
            "categorical_threshold": CATEGORY_THRESHOLD,
            "categorical_vocabulary": vocabularies,
            "rare_training_category_counts": rare_category_counts,
            "binary_flags": binary_feature_names,
        },
        "scaler_parameters": scaler,
        "classes": target_classes,
        "note": "Validation and official test use the frozen train-fitted encoder/scaler; they are not sampled.",
    }
    (OUT / "model_input_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"rows_and_shapes": shapes, "output_files": output_files}, ensure_ascii=False))


if __name__ == "__main__":
    main()
