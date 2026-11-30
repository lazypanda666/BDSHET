#!/usr/bin/env python
# coding=utf-8
"""
@Description   基于训练集和验证集执行 BDS 玻尔兹曼偏离采样，训练 HGB 与 ExtraTrees 双分类器并进行软投票集成，完成测试集性能评估、训练重叠样本敏感性分析及模型与评估结果保存。
@Author        lazypanda666
@Date          2026-11-29 20:20:12
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "sampling"))

from model_components import CLASSES, make_weights
from sampler import boltzmann_scores
from bds_sampling import percentile_by_class, weighted_sample
from model_components import make_features

CONFIG_PATH = ROOT / "configs" / "final_official_test_evaluation.json"
RUN_DIR = ROOT / "outputs" / "final_evaluation"
RESULTS = RUN_DIR / "results"
REPORTS = RUN_DIR / "reports"
CHECKPOINTS = RUN_DIR / "checkpoints"
LOG = RUN_DIR / "logs" / "final_official_test_evaluation.log"
EPS = 1e-6


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def metric_block(y_true: np.ndarray, prob: np.ndarray) -> tuple[dict, np.ndarray, list[dict]]:
    pred = prob.argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, pred, labels=np.arange(len(CLASSES)), average="macro", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "auc_macro_ovr": float(roc_auc_score(
            y_true, prob, labels=np.arange(len(CLASSES)), multi_class="ovr", average="macro"
        )),
    }
    per_class = []
    pc, rc, fc, support = precision_recall_fscore_support(
        y_true, pred, labels=np.arange(len(CLASSES)), average=None, zero_division=0
    )
    for i, name in enumerate(CLASSES):
        per_class.append({"class": name, "support": int(support[i]),
                          "precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i])})
    cm = confusion_matrix(y_true, pred, labels=np.arange(len(CLASSES)))
    return metrics, cm, per_class


def align_probabilities(model, x: np.ndarray) -> np.ndarray:
    raw = model.predict_proba(x)
    result = np.zeros((len(x), len(CLASSES)), dtype=np.float32)
    result[:, model.classes_.astype(int)] = raw
    return result


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for directory in (RESULTS, REPORTS, CHECKPOINTS, LOG.parent):
        directory.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    in_dir = ROOT / "data" / "model_inputs"
    metadata = json.loads((in_dir / "model_input_metadata.json").read_text(encoding="utf-8"))
    classes = metadata["classes"]
    if classes != CLASSES:
        raise ValueError(f"Class mapping mismatch: {classes} vs {CLASSES}")

    log("Loading official-train inputs and the user-specified official-test NPZ")
    train_npz = np.load(project_path(cfg["train_npz"]), allow_pickle=False)
    val_npz = np.load(project_path(cfg["validation_npz"]), allow_pickle=False)
    test_npz = np.load(project_path(cfg["input_test_npz"]), allow_pickle=False)
    x_base_train = np.concatenate([train_npz["X_combined"], val_npz["X_combined"]], axis=0)
    y_train = np.concatenate([train_npz["y_attack"], val_npz["y_attack"]]).astype(np.int64)
    x_base_test = test_npz["X_combined"].astype(np.float32)
    if x_base_train.shape[1] != 60 or x_base_test.shape[1] != 60:
        raise ValueError("Expected 60-dimensional processed model inputs")
    if not np.isfinite(x_base_train).all() or not np.isfinite(x_base_test).all():
        raise ValueError("Non-finite value found in processed model inputs")

    train_frame = pd.concat([
        pd.read_csv(project_path(cfg["train_preprocessed_csv"]), low_memory=False),
        pd.read_csv(project_path(cfg["validation_preprocessed_csv"]), low_memory=False),
    ], ignore_index=True)
    test_frame = pd.read_csv(project_path(cfg["test_preprocessed_csv"]), low_memory=False)
    if len(train_frame) != len(y_train) or len(test_frame) != len(x_base_test):
        raise ValueError("CSV rows and processed NPZ rows do not align")
    if train_frame.columns.tolist() != test_frame.columns.tolist():
        raise ValueError("Processed train/test CSV schemas differ")

    log("Building the fixed 81-dimensional model inputs")
    x_train, derived_names = make_features(train_frame, x_base_train, EPS)
    x_test, test_derived_names = make_features(test_frame, x_base_test, EPS)
    if derived_names != test_derived_names or x_train.shape[1] != 81 or x_test.shape[1] != 81:
        raise ValueError("Unexpected derived-feature schema")

    # Build the class-conditional sampler views from the 36-D Gaussian block.
    gaussian_names = metadata["gaussian_features"]
    stat_names = [name for name in metadata["sampler_statistical_features"] if name in gaussian_names]
    temporal_names = metadata["sampler_temporal_features"]
    if len(stat_names) != 25 or len(temporal_names) != 11:
        raise ValueError("Expected 25 statistical and 11 temporal continuous sampler features")
    gaussian_train = np.concatenate([train_npz["X_gaussian"], val_npz["X_gaussian"]], axis=0)
    stat_idx = [gaussian_names.index(name) for name in stat_names]
    temporal_idx = [gaussian_names.index(name) for name in temporal_names]

    log(f"Calculating class-conditional anomaly scores and selecting the {cfg['sampling']['budget_ratio']:.0%} Boltzmann sample")
    scores = boltzmann_scores(gaussian_train[:, stat_idx], gaussian_train[:, temporal_idx],
                              y_train, float(cfg["sampling"]["alpha"]))
    rank_energy = percentile_by_class(scores, y_train)
    selected_local, quotas, sampler_diagnostics = weighted_sample(
        y_train, rank_energy,
        {"budget_ratio": cfg["sampling"]["budget_ratio"],
         "gamma": cfg["sampling"]["gamma"],
         "boltzmann_temperature": cfg["sampling"]["temperature"],
         "boltzmann_mixture": cfg["sampling"]["mixture"]},
        int(cfg["seed"]), "rank_boltzmann",
    )
    selected_y = y_train[selected_local]
    sample_weights = make_weights(selected_y, float(cfg["class_weight"]["eta"]),
                                  float(cfg["class_weight"]["max_weight"]))
    sample_weight = sample_weights[selected_y]

    log(f"Training rows={len(y_train)}, sampled_rows={len(selected_local)}, test_rows={len(x_test)}")
    hcfg = cfg["hgb"]
    hgb = HistGradientBoostingClassifier(
        max_iter=int(hcfg["max_iter"]), learning_rate=float(hcfg["learning_rate"]),
        max_leaf_nodes=int(hcfg["max_leaf_nodes"]), min_samples_leaf=int(hcfg["min_samples_leaf"]),
        l2_regularization=float(hcfg["l2_regularization"]), early_stopping=False,
        random_state=int(cfg["seed"]), loss="log_loss",
    )
    ecfg = cfg["extra_trees"]
    extra = ExtraTreesClassifier(
        n_estimators=int(ecfg["n_estimators"]), max_features=ecfg["max_features"],
        min_samples_leaf=int(ecfg["min_samples_leaf"]), criterion=ecfg["criterion"],
        random_state=int(cfg["seed"]), n_jobs=-1,
    )
    fit_start = time.perf_counter()
    hgb.fit(x_train[selected_local], selected_y, sample_weight=sample_weight)
    hgb_seconds = time.perf_counter() - fit_start
    log(f"HGB fit completed in {hgb_seconds:.1f}s")
    fit_start = time.perf_counter()
    extra.fit(x_train[selected_local], selected_y, sample_weight=sample_weight)
    extra_seconds = time.perf_counter() - fit_start
    log(f"ExtraTrees fit completed in {extra_seconds:.1f}s")

    # The official-test labels are accessed only after both classifiers are fitted.
    log("Predicting official-test probabilities")
    hgb_prob = align_probabilities(hgb, x_test)
    extra_prob = align_probabilities(extra, x_test)
    w_hgb, w_et = map(float, cfg["voting"])
    ensemble_prob = (w_hgb * hgb_prob + w_et * extra_prob).astype(np.float32)
    y_test = test_npz["y_attack"].astype(np.int64)
    if len(y_test) != len(ensemble_prob):
        raise ValueError("Official-test labels and predictions are not aligned")
    full_metrics, full_cm, full_per_class = metric_block(y_test, ensemble_prob)
    hgb_metrics, _, _ = metric_block(y_test, hgb_prob)
    et_metrics, _, _ = metric_block(y_test, extra_prob)

    # Sensitivity set: remove test rows whose exact 42 original predictors occur
    # anywhere in the complete official training file. No test labels affect fit.
    train_raw = pd.concat([
        pd.read_csv(project_path(cfg["train_preprocessed_csv"]), low_memory=False),
        pd.read_csv(project_path(cfg["validation_preprocessed_csv"]), low_memory=False),
    ], ignore_index=True)
    predictors = [c for c in train_raw.columns if c not in {"attack_cat", "label"}]
    train_hash = pd.util.hash_pandas_object(train_raw[predictors], index=False).astype("uint64")
    test_hash = pd.util.hash_pandas_object(test_frame[predictors], index=False).astype("uint64")
    overlap_mask = test_hash.isin(set(train_hash.tolist())).to_numpy()
    if int(overlap_mask.sum()) != 8541:
        log(f"WARNING: observed overlap count {int(overlap_mask.sum())} differs from prior audit 8541")
    sensitivity_metrics, sensitivity_cm, sensitivity_per_class = metric_block(
        y_test[~overlap_mask], ensemble_prob[~overlap_mask]
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RESULTS / "final_official_test_predictions.npz",
        y_true=y_test, probabilities=ensemble_prob,
        hgb_probabilities=hgb_prob, extra_trees_probabilities=extra_prob,
        overlap_with_train_mask=overlap_mask,
    )
    pd.DataFrame(full_cm, index=CLASSES, columns=CLASSES).to_csv(
        RESULTS / "final_official_test_confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(full_per_class).to_csv(
        RESULTS / "final_official_test_per_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sensitivity_cm, index=CLASSES, columns=CLASSES).to_csv(
        RESULTS / "final_official_test_no_train_overlap_confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(sensitivity_per_class).to_csv(
        RESULTS / "final_official_test_no_train_overlap_per_class.csv", index=False, encoding="utf-8-sig")

    joblib.dump({"model": hgb, "config": cfg, "selected_train_rows": len(selected_local),
                 "classes": CLASSES, "feature_names_derived": derived_names},
                CHECKPOINTS / "final_hgb_rank_boltzmann.joblib", compress=3)
    joblib.dump({"model": extra, "config": cfg, "selected_train_rows": len(selected_local),
                 "classes": CLASSES, "feature_names_derived": derived_names},
                CHECKPOINTS / "final_extra_trees_rank_boltzmann.joblib", compress=3)
    np.savez_compressed(RESULTS / "final_boltzmann_selected_train_indices.npz",
                        selected_indices=selected_local.astype(np.int64),
                        selected_labels=selected_y.astype(np.int16))

    report = {
        "protocol": f"Final fit on all official-training rows transformed by the same frozen model-input adapter as official_test_model_inputs.npz; {float(cfg['sampling']['budget_ratio']):.0%} rank-based Boltzmann sample; official test evaluated only after model fitting",
        "official_test_input": str(project_path(cfg["input_test_npz"])),
        "official_test_csv": str(project_path(cfg["test_preprocessed_csv"])),
        "training_rows": int(len(y_train)), "sampled_training_rows": int(len(selected_local)),
        "official_test_rows": int(len(y_test)),
        "class_mapping": {name: int(i) for i, name in enumerate(CLASSES)},
        "sampling": {**cfg["sampling"], "quotas": quotas,
                     "mean_class_energy_rank": float(rank_energy.mean()),
                     "weighted_classes_diagnostics": sampler_diagnostics},
        "class_weight": cfg["class_weight"], "hgb": cfg["hgb"], "extra_trees": cfg["extra_trees"],
        "voting": cfg["voting"], "fit_seconds": {"hgb": hgb_seconds, "extra_trees": extra_seconds},
        "test_metrics": {"hgb": hgb_metrics, "extra_trees": et_metrics, "equal_soft_vote": full_metrics},
        "overlap_sensitivity": {
            "exact_42_predictor_rows_overlapping_official_training": int(overlap_mask.sum()),
            "sensitivity_sample_count": int((~overlap_mask).sum()),
            "equal_soft_vote_metrics": sensitivity_metrics,
        },
        "outputs": {
            "predictions": str(RESULTS / "final_official_test_predictions.npz"),
            "full_test_per_class": str(RESULTS / "final_official_test_per_class.csv"),
            "no_overlap_per_class": str(RESULTS / "final_official_test_no_train_overlap_per_class.csv"),
            "hgb_model": str(CHECKPOINTS / "final_hgb_rank_boltzmann.joblib"),
            "extra_trees_model": str(CHECKPOINTS / "final_extra_trees_rank_boltzmann.joblib"),
        },
        "caveat": "Official-test results had been inspected in earlier development iterations. Hyperparameters in this run were selected using only the official train/validation split, but the test set is no longer a pristine independent holdout; report results as development evidence rather than an unbiased final estimate.",
    }
    (REPORTS / "final_official_test_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    table = [
        "# 官方测试集最终评估",
        "",
        f"最终模型在完整官方训练数据上，以 {cfg['sampling']['budget_ratio']:.0%} 预算、gamma={cfg['sampling']['gamma']} 配额和平均秩 Boltzmann 概率无放回抽样后训练 HGB 与 ExtraTrees；类内温度 T={cfg['sampling']['temperature']}、Boltzmann 混合系数 lambda={cfg['sampling']['mixture']}、alpha={cfg['sampling']['alpha']}。官方测试输入采用与训练数据相同的冻结模型输入适配参数。",
        "",
        "| 数据/模型 | 样本数 | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro-OvR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| HGB，完整官方测试集 | {len(y_test):,} | {hgb_metrics['accuracy']:.4f} | {hgb_metrics['precision_macro']:.4f} | {hgb_metrics['recall_macro']:.4f} | {hgb_metrics['f1_macro']:.4f} | {hgb_metrics['auc_macro_ovr']:.4f} |",
        f"| ExtraTrees，完整官方测试集 | {len(y_test):,} | {et_metrics['accuracy']:.4f} | {et_metrics['precision_macro']:.4f} | {et_metrics['recall_macro']:.4f} | {et_metrics['f1_macro']:.4f} | {et_metrics['auc_macro_ovr']:.4f} |",
        f"| 等权软投票，完整官方测试集 | {len(y_test):,} | {full_metrics['accuracy']:.4f} | {full_metrics['precision_macro']:.4f} | {full_metrics['recall_macro']:.4f} | {full_metrics['f1_macro']:.4f} | {full_metrics['auc_macro_ovr']:.4f} |",
        f"| 等权软投票，排除训练重叠特征 | {int((~overlap_mask).sum()):,} | {sensitivity_metrics['accuracy']:.4f} | {sensitivity_metrics['precision_macro']:.4f} | {sensitivity_metrics['recall_macro']:.4f} | {sensitivity_metrics['f1_macro']:.4f} | {sensitivity_metrics['auc_macro_ovr']:.4f} |",
        "",
        f"与训练集完全相同的 42 项预测特征记录共 {int(overlap_mask.sum()):,} 条；敏感性评估排除这些记录，未对模型重新拟合。逐类指标、混淆矩阵、OOF 输入和模型文件见 `results/` 与 `checkpoints/`。",
        "",
        "本轮参数根据官方训练集内的验证集确定。官方测试集此前已在开发中查看过，因此本结果应视为开发评估证据；本轮测试指标没有用于选择上述参数。",
    ]
    table.extend([
        "",
        "## 完整官方测试集逐类指标",
        "",
        "| 类别 | 支持数 | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in full_per_class:
        table.append(
            f"| {row['class']} | {row['support']:,} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} |"
        )
    table.extend([
        "",
        "## 排除训练重叠特征后的逐类指标",
        "",
        "| 类别 | 支持数 | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in sensitivity_per_class:
        table.append(
            f"| {row['class']} | {row['support']:,} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} |"
        )
    (REPORTS / "final_official_test_evaluation.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    log("Final official-test evaluation complete")
    print(json.dumps({
        "test_metrics": report["test_metrics"],
        "overlap_sensitivity": report["overlap_sensitivity"],
        "fit_seconds": report["fit_seconds"],
        "sampled_rows": int(len(selected_local)),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
