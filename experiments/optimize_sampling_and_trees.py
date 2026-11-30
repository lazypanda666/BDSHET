#!/usr/bin/env python
# coding=utf-8
"""
@Description   基于训练集与验证集开展 BDS 采样策略、类别权重及 HGB-ExtraTrees 分类器超参数的分阶段搜索，通过多指标归一化阈值确定最优参数组合，并生成最终模型配置文件。
@Author        lazypanda666
@Date          2026-11-29 20:20:12
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "sampling"))
from model_components import CLASSES, make_weights, make_features
from sampler import boltzmann_scores
from bds_sampling import percentile_by_class, weighted_sample

OUT = ROOT / "outputs" / "parameter_search"
OUT.mkdir(parents=True, exist_ok=True)
BASE_CFG = json.loads((ROOT / "configs" / "final_official_test_evaluation.json").read_text(encoding="utf-8"))
THRESHOLDS = {"accuracy": 0.7759, "macro_precision": 0.5159, "macro_recall": 0.5821,
              "macro_f1": 0.4726, "macro_auc_ovr": 0.9568}
SEED = int(BASE_CFG["seed"])


def aligned(model, x):
    raw = model.predict_proba(x)
    p = np.zeros((len(x), len(CLASSES)), dtype=np.float32)
    p[:, model.classes_.astype(int)] = raw
    return p


def metrics(y, p):
    pred = p.argmax(axis=1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=np.arange(len(CLASSES)),
        average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_precision": float(pr),
        "macro_recall": float(rc), "macro_f1": float(f1),
        "macro_auc_ovr": float(roc_auc_score(y, p, labels=np.arange(len(CLASSES)),
                                             multi_class="ovr", average="macro"))}


def rank_score(row):
    margins = [(float(row[k]) - v) / max(1e-9, 1-v) for k, v in THRESHOLDS.items()]
    return float(min(margins)), float(np.mean(margins))


def fit_predict_pair(x, xv, y, selected, eta, hcfg, ecfg):
    ys = y[selected]
    cw = make_weights(ys, eta, float(BASE_CFG["class_weight"]["max_weight"]))
    sw = None if cw is None else cw[ys]
    hgb = HistGradientBoostingClassifier(**hcfg, early_stopping=False, random_state=SEED, loss="log_loss")
    hgb.fit(x[selected], ys, sample_weight=sw)
    hp = aligned(hgb, xv)
    extra = ExtraTreesClassifier(**ecfg, random_state=SEED, n_jobs=-1)
    extra.fit(x[selected], ys, sample_weight=sw)
    ep = aligned(extra, xv)
    return hp, ep


def main():
    started = time.time()
    in_dir = ROOT / "data" / "model_inputs"
    train_npz = np.load(PROJECT / BASE_CFG["train_npz"], allow_pickle=False)
    val_npz = np.load(PROJECT / BASE_CFG["validation_npz"], allow_pickle=False)
    meta = json.loads((in_dir / "model_input_metadata.json").read_text(encoding="utf-8"))
    y = train_npz["y_attack"].astype(np.int64)
    yv = val_npz["y_attack"].astype(np.int64)
    train_df = pd.read_csv(PROJECT / BASE_CFG["train_preprocessed_csv"], low_memory=False)
    val_df = pd.read_csv(PROJECT / BASE_CFG["validation_preprocessed_csv"], low_memory=False)
    x, names = make_features(train_df, train_npz["X_combined"].astype(np.float32), 1e-6)
    xv, names_v = make_features(val_df, val_npz["X_combined"].astype(np.float32), 1e-6)
    if names != names_v or len(x) != len(y) or len(xv) != len(yv):
        raise ValueError("Train/validation feature and label alignment failed")

    gaussian_names = meta["gaussian_features"]
    stat_names = [n for n in meta["sampler_statistical_features"] if n in gaussian_names]
    temporal_names = meta["sampler_temporal_features"]
    stat_idx = [gaussian_names.index(n) for n in stat_names]
    temporal_idx = [gaussian_names.index(n) for n in temporal_names]
    sampler_configs = [
        {"name": "base_boltzmann_50_equal", "budget_ratio": .50, "gamma": 0., "alpha": .50, "temperature": .25, "mixture": .25, "eta": .50},
        {"name": "uniform_within_class_control", "budget_ratio": .50, "gamma": 0., "alpha": .50, "temperature": .25, "mixture": 0., "eta": .50},
        {"name": "budget65_gamma025", "budget_ratio": .65, "gamma": .25, "alpha": .50, "temperature": .25, "mixture": .25, "eta": .50},
        {"name": "budget80_gamma050", "budget_ratio": .80, "gamma": .50, "alpha": .50, "temperature": .25, "mixture": .25, "eta": .50},
        {"name": "budget80_gamma075", "budget_ratio": .80, "gamma": .75, "alpha": .50, "temperature": .25, "mixture": .25, "eta": .50},
        {"name": "sharp_boltzmann", "budget_ratio": .65, "gamma": .25, "alpha": .50, "temperature": .10, "mixture": .50, "eta": .50},
        {"name": "soft_boltzmann", "budget_ratio": .65, "gamma": .25, "alpha": .50, "temperature": .50, "mixture": .75, "eta": .50},
        {"name": "stat_weighted_alpha025", "budget_ratio": .50, "gamma": 0., "alpha": .25, "temperature": .25, "mixture": .25, "eta": .50},
        {"name": "temporal_weighted_alpha075", "budget_ratio": .50, "gamma": 0., "alpha": .75, "temperature": .25, "mixture": .25, "eta": .50},
        {"name": "class_weight_eta000", "budget_ratio": .50, "gamma": 0., "alpha": .50, "temperature": .25, "mixture": .25, "eta": 0.},
        {"name": "class_weight_eta025", "budget_ratio": .50, "gamma": 0., "alpha": .50, "temperature": .25, "mixture": .25, "eta": .25},
        {"name": "class_weight_eta075", "budget_ratio": .50, "gamma": 0., "alpha": .50, "temperature": .25, "mixture": .25, "eta": .75},
    ]
    # Fast, fixed detector pair for sampler/class-weight screening.
    screen_h = {"max_iter": 120, "learning_rate": .06, "max_leaf_nodes": 31,
                "min_samples_leaf": 20, "l2_regularization": 2.0}
    screen_e = {"n_estimators": 150, "max_features": .9, "min_samples_leaf": 2, "criterion": "entropy"}
    screen_path = OUT / "sampler_and_weight_screen.csv"
    screen_rows = pd.read_csv(screen_path).to_dict(orient="records") if screen_path.exists() else []
    completed = {str(row["name"]) for row in screen_rows}
    for i, sc in enumerate(sampler_configs, 1):
        if sc["name"] in completed:
            continue
        raw = boltzmann_scores(train_npz["X_gaussian"][:, stat_idx], train_npz["X_gaussian"][:, temporal_idx], y, sc["alpha"])
        rank = percentile_by_class(raw, y)
        selected, quotas, diagnostics = weighted_sample(y, rank, {
            "budget_ratio": sc["budget_ratio"], "gamma": sc["gamma"],
            "boltzmann_temperature": sc["temperature"], "boltzmann_mixture": sc["mixture"]},
            SEED, "rank_boltzmann")
        hp, ep = fit_predict_pair(x, xv, y, selected, sc["eta"], screen_h, screen_e)
        for wh in (.25, .5, .75):
            mm = metrics(yv, wh*hp + (1-wh)*ep)
            lo, mean = rank_score(mm)
            screen_rows.append({**sc, "hgb_weight": wh, "selected_rows": len(selected),
                "quotas_json": json.dumps(quotas, sort_keys=True), "diagnostics_json": json.dumps(diagnostics, ensure_ascii=False),
                **mm, "min_normalized_margin": lo, "mean_normalized_margin": mean})
        pd.DataFrame(screen_rows).to_csv(screen_path, index=False, encoding="utf-8-sig")
        print(f"screen {i}/{len(sampler_configs)} {sc['name']} done ({time.time()-started:.1f}s)", flush=True)
    screen = pd.DataFrame(screen_rows).sort_values(["min_normalized_margin", "mean_normalized_margin", "accuracy"], ascending=False)
    screen.to_csv(OUT / "sampler_and_weight_screen.csv", index=False, encoding="utf-8-sig")

    # Carry the top two distinct sampler/weight settings into a more complete detector search.
    chosen_screen = []
    seen = set()
    for row in screen.to_dict(orient="records"):
        key = (row["name"], row["eta"])
        if key not in seen:
            chosen_screen.append(row)
            seen.add(key)
        if len(chosen_screen) == 2:
            break
    final_sampler_configs = []
    for row in chosen_screen:
        sc = next(s for s in sampler_configs if s["name"] == row["name"])
        final_sampler_configs.append(sc)

    hgb_grid = [
        {"max_iter": 240, "learning_rate": .06, "max_leaf_nodes": 63, "min_samples_leaf": 20, "l2_regularization": 2.0},
        {"max_iter": 320, "learning_rate": .04, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 4.0},
    ]
    et_grid = [
        {"n_estimators": 350, "max_features": .9, "min_samples_leaf": 2, "criterion": "entropy"},
        {"n_estimators": 500, "max_features": .7, "min_samples_leaf": 2, "criterion": "gini"},
    ]
    final_rows = []
    for si, sc in enumerate(final_sampler_configs, 1):
        raw = boltzmann_scores(train_npz["X_gaussian"][:, stat_idx], train_npz["X_gaussian"][:, temporal_idx], y, sc["alpha"])
        rank = percentile_by_class(raw, y)
        selected, quotas, diagnostics = weighted_sample(y, rank, {
            "budget_ratio": sc["budget_ratio"], "gamma": sc["gamma"],
            "boltzmann_temperature": sc["temperature"], "boltzmann_mixture": sc["mixture"]},
            SEED, "rank_boltzmann")
        hgb_probs, et_probs = [], []
        for j, hc in enumerate(hgb_grid, 1):
            model = HistGradientBoostingClassifier(**hc, early_stopping=False, random_state=SEED, loss="log_loss")
            ys = y[selected]
            weights = make_weights(ys, sc["eta"], float(BASE_CFG["class_weight"]["max_weight"]))
            model.fit(x[selected], ys, sample_weight=weights[ys])
            hgb_probs.append(aligned(model, xv))
            print(f"finalist {si}/{len(final_sampler_configs)} HGB {j}/{len(hgb_grid)} done ({time.time()-started:.1f}s)", flush=True)
        for j, ec in enumerate(et_grid, 1):
            model = ExtraTreesClassifier(**ec, random_state=SEED, n_jobs=-1)
            ys = y[selected]
            weights = make_weights(ys, sc["eta"], float(BASE_CFG["class_weight"]["max_weight"]))
            model.fit(x[selected], ys, sample_weight=weights[ys])
            et_probs.append(aligned(model, xv))
            print(f"finalist {si}/{len(final_sampler_configs)} ET {j}/{len(et_grid)} done ({time.time()-started:.1f}s)", flush=True)
        for hi, hp in enumerate(hgb_probs):
            for ei, ep in enumerate(et_probs):
                for wh in (0., .25, .5, .75, 1.):
                    mm = metrics(yv, wh*hp + (1-wh)*ep)
                    lo, mean = rank_score(mm)
                    final_rows.append({**sc, "hgb_config": json.dumps(hgb_grid[hi]),
                        "extra_trees_config": json.dumps(et_grid[ei]), "hgb_weight": wh,
                        "selected_rows": len(selected), "quotas_json": json.dumps(quotas, sort_keys=True),
                        "diagnostics_json": json.dumps(diagnostics, ensure_ascii=False), **mm,
                        "min_normalized_margin": lo, "mean_normalized_margin": mean})
    final = pd.DataFrame(final_rows).sort_values(["min_normalized_margin", "mean_normalized_margin", "accuracy"], ascending=False)
    final.to_csv(OUT / "detector_final_grid.csv", index=False, encoding="utf-8-sig")
    winner = final.iloc[0].to_dict()
    winner_cfg = {"sampling": {"budget_ratio": float(winner["budget_ratio"]), "gamma": float(winner["gamma"]),
            "alpha": float(winner["alpha"]), "temperature": float(winner["temperature"]), "mixture": float(winner["mixture"])},
        "class_weight": {"eta": float(winner["eta"]), "max_weight": float(BASE_CFG["class_weight"]["max_weight"])},
        "hgb": json.loads(winner["hgb_config"]), "extra_trees": json.loads(winner["extra_trees_config"]),
        "voting": [float(winner["hgb_weight"]), float(1-float(winner["hgb_weight"]))],
        "validation_metrics": {k: float(winner[k]) for k in THRESHOLDS},
        "thresholds": THRESHOLDS,
        "clears_all_benchmark_thresholds_on_validation": bool(all(float(winner[k]) > v for k, v in THRESHOLDS.items())),
        "selection_rule": "maximize the minimum normalized margin over all five benchmark thresholds; then average normalized margin and accuracy",
        "sampler_screen_top2": chosen_screen,
        "screen_hgb": screen_h, "screen_extra_trees": screen_e,
        "training_rows": int(len(y)), "validation_rows": int(len(yv)),
        "runtime_seconds": time.time()-started,
        "test_protocol": "Official test input and labels were not loaded during this search. The final config is to be refit on all official training rows and evaluated once.",
        "caveat": "The official test has been inspected in prior development iterations; any new test metrics remain exploratory rather than a pristine independent estimate."}
    (OUT / "selected_validation_config.json").write_text(json.dumps(winner_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"winner": winner_cfg, "top_finalists": final.head(5).to_dict(orient="records"),
        "screen_top": screen.head(5).to_dict(orient="records")}, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
