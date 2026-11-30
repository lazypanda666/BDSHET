#!/usr/bin/env python
# coding=utf-8
"""
@Description   在固定 HGB-ExtraTrees 分类器及等权软投票策略下，通过多组类别配额参数和类别权重参数组合开展对照验证实验，分析采样预算、配额指数及类别权重对模型整体性能和少数类别识别效果的影响，并保存评估指标、逐类结果及混淆矩阵。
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "sampling"))
from model_components import CLASSES, make_weights, make_features
from sampler import boltzmann_scores
from bds_sampling import percentile_by_class, weighted_sample

OUT = ROOT / "outputs" / "focused_validation"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "configs" / "final_official_test_evaluation.json").read_text(encoding="utf-8"))
SEED = int(CFG["seed"])


def align(model, x):
    raw = model.predict_proba(x)
    p = np.zeros((len(x), len(CLASSES)), dtype=np.float32)
    p[:, model.classes_.astype(int)] = raw
    return p


def measure(y, p):
    pred = p.argmax(axis=1)
    pr, rc, f1, support = precision_recall_fscore_support(y, pred, labels=np.arange(10), average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=np.arange(10))
    macro = precision_recall_fscore_support(y, pred, labels=np.arange(10), average="macro", zero_division=0)
    result = {"accuracy": float(accuracy_score(y, pred)), "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "macro_auc_ovr": float(roc_auc_score(y, p, labels=np.arange(10), multi_class="ovr", average="macro")),
        "normal_precision": float(pr[6]), "normal_recall": float(rc[6]), "normal_f1": float(f1[6]),
        "fuzzers_precision": float(pr[4]), "fuzzers_recall": float(rc[4]), "fuzzers_f1": float(f1[4]),
        "normal_to_fuzzers": int(cm[6, 4]), "fuzzers_to_normal": int(cm[4, 6]),
        "normal_wrong_total": int(cm[6].sum()-cm[6, 6]), "fuzzers_predicted": int(cm[:, 4].sum()),
        "normal_predicted": int(cm[:, 6].sum())}
    per_class = pd.DataFrame({"class": CLASSES, "support": support.astype(int), "precision": pr, "recall": rc, "f1": f1})
    return result, cm, per_class


def main():
    started = time.time()
    idir = ROOT / "data" / "model_inputs"
    tr = np.load(PROJECT / CFG["train_npz"], allow_pickle=False)
    va = np.load(PROJECT / CFG["validation_npz"], allow_pickle=False)
    meta = json.loads((idir / "model_input_metadata.json").read_text(encoding="utf-8"))
    y = tr["y_attack"].astype(np.int64)
    yv = va["y_attack"].astype(np.int64)
    tf = pd.read_csv(PROJECT / CFG["train_preprocessed_csv"], low_memory=False)
    vf = pd.read_csv(PROJECT / CFG["validation_preprocessed_csv"], low_memory=False)
    x, fn = make_features(tf, tr["X_combined"].astype(np.float32), 1e-6)
    xv, fvn = make_features(vf, va["X_combined"].astype(np.float32), 1e-6)
    if fn != fvn or len(x) != len(y) or len(xv) != len(yv):
        raise ValueError("Train and validation arrays are not aligned")

    gnames = meta["gaussian_features"]
    snames = [n for n in meta["sampler_statistical_features"] if n in gnames]
    tnames = meta["sampler_temporal_features"]
    si, ti = [gnames.index(n) for n in snames], [gnames.index(n) for n in tnames]
    energy = boltzmann_scores(tr["X_gaussian"][:, si], tr["X_gaussian"][:, ti], y, 0.5)
    rank = percentile_by_class(energy, y)

    cases = [
        {"name":"baseline_50_equal_eta050", "budget":.50, "gamma":0., "eta":.50},
        {"name":"budget65_gamma025_eta050", "budget":.65, "gamma":.25, "eta":.50},
        {"name":"budget80_gamma050_eta050", "budget":.80, "gamma":.50, "eta":.50},
        {"name":"budget80_gamma075_eta050", "budget":.80, "gamma":.75, "eta":.50},
        {"name":"full_gamma100_eta050", "budget":1., "gamma":1., "eta":.50},
        {"name":"budget80_gamma075_eta000", "budget":.80, "gamma":.75, "eta":0.},
        {"name":"budget80_gamma075_eta025", "budget":.80, "gamma":.75, "eta":.25},
        {"name":"budget80_gamma075_eta075", "budget":.80, "gamma":.75, "eta":.75},
    ]
    result_path = OUT / "quota_weight_metrics.csv"
    perclass_path = OUT / "quota_weight_per_class.csv"
    matrix_path = OUT / "quota_weight_confusion_matrices.npz"
    rows = pd.read_csv(result_path).to_dict(orient="records") if result_path.exists() else []
    completed = {r["case"] for r in rows}
    cms = {}
    if matrix_path.exists():
        old = np.load(matrix_path, allow_pickle=False)
        cms = {k: old[k] for k in old.files}
    pc_rows = pd.read_csv(perclass_path).to_dict(orient="records") if perclass_path.exists() else []

    hc = {"max_iter": 180, "learning_rate": .06, "max_leaf_nodes": 63,
          "min_samples_leaf": 20, "l2_regularization": 2.0}
    ec = {"n_estimators": 220, "max_features": .9, "min_samples_leaf": 2, "criterion": "entropy"}
    for idx, case in enumerate(cases, 1):
        if case["name"] in completed:
            continue
        selected, quotas, diag = weighted_sample(y, rank, {"budget_ratio":case["budget"], "gamma":case["gamma"],
            "boltzmann_temperature":.25, "boltzmann_mixture":.25}, SEED, "rank_boltzmann")
        ys = y[selected]
        class_w = make_weights(ys, case["eta"], float(CFG["class_weight"]["max_weight"]))
        sw = None if class_w is None else class_w[ys]
        hm = HistGradientBoostingClassifier(**hc, early_stopping=False, random_state=SEED, loss="log_loss")
        hm.fit(x[selected], ys, sample_weight=sw)
        hp = align(hm, xv)
        em = ExtraTreesClassifier(**ec, random_state=SEED, n_jobs=-1)
        em.fit(x[selected], ys, sample_weight=sw)
        ep = align(em, xv)
        # Equal soft vote is held fixed so only sampling/weight parameters vary.
        prob = .5*hp + .5*ep
        m, cm, pc = measure(yv, prob)
        rows.append({"case":case["name"], **case, "selected_rows":len(selected),
            "normal_sampled":int((ys==6).sum()), "normal_train_count":int((y==6).sum()),
            "normal_sample_fraction":float((ys==6).mean()), "normal_train_fraction":float((y==6).mean()),
            "validation_normal_fraction":float((yv==6).mean()), "validation_fuzzers_fraction":float((yv==4).mean()),
            "quotas_json":json.dumps(quotas,sort_keys=True), "sampler_diagnostics_json":json.dumps(diag,ensure_ascii=False),
            **m, "runtime_seconds":time.time()-started})
        cms[case["name"]] = cm
        for r in pc.to_dict(orient="records"):
            pc_rows.append({"case":case["name"],**r})
        pd.DataFrame(rows).to_csv(result_path,index=False,encoding="utf-8-sig")
        pd.DataFrame(pc_rows).to_csv(perclass_path,index=False,encoding="utf-8-sig")
        np.savez_compressed(matrix_path,**cms)
        print(f"{idx}/{len(cases)} {case['name']}: acc={m['accuracy']:.4f}, normal->fuzzers={m['normal_to_fuzzers']}, "
              f"fuzzers->normal={m['fuzzers_to_normal']} ({time.time()-started:.1f}s)",flush=True)

    rows_df=pd.DataFrame(rows)
    order=["case","budget","gamma","eta","selected_rows","normal_sample_fraction","accuracy","macro_precision","macro_recall","macro_f1","macro_auc_ovr","normal_precision","normal_recall","fuzzers_precision","fuzzers_recall","normal_to_fuzzers","fuzzers_to_normal","normal_wrong_total","fuzzers_predicted","normal_predicted"]
    rows_df[order].sort_values("accuracy",ascending=False).to_csv(OUT/"quota_weight_metrics_compact.csv",index=False,encoding="utf-8-sig")
    summary={"protocol":"Train-only fit and validation-only assessment; official test inputs/labels not loaded in this script.",
        "train_rows":int(len(y)),"validation_rows":int(len(yv)),"validation_normal_fraction":float((yv==6).mean()),
        "validation_fuzzers_fraction":float((yv==4).mean()),"hgb":hc,"extra_trees":ec,
        "cases":rows_df.to_dict(orient="records"),
        "note":"This focused validation compares quota and class-weight effects with a fixed detector and equal 50:50 soft vote. Validation has been used in prior development iterations, so this is a targeted diagnostic, not a pristine holdout estimate."}
    (OUT/"quota_weight_analysis.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=float),encoding="utf-8")


if __name__=="__main__":
    main()
