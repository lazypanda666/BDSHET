#!/usr/bin/env python
# coding=utf-8
"""
@Description   实现 BDS 类内偏离分数的百分位排名与分层加权无放回采样，根据类别配额和玻尔兹曼概率混合分布选择样本，并统计各类别的采样概率分布特征。
@Author        lazypanda666
@Date          2026-11-29 20:20:11
"""

from __future__ import annotations

import numpy as np

from sampler import allocate_quotas, boltzmann_scores


def percentile_by_class(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    output = np.zeros(len(y), dtype=np.float64)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) <= 1:
            output[idx] = 0.5
        else:
            values = score[idx]
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            ranks_sorted = np.empty(len(idx), dtype=np.float64)
            starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
            ends = np.r_[starts[1:], len(idx)]
            for start, end in zip(starts, ends):
                ranks_sorted[start:end] = (start + end - 1) / 2.0
            ranks = np.empty(len(idx), dtype=np.float64)
            ranks[order] = ranks_sorted / (len(idx) - 1)
            output[idx] = ranks
    return output


def weighted_sample(y: np.ndarray, score: np.ndarray, cfg: dict, seed: int,
                    method: str) -> tuple[np.ndarray, dict[int, int], dict]:
    budget = int(round(len(y) * float(cfg["budget_ratio"])))
    quotas = allocate_quotas(y, budget, float(cfg["gamma"]))
    rng = np.random.default_rng(seed)
    selected = []
    details = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        q = quotas[int(c)]
        if q >= len(idx):
            selected.extend(idx.tolist())
            continue
        if method == "uniform":
            chosen = rng.choice(idx, size=q, replace=False)
            p_mix = np.full(len(idx), 1.0 / len(idx))
            p_b = p_mix.copy()
            temperature = None
        else:
            e = score[idx].astype(np.float64)
            temperature = float(cfg["boltzmann_temperature"])
            logits = np.clip((e - e.max()) / temperature, -60.0, 0.0)
            exp = np.exp(logits)
            p_b = exp / exp.sum()
            lam = float(cfg["boltzmann_mixture"])
            p_mix = (1.0 - lam) / len(idx) + lam * p_b
            p_mix /= p_mix.sum()
            u = np.maximum(rng.random(len(idx)), np.finfo(np.float64).tiny)
            keys = -np.log(u) / p_mix
            chosen = idx[np.argpartition(keys, q - 1)[:q]]
        selected.extend(chosen.tolist())
        if method != "uniform":
            unif = 1.0 / len(idx)
            details.append({
                "class_id": int(c), "n": int(len(idx)), "quota": int(q),
                "temperature": temperature, "p_b_max": float(p_b.max()),
                "mixture_probability_cv": float(p_mix.std() / p_mix.mean()),
                "mixture_kl_to_uniform": float(np.sum(p_mix * np.log(np.maximum(p_mix, 1e-300) / unif))),
            })
    selected = np.sort(np.asarray(selected, dtype=np.int64))
    if len(selected) != budget or len(np.unique(selected)) != budget:
        raise RuntimeError("Bad weighted sample size")
    return selected, quotas, {"weighted_classes": len(details), "classes": details}
