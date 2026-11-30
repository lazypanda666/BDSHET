#!/usr/bin/env python
# coding=utf-8
"""
@Description   实现 BDS 采样核心算法，包括基于类内统计特征和时序特征的马氏偏离分数计算、类别采样配额分配，以及结合玻尔兹曼概率与均匀概率的分层无放回采样，并处理单样本类别和配额边界情况。
@Author        lazypanda666
@Date          2026-11-29 20:20:11
"""

"""Class quota allocation and Boltzmann weighted sampling without replacement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SamplingResult:
    indices: np.ndarray
    quotas: dict[int, int]
    class_scores: np.ndarray


def _mahalanobis_distance(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Mahalanobis input must be a matrix")
    # A sample covariance is undefined for a singleton class. The method's
    # stated boundary convention assigns its within-class deviation as zero.
    if x.shape[0] == 1:
        return np.zeros(1, dtype=np.float64)
    if x.shape[0] == 0:
        raise ValueError("Mahalanobis input must contain at least one row")
    mean = x.mean(axis=0)
    centered = x - mean
    cov = np.cov(centered, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    scale = float(np.trace(cov) / max(1, cov.shape[0]))
    ridge = max(1e-6, 1e-3 * scale)
    identity = np.eye(cov.shape[0], dtype=np.float64)
    for _ in range(6):
        try:
            chol = np.linalg.cholesky(cov + ridge * identity)
            whitened = np.linalg.solve(chol, centered.T).T
            return np.sqrt(np.maximum(np.einsum("ij,ij->i", whitened, whitened), 0.0))
        except np.linalg.LinAlgError:
            ridge *= 10.0
    raise np.linalg.LinAlgError("Could not regularize within-class covariance")


def boltzmann_scores(x_stat_numeric: np.ndarray, x_temporal: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Build class-conditional deviation scores using numeric views only.

    x_stat_numeric must contain only the first 25 non-temporal continuous
    columns from X_sampler_statistical. Categorical one-hot columns are excluded.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if x_stat_numeric.shape[0] != len(y) or x_temporal.shape[0] != len(y):
        raise ValueError("Sampler views and labels must have matching rows")
    if x_stat_numeric.shape[1] != 25 or x_temporal.shape[1] != 11:
        raise ValueError("Expected 25 statistical numeric and 11 temporal features")

    scores = np.zeros(len(y), dtype=np.float64)
    for class_id in np.unique(y):
        indices = np.flatnonzero(y == class_id)
        stat_dist = _mahalanobis_distance(x_stat_numeric[indices])
        time_dist = _mahalanobis_distance(x_temporal[indices])
        stat_sd = float(stat_dist.std(ddof=1)) if len(indices) > 1 else 0.0
        time_sd = float(time_dist.std(ddof=1)) if len(indices) > 1 else 0.0
        stat_scaled = stat_dist / max(stat_sd, 1e-8)
        time_scaled = time_dist / max(time_sd, 1e-8)
        scores[indices] = alpha * stat_scaled + (1.0 - alpha) * time_scaled
    return scores


def allocate_quotas(y: np.ndarray, budget: int, gamma: float) -> dict[int, int]:
    if gamma < 0:
        raise ValueError("gamma must be nonnegative")
    classes, counts = np.unique(y, return_counts=True)
    if budget < 0 or budget > len(y):
        raise ValueError("budget must be between zero and the training row count")
    weights = np.ones_like(counts, dtype=np.float64) if gamma == 0 else counts.astype(np.float64) ** gamma
    quotas = np.zeros(len(classes), dtype=np.int64)
    remaining = int(budget)
    active = set(range(len(classes)))

    while remaining > 0 and active:
        active_list = np.array(sorted(active), dtype=np.int64)
        active_weights = weights[active_list]
        ideal = remaining * active_weights / active_weights.sum()
        available = counts[active_list] - quotas[active_list]
        capped_mask = ideal >= available
        if capped_mask.any():
            for local_idx in np.flatnonzero(capped_mask):
                class_idx = active_list[local_idx]
                allocation = int(available[local_idx])
                quotas[class_idx] += allocation
                remaining -= allocation
                active.remove(int(class_idx))
            continue

        base = np.floor(ideal).astype(np.int64)
        quotas[active_list] += base
        remaining -= int(base.sum())
        fractional = ideal - base
        order = np.argsort(-fractional, kind="stable")
        for local_idx in order:
            if remaining == 0:
                break
            class_idx = active_list[local_idx]
            if quotas[class_idx] < counts[class_idx]:
                quotas[class_idx] += 1
                remaining -= 1
        break

    if remaining != 0 or int(quotas.sum()) != budget or np.any(quotas > counts):
        raise RuntimeError("Quota allocation failed to meet budget and capacity constraints")
    return {int(class_id): int(quota) for class_id, quota in zip(classes, quotas)}


def sample_indices(
    y: np.ndarray,
    budget_ratio: float,
    gamma: float,
    alpha: float,
    tau: float,
    lam: float,
    x_stat_numeric: np.ndarray,
    x_temporal: np.ndarray,
    seed: int,
    method: str,
) -> SamplingResult:
    if not 0.0 < budget_ratio <= 1.0:
        raise ValueError("budget_ratio must be in (0, 1]")
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lambda must be in [0, 1]")
    if tau <= 0:
        raise ValueError("tau must be positive")

    rng = np.random.default_rng(seed)
    budget = int(round(len(y) * budget_ratio))
    if budget == len(y):
        return SamplingResult(np.arange(len(y), dtype=np.int64), {int(k): int((y == k).sum()) for k in np.unique(y)}, np.zeros(len(y)))

    quotas = allocate_quotas(y, budget, gamma)
    if method == "uniform_quota":
        selected = []
        for class_id, quota in quotas.items():
            candidates = np.flatnonzero(y == class_id)
            selected.extend(rng.choice(candidates, size=quota, replace=False).tolist())
        return SamplingResult(np.sort(np.asarray(selected, dtype=np.int64)), quotas, np.zeros(len(y)))
    if method != "boltzmann":
        raise ValueError(f"Unknown sampling method: {method}")

    scores = boltzmann_scores(x_stat_numeric, x_temporal, y, alpha)
    selected = []
    for class_id, quota in quotas.items():
        candidates = np.flatnonzero(y == class_id)
        if quota == len(candidates):
            selected.extend(candidates.tolist())
            continue
        class_scores = scores[candidates]
        temperature = max(float(tau) * float(class_scores.std(ddof=1)), 1e-8)
        logits = (class_scores - float(class_scores.max())) / temperature
        exp_logits = np.exp(np.clip(logits, -60.0, 0.0))
        p_boltzmann = exp_logits / exp_logits.sum()
        probabilities = (1.0 - lam) / len(candidates) + lam * p_boltzmann
        probabilities = np.maximum(probabilities, np.finfo(np.float64).tiny)
        probabilities /= probabilities.sum()

        # Exponential-race keys produce weighted sampling without replacement
        # with successive probability renormalization (Plackett-Luce ordering).
        uniforms = np.maximum(rng.random(len(candidates)), np.finfo(np.float64).tiny)
        keys = -np.log(uniforms) / probabilities
        chosen = np.argpartition(keys, quota - 1)[:quota]
        selected.extend(candidates[chosen].tolist())

    selected_array = np.sort(np.asarray(selected, dtype=np.int64))
    if len(selected_array) != budget or len(np.unique(selected_array)) != budget:
        raise RuntimeError("Sampling did not return the requested number of unique rows")
    return SamplingResult(selected_array, quotas, scores)
