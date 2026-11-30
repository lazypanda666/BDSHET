#!/usr/bin/env python
# coding=utf-8
"""
@Description   定义 HGB-ExtraTrees 分类器的类别权重计算与特征构建函数，生成归一化类别权重，并从流级统计及时序字段中提取 21 维派生特征，与基础输入拼接形成分类器输入矩阵。
@Author        lazypanda666
@Date          2026-11-29 20:20:11
"""


from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = ["Analysis", "Backdoors", "DoS", "Exploits", "Fuzzers", "Generic", "Normal",
           "Reconnaissance", "Shellcode", "Worms"]


def make_weights(y_full: np.ndarray, eta: float, max_weight: float) -> np.ndarray | None:
    if eta == 0:
        return None
    counts = np.bincount(y_full.astype(np.int64), minlength=len(CLASSES)).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("All classes must occur in the source training fold.")
    n = counts.sum()
    k = len(counts)
    weights = (n / (k * counts)) ** float(eta)
    weights = np.minimum(weights, float(max_weight))
    weights /= weights.mean()
    return weights.astype(np.float32)


def make_features(frame: pd.DataFrame, base: np.ndarray, eps: float) -> tuple[np.ndarray, list[str]]:
    f = frame
    spk = f["spkts"].to_numpy(dtype=np.float64)
    dpk = f["dpkts"].to_numpy(dtype=np.float64)
    sb = f["sbytes"].to_numpy(dtype=np.float64)
    db = f["dbytes"].to_numpy(dtype=np.float64)
    sl = f["sloss"].to_numpy(dtype=np.float64)
    dl = f["dloss"].to_numpy(dtype=np.float64)
    sin = f["sinpkt"].to_numpy(dtype=np.float64)
    din = f["dinpkt"].to_numpy(dtype=np.float64)
    sj = f["sjit"].to_numpy(dtype=np.float64)
    dj = f["djit"].to_numpy(dtype=np.float64)
    sttl = f["sttl"].to_numpy(dtype=np.float64)
    dttl = f["dttl"].to_numpy(dtype=np.float64)
    sload = f["sload"].to_numpy(dtype=np.float64)
    dload = f["dload"].to_numpy(dtype=np.float64)
    dur = f["dur"].to_numpy(dtype=np.float64)
    packet_total = spk + dpk
    byte_total = sb + db
    values = np.column_stack([
        np.log1p(packet_total), np.log1p(byte_total), np.log1p(spk + sl), np.log1p(dpk + dl),
        (spk - dpk) / (packet_total + eps), (sb - db) / (byte_total + eps),
        np.log1p(sb / (spk + eps)), np.log1p(db / (dpk + eps)), sl / (spk + eps), dl / (dpk + eps),
        np.log1p(sl + dl), np.log1p(np.abs(np.log1p(sb) - np.log1p(db))),
        (sin - din) / (sin + din + eps), np.log1p(np.abs(sin - din)),
        (sj - dj) / (sj + dj + eps), np.log1p(np.abs(sj - dj)),
        (sttl - dttl) / (sttl + dttl + eps), np.log1p(np.abs(sttl - dttl)),
        (sload - dload) / (sload + dload + eps),
        np.log1p(np.abs(np.log1p(sload) - np.log1p(dload))),
        np.log1p(dur * (packet_total + 1.0)),
    ]).astype(np.float32)
    names = [
        "log_total_packets", "log_total_bytes", "log_source_packets_with_loss", "log_destination_packets_with_loss",
        "packet_direction_imbalance", "byte_direction_imbalance", "log_source_bytes_per_packet",
        "log_destination_bytes_per_packet", "source_loss_fraction", "destination_loss_fraction",
        "log_total_loss", "log_directional_byte_log_difference", "interpacket_time_imbalance",
        "log_interpacket_time_gap", "jitter_imbalance", "log_jitter_gap", "ttl_imbalance", "log_ttl_gap",
        "load_imbalance", "log_load_gap", "log_duration_packet_product",
    ]
    return np.column_stack([base.astype(np.float32), values]), names
