"""用户级灰度分流与结果合并（离线批量推荐场景）。

平台是「整份推荐文件导入」的离线形态：要做灰度，需要在 engine 批量推理时按用户
稳定分桶，一部分用户走多峰多兴趣模型，其余用户走确定性双塔回退模型，再把两份
结果合并成同一份主文件。分流只依赖 `user_id + seed` 的哈希，因此：

  * 同一用户在同一 seed/percent 下结果稳定，便于复现、排查与回滚；
  * 调整 percent 不需要改平台代码，也不需要重建模型；
  * percent=100 走全量多兴趣，percent=0 等价于全量回退（回滚到旧模型）。
"""

from __future__ import annotations

import hashlib

_BUCKET_SCALE = 2 ** 32


def rollout_bucket_fraction(user_id: int, seed: int = 0) -> float:
    """把用户稳定映射到 [0, 1) 的分桶值。"""
    digest = hashlib.sha256(f"{int(seed)}:{int(user_id)}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / float(_BUCKET_SCALE)


def assign_rollout_users(user_ids, percent: float, seed: int = 0) -> set[int]:
    """按 `percent`（0-100）返回命中多兴趣模型的用户集合。

    `percent=100` / `=0` 走短路，保证边界行为绝对精确，不受哈希分布影响。
    """
    ids = {int(u) for u in user_ids}
    if percent <= 0:
        return set()
    if percent >= 100:
        return ids
    threshold = float(percent) / 100.0
    return {u for u in ids if rollout_bucket_fraction(u, seed) < threshold}


def merge_batch_results(primary_result, fallback_result,
                        primary_label: str = "multi_interest",
                        fallback_label: str = "deterministic"):
    """把主模型与回退模型在互斥用户集合上的结果合并成一份 BatchResult。

    两份输入必须服务互斥用户；合并后仍满足契约：覆盖全量目标用户、每用户列表
    保序去重、`reasons` 与 items 一一对应。
    """
    from .infer_batch import BatchResult

    overlap = set(primary_result.recommendations) & set(fallback_result.recommendations)
    if overlap:
        raise ValueError(f"灰度合并出现重复用户: {sorted(overlap)[:5]}")
    merged = BatchResult(
        n_items=primary_result.n_items or fallback_result.n_items,
        cold_start_users=(primary_result.cold_start_users
                          + fallback_result.cold_start_users),
    )
    merged.recommendations.update(fallback_result.recommendations)
    merged.recommendations.update(primary_result.recommendations)
    merged.model_usage = {
        primary_label: len(primary_result.recommendations),
        fallback_label: len(fallback_result.recommendations),
    }
    return merged
