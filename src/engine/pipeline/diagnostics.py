"""推理侧诊断：把多兴趣是否塌缩、解释覆盖率等运行期信息变成可写出的指标。

这些指标写入旁挂信封的 `diagnostics` 与 `run_summary.json`，供管理后台和运维
判断「这轮多兴趣是否真的生效 / 是否值得继续灰度 / 是否应该回滚」。
"""

from __future__ import annotations

from ..data.access import BundleAccess
from ..models.recall.multi_interest import MultiInterestTwoTower
from ..models.recall.trainer import (
    build_history_index_tensor, prepare_item_matrix, select_history_ids,
)


def collect_interest_diagnostics(model, encoder, bundle, item_ids: list[int],
                                 config) -> dict[str, float]:
    """按当前快照的全部有历史用户计算兴趣头诊断（K 头余弦 / 注意力熵）。"""
    if not isinstance(model, MultiInterestTwoTower):
        return {}
    access = BundleAccess(bundle)
    item_texts = access.item_texts(item_ids)
    prepare_item_matrix(model, encoder, item_texts)
    index_of = {item: i for i, item in enumerate(item_ids)}
    dedup = getattr(config, "multi_interest_dedup_history", True)
    histories: list[list[int]] = []
    for user in sorted(u.user_id for u in bundle.users):
        acts = access.history(user)
        if not acts:
            continue
        raw_ids = [index_of[b.resource_id] for b in acts
                   if b.resource_id in index_of]
        selected = select_history_ids(
            raw_ids, config.recall_max_need_items, dedup)
        if selected:
            histories.append(selected)
    if not histories:
        return {}
    hist_idx = build_history_index_tensor(histories)
    tokens = model.item_embs_cache[hist_idx.clamp(min=0)]
    return model.interest_report(tokens, hist_idx >= 0)


def reason_coverage(result) -> float:
    """非空推荐理由占全部推荐条目的比例（0-1）。"""
    total = 0
    covered = 0
    for rec in result.recommendations.values():
        total += len(rec.item_ids)
        covered += sum(1 for r in rec.reasons[:len(rec.item_ids)] if r)
    return float(covered / total) if total > 0 else 0.0

