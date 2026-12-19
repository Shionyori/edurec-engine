"""推荐解释：把「为什么推荐这条」落到可读理由。

多峰多兴趣模型天然带解释：每条推荐先看它命中的是哪一个兴趣头（`max_k` 的 k），
再看该兴趣头在历史中最关注哪条资源（注意力权重最大），理由即「匹配第 k 个兴趣方向：
与《历史资源标题》相关」。

确定性双塔也给出对应解释：找与该推荐资源最相似的历史资源，理由为
「与你学过的《历史资源标题》相关」。两条模型都让前端/后台的 `reasons` 字段
（与推荐列表一一对应）有实际内容，而不是留空或写套话。
"""

from __future__ import annotations

import numpy as np

from ..data.schema import Resource
from ..models.recall.trainer import build_history_index_tensor


def resource_display_title(resource: Resource, max_len: int = 28) -> str:
    """从资源 metadata/正文里取一个适合放进推荐理由的短标题。"""
    title = (getattr(resource, "metadata", None) or {}).get("title") or ""
    if not title:
        body = (getattr(resource, "description", "") or "").strip()
        title = body.split("。")[0].split(".")[0]
    title = " ".join(str(title).split())
    if not title:
        title = f"资源{resource.resource_id}"
    return title[:max_len]


def titles_by_resource(resources) -> dict[int, str]:
    return {r.resource_id: resource_display_title(r) for r in resources}


def explain_multi_interest(
    model,
    history_indices: list[list[int]],
    history_ids: list[list[int]],
    picks: list[list[int]],
    item_titles: dict[int, str],
) -> list[list[str]]:
    """为多兴趣模型的一批用户生成逐条推荐理由。

    参数：
      * `history_indices`：每用户历史资源下标序列（与模型 `item_embs_cache` 对齐）；
      * `history_ids`：同一序列对应的原始资源 ID（用于查标题），与 `history_indices` 等长；
      * `picks`：每用户推荐资源的下标序列（顺序即最终推荐顺序）；
      * `item_titles`：资源 ID → 展示标题。
    """
    if not history_indices:
        return []
    hist_idx = build_history_index_tensor(history_indices)
    interests, attn = model.interests_from_history_idx(hist_idx, model.item_embs_cache)
    interests_np = interests.detach().cpu().numpy()
    attn_np = attn.detach().cpu().numpy()
    mat_np = model.item_embs_cache.detach().cpu().numpy()

    results: list[list[str]] = []
    for row, row_picks in enumerate(picks):
        row_history_ids = history_ids[row] if row < len(history_ids) else []
        hist_len = len(row_history_ids)
        reasons: list[str] = []
        for item_idx in row_picks:
            if hist_len == 0:
                reasons.append("基于你的多兴趣画像推荐")
                continue
            sims = interests_np[row] @ mat_np[int(item_idx)]         # (K,)
            head = int(np.argmax(sims))
            weights = attn_np[row, head, :hist_len]
            pos = int(np.argmax(weights)) if weights.size else 0
            rep_id = row_history_ids[min(pos, hist_len - 1)]
            title = item_titles.get(rep_id, f"资源{rep_id}")
            reasons.append(f"匹配第 {head + 1} 个兴趣方向：与《{title}》相关")
        results.append(reasons)
    return results


def explain_deterministic(
    model,
    history_indices: list[list[int]],
    history_ids: list[list[int]],
    picks: list[list[int]],
    item_titles: dict[int, str],
) -> list[list[str]]:
    """确定性双塔的解释：取与该推荐最相似的历史资源作为理由依据。"""
    if not history_indices:
        return []
    mat_np = model.item_embs_cache.detach().cpu().numpy()
    results: list[list[str]] = []
    for row, row_picks in enumerate(picks):
        hist_indices = history_indices[row] if row < len(history_indices) else []
        row_history_ids = history_ids[row] if row < len(history_ids) else []
        reasons: list[str] = []
        if hist_indices:
            hist_vecs = mat_np[hist_indices]                       # (L, D)
        else:
            hist_vecs = None
        for item_idx in row_picks:
            if hist_vecs is None or len(hist_indices) == 0:
                reasons.append("根据你的学习历史推荐")
                continue
            sims = hist_vecs @ mat_np[int(item_idx)]
            pos = int(np.argmax(sims))
            rep_id = row_history_ids[min(pos, len(row_history_ids) - 1)]
            title = item_titles.get(rep_id, f"资源{rep_id}")
            reasons.append(f"与你学过的《{title}》相关")
        results.append(reasons)
    return results


def explain_cold_start(n_items: int) -> list[str]:
    """冷启动用户（走热门兜底）的解释。"""
    return ["热门内容推荐（新用户/暂无行为）" for _ in range(max(0, n_items))]
