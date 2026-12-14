"""阶段三：多峰多兴趣双塔召回。

阶段一把学生需求与资源都表示成空间里的**一个点**。一个点只能表达一个中心，
当用户同时对两三个方向感兴趣时，所有历史文本被拼成一段、再压成一个向量，
多个兴趣峰会被迫取平均（典型现象：数学与烹饪历史混在一起，推出来的既不像数学
也不像烹饪）。

阶段二尝试用高斯分布表达「不确定性/多峰」，但实测失败（方差没有区分度，见
[`gaussian.py`](gaussian.py) 与 `docs/design/gaussian-recall-status.md`）。
本模块换一个更直接、也更贴合推荐实践的思路——**用 K 个向量表达 K 个兴趣峰**：

  - 历史中的每一条资源文本单独编码，而不是先拼成一整段文本再编码；
  - 用多头注意力池化（MIND / ComiRec 式多兴趣提取的轻量实现）把历史资源向量
    聚成 K 个兴趣向量，分别对应不同主题/方向的峰；
  - 资源与学生的匹配分取 `max_k <interest_k, item>`：候选资源只要贴近其中
    某一个兴趣峰就能得高分，不再被其它兴趣平均掉；
  - 训练用 InfoNCE，正负样本对的打分同样在 K 个兴趣上取最大值；
  - 增加兴趣多样性正则，避免 K 个头塌缩成同一个向量；
  - 历史很短（只有 1 条）时退化为内容最相近的单一兴趣，不会比阶段一更差。

设计文档与实测结论见 `docs/design/multi-interest-status.md`。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .semantic import _mlp


class MultiInterestTwoTower(nn.Module):
    """多峰多兴趣双塔：资源塔 + K 个兴趣向量的学生侧。

    资源塔与阶段一完全一致；学生侧不把整段需求文本压成一个点，而是对历史
    资源向量做 K 头注意力池化，得到 K 个归一化的兴趣向量。

    接口约定：
      * `item_emb(raw)` / `encode_items(raw)` 与阶段一一致，资源向量可离线预计算；
      * `student_interests(history_tokens, history_mask)` 输入的是**已经过资源塔**
        的历史资源向量 `(B, L, D)`，输出 `(B, K, D)` 的兴趣向量与注意力权重；
      * `score_interests(interests, item_matrix)` 对每个候选资源在 K 个兴趣上取最大；
      * `forward(item_enc, history_idx, pos_idx, neg_idx, tau)` 用索引从同一批
        资源塔表示里取历史/正样本/负样本，保证训练与推理共用同一个资源空间。

    `history_idx` 形状 `(B, L)`，不足 L 的历史用 `-1` 填充；`-1` 位置不参与
    注意力池化，因此 padding 不会污染兴趣向量。
    """

    def __init__(self, in_dim: int, out_dim: int = 128, hidden: int = 256,
                 dropout: float = 0.0, normalize: bool = True,
                 temperature: float = 0.05, num_interests: int = 4,
                 diversity_weight: float = 0.1,
                 head_temperature: float = 1.0):
        super().__init__()
        if num_interests < 1:
            raise ValueError("num_interests 必须 >= 1")
        if head_temperature <= 0:
            raise ValueError("head_temperature 必须 > 0")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.normalize = normalize
        self.temperature = temperature
        self.num_interests = int(num_interests)
        self.diversity_weight = float(diversity_weight)
        self.head_temperature = float(head_temperature)

        self.student_tower = _HeadAttentionPool(
            out_dim=out_dim, num_interests=self.num_interests,
            head_temperature=self.head_temperature, normalize=normalize)
        self.item_tower = _mlp([in_dim, hidden, out_dim], dropout)

    # --- 资源塔 ---

    def _finalize(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) if self.normalize else x

    def item_emb(self, resource_emb: torch.Tensor) -> torch.Tensor:
        """资源编码 → 资源向量 (N, out_dim)。"""
        return self._finalize(self.item_tower(resource_emb))

    # --- 学生侧：多头注意力池化 ---

    def student_interests(self, history_tokens: torch.Tensor,
                          history_mask: torch.Tensor | None = None
                          ) -> tuple[torch.Tensor, torch.Tensor]:
        """历史资源向量 → K 个兴趣向量。

        `history_tokens` `(B, L, D)`（已是资源塔输出空间），`history_mask`
        `(B, L)` bool/0-1，True 表示有效位置。返回：

          * `interests` `(B, K, D)`：每个头对历史做注意力加权平均后归一化；
          * `attn` `(B, K, L)`：每个头在各历史位置上的权重（已屏蔽 padding）。
        """
        return self.student_tower(history_tokens, history_mask)

    def interests_from_history_idx(
            self, history_idx: torch.Tensor, item_matrix: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按历史资源下标从资源向量矩阵取 token，再提取 K 个兴趣。

        `history_idx` `(B, L)`，`-1` 为 padding；`item_matrix` `(N, D)`。
        """
        if history_idx.dim() == 1:
            history_idx = history_idx.unsqueeze(0)
        mask = history_idx >= 0
        safe = history_idx.clamp(min=0)
        tokens = item_matrix[safe]                       # (B, L, D)
        interests, attn = self.student_interests(tokens, mask)
        return interests, attn

    # --- 打分 ---

    @staticmethod
    def score_interests(interests: torch.Tensor, item_matrix: torch.Tensor) -> torch.Tensor:
        """兴趣集合对候选资源打分：每个资源取 K 个兴趣中的最大相似度。

        `interests` `(B, K, D)`，`item_matrix` `(N, D)` → `(B, N)`。
        取 max 的语义是：候选资源只要命中用户**任意一个**兴趣峰即可得高分，
        这正是多峰/多兴趣相比单点平均的核心收益。
        """
        sims = torch.einsum("bkd,nd->bkn", interests, item_matrix)   # (B, K, N)
        return sims.max(dim=1).values

    @staticmethod
    def score_pairs(interests: torch.Tensor, item_vecs: torch.Tensor) -> torch.Tensor:
        """逐行成对打分：`(B,K,D)` 与 `(B,D)` → `(B,)`，在 K 上取最大。"""
        sims = torch.einsum("bkd,bd->bk", interests, item_vecs)
        return sims.max(dim=1).values

    # --- 多样性正则 ---

    @staticmethod
    def diversity_loss(interests: torch.Tensor) -> torch.Tensor:
        """惩罚不同兴趣头之间的余弦相似度，防止 K 个头塌缩成同一个向量。

        对归一化兴趣向量，余弦矩阵 `G = I Iᵀ` 的对角线恒为 1；
        取非对角线元素的平方均值作为正则：兴趣彼此正交时最小（0），
        完全重合时最大（1）。K=1 时恒为 0。
        """
        k = interests.size(1)
        if k <= 1:
            return interests.new_zeros(())
        unit = F.normalize(interests, dim=-1)
        gram = torch.bmm(unit, unit.transpose(1, 2))                 # (B, K, K)
        off_diag = gram ** 2
        total = off_diag.sum(dim=(-1, -2)) - float(k)                 # 去掉对角线（=1）
        return (total / (k * (k - 1))).clamp(min=0.0).mean()

    # --- 训练 ---

    def forward(self, item_enc: torch.Tensor, history_idx: torch.Tensor,
                pos_idx: torch.Tensor, neg_idx: torch.Tensor | None = None,
                tau: float | None = None) -> torch.Tensor:
        """InfoNCE 损失：batch 内其它正样本作为负样本，可追加显式热门负样本。

        每个候选（正样本或负样本）的 logit = `max_k <interest_k, item> / tau`，
        目标仍是把对角线（正确的那门课）推高。与阶段一相比，用户侧多了 K 个
        兴趣向量，正样本只需靠近其中一个兴趣头即可。
        """
        tau = self.temperature if tau is None else tau
        item_vecs = self.item_emb(item_enc)                # (N_items, D)
        interests, _ = self.interests_from_history_idx(history_idx, item_vecs)
        pos_vecs = item_vecs[pos_idx]                      # (B, D)

        sims = torch.einsum("bkd,cd->bkc", interests, pos_vecs)
        logits = sims.max(dim=1).values / tau              # (B, B)
        if neg_idx is not None and neg_idx.numel() > 0:
            neg_vecs = item_vecs[neg_idx]                  # (N_neg, D)
            neg_sims = torch.einsum("bkd,cd->bkc", interests, neg_vecs)
            logits = torch.cat([logits, neg_sims.max(dim=1).values / tau], dim=-1)

        target = torch.arange(logits.size(0), device=logits.device)
        loss = F.cross_entropy(logits, target)
        if self.diversity_weight > 0:
            loss = loss + self.diversity_weight * self.diversity_loss(interests)
        return loss

    # --- 推理辅助（与阶段一接口风格对齐） ---

    @torch.no_grad()
    def encode_items(self, resource_embs: torch.Tensor,
                     batch_size: int = 4096) -> torch.Tensor:
        """离线预计算全部资源向量（分块，避免大矩阵一次性占满内存）。"""
        self.eval()
        out = []
        for start in range(0, resource_embs.size(0), batch_size):
            chunk = resource_embs[start:start + batch_size]
            out.append(self.item_emb(chunk))
        return torch.cat(out, dim=0) if out else torch.zeros(0, self.out_dim)

    @torch.no_grad()
    def rank(self, history_idx: torch.Tensor, item_matrix: torch.Tensor,
             top_k: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """按多兴趣打分给全部资源排序，返回 (分数, 下标) 按分数降序。"""
        self.eval()
        interests, _ = self.interests_from_history_idx(history_idx, item_matrix)
        scores = self.score_interests(interests, item_matrix)
        if top_k is not None:
            scores, idx = torch.topk(scores, k=min(top_k, scores.size(1)), dim=1)
        else:
            idx = torch.argsort(scores, dim=1, descending=True)
            scores = torch.gather(scores, 1, idx)
        return scores, idx

    # --- 诊断：多兴趣是否真的分成多个峰 ---

    @torch.no_grad()
    def interest_report(self, history_tokens: torch.Tensor,
                        history_mask: torch.Tensor | None = None) -> dict[str, float]:
        """诊断兴趣头是否塌缩（供换数据集/调参时判断该扩展是否成立）。

        返回：
          * `pairwise_cosine_mean`：不同兴趣头之间的平均余弦（越接近 0 越正交，
            接近 1 说明所有头塌缩成同一个兴趣）；
          * `pairwise_cosine_abs_mean`：余弦绝对值均值；
          * `attn_entropy_mean`：注意力分布的平均熵（越大说明每个头在历史中
            关注的范围越广；历史很短时会接近 0）。
        """
        interests, attn = self.student_interests(history_tokens, history_mask)
        k = interests.size(1)
        unit = F.normalize(interests, dim=-1)
        gram = torch.bmm(unit, unit.transpose(1, 2))
        result: dict[str, float] = {}
        if k > 1:
            mask = ~torch.eye(k, dtype=torch.bool, device=gram.device)
            off = gram[:, mask]
            result["pairwise_cosine_mean"] = float(off.mean())
            result["pairwise_cosine_abs_mean"] = float(off.abs().mean())
        else:
            result["pairwise_cosine_mean"] = 0.0
            result["pairwise_cosine_abs_mean"] = 0.0
        # 注意力熵：对每个头在有效历史位置上的分布求熵，再对所有用户/头平均
        if history_mask is not None:
            used = attn * history_mask.unsqueeze(1)      # (B, K, L)
        else:
            used = attn
        row_sum = used.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs = used / row_sum
        ent = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1)
        result["attn_entropy_mean"] = float(ent.mean())
        return result


class _HeadAttentionPool(nn.Module):
    """K 头注意力池化：把历史 token 聚成 K 个兴趣向量。

    每个头只能看到**经过资源塔的历史资源向量**，再用一个线性打分器对该条
    历史打注意力权重，加权平均即该兴趣峰的中心。相比动态路由（MIND 的
    capsule routing）实现更简单、训练更稳定；历史只有 1 条时所有头都退化为
    该资源的向量，相当于安全回退到单兴趣表示。
    """

    def __init__(self, out_dim: int, num_interests: int,
                 head_temperature: float = 1.0, normalize: bool = True):
        super().__init__()
        self.num_interests = num_interests
        self.head_temperature = head_temperature
        self.normalize = normalize
        self.attn_scores = nn.Linear(out_dim, num_interests)

    def forward(self, history_tokens: torch.Tensor,
                history_mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        if history_tokens.dim() == 2:
            history_tokens = history_tokens.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        if history_tokens.size(1) == 0:
            raise ValueError("历史 token 序列不能为空")
        if history_mask is None:
            history_mask = torch.ones(history_tokens.size()[:2], dtype=torch.bool,
                                      device=history_tokens.device)
        else:
            history_mask = history_mask.to(device=history_tokens.device, dtype=torch.bool)

        logits = self.attn_scores(history_tokens).transpose(1, 2)   # (B, K, L)
        logits = logits / self.head_temperature
        logits = logits.masked_fill(~history_mask.unsqueeze(1), -1e9)
        weights = torch.softmax(logits, dim=-1)
        # 全部 padding 的行 softmax 会给出均匀分布，必须显式清零，避免产生虚假兴趣
        weights = weights * history_mask.unsqueeze(1).to(weights.dtype)
        pooled = torch.einsum("bkl,bld->bkd", weights, history_tokens)
        if self.normalize:
            pooled = F.normalize(pooled, dim=-1)

        if squeeze:
            pooled = pooled.squeeze(0)
            weights = weights.squeeze(0)
        return pooled, weights
