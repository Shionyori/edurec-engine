"""多峰多兴趣召回（multi_interest）的单元与链路测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from engine.config import EngineConfig
from engine.data.schema import Behavior, DataBundle, Resource, User
from engine.features.encoder import LocalTfidfSvdEncoder, resource_text
from engine.models.recall.multi_interest import MultiInterestTwoTower
from engine.models.recall.trainer import (
    build_examples, build_history_index_tensor, build_interactions, build_model,
    prepare_item_matrix, score_users, select_history_ids, train_tower,
)
from engine.pipeline.diagnostics import (
    collect_interest_diagnostics, reason_coverage,
)
from engine.pipeline.infer_batch import infer_batch, write_handoff
from engine.pipeline.recall_pipeline import (
    evaluate_catalog_diversity, evaluate_popularity_sampled, evaluate_sampled,
    evaluate_text_similarity_sampled, split_user_interactions,
)
from engine.pipeline.rollout import (
    assign_rollout_users, merge_batch_results, rollout_bucket_fraction,
)
from scripts.run_batch_infer import load_model

_MATH = {
    10: "线性代数。矩阵、向量空间与特征值分解，数学基础课程。",
    20: "微积分。极限、导数与积分。",
    30: "概率论。随机变量与分布。",
    40: "数理统计。假设检验与回归。",
}
_COOK = {
    110: "烹饪基础。刀工、火候与调味，家常菜制作。",
    120: "烘焙入门。面团发酵与烤箱温度控制。",
    130: "家常菜。红烧与清蒸技法。",
    140: "面点制作。包子馒头与面条。",
}
_TEXT = {**_MATH, **_COOK}


def _resources() -> list[Resource]:
    return [
        Resource(resource_id=i, type="course",
                 category_id=0 if i in _MATH else 1, tags=(),
                 metadata={"title": f"课程{i}"}, description=text)
        for i, text in sorted(_TEXT.items())
    ]


def _bundle(behavior_rows) -> DataBundle:
    users = sorted({u for u, _, _ in behavior_rows})
    return DataBundle(
        users=[User(user_id=u) for u in users],
        resources=_resources(),
        behaviors=[Behavior(user_id=u, resource_id=r, action="view", ts=t)
                   for u, r, t in behavior_rows],
        ratings=[],
    )


def _multi_peak_bundle() -> DataBundle:
    """每个用户都同时有数学和烹饪两类历史；测试期一定出现训练期没见过的课。

    前 16 条只用每簇前两门课（训练/验证期），后 8 条才出现后两门课（测试期），
    且刻意交错两个簇——单向量表示会被平均，多兴趣可分别保留两个峰。
    """
    rows, ts = [], 1_000
    plans = {
        1: (10, 110, 20, 120, 30, 130, 40, 140),
        2: (120, 20, 110, 10, 140, 40, 130, 30),
        3: (110, 10, 120, 20, 130, 30, 140, 40),
        4: (20, 120, 10, 110, 40, 140, 30, 130),
    }
    for user, items in plans.items():
        early = items[:4]
        late = items[4:]
        for item in early * 4 + late * 2:        # 16 + 8 = 24 条
            ts += 1
            rows.append((user, item, ts))
    return _bundle(rows)


def _infer_bundle() -> DataBundle:
    """推理用夹具：每个用户只交互前 4 门课，后 4 门课留作可推荐候选。"""
    rows, ts = [], 1_000
    for user in (1, 2, 3, 4):
        for item in (10, 110, 20, 120, 10, 110, 20, 120):
            ts += 1
            rows.append((user, item, ts))
    return _bundle(rows)


def _cfg(**kw) -> EngineConfig:
    base = dict(
        seed=0, recall_epochs=3, recall_batch_size=8, recall_embed_dim=16,
        recall_hidden_dim=32, encoder_dim=32, encoder_cache=False,
        recall_sample_mode="last_prefix", eval_ks=(1, 2, 4),
        eval_n_negatives=3, tower_kind="multi_interest",
        multi_interest_k=2, multi_interest_diversity_weight=1.0,
    )
    base.update(kw)
    return EngineConfig(**base)


def _trained_multi(cfg=None, bundle=None):
    cfg = cfg or _cfg()
    bundle = bundle or _multi_peak_bundle()
    split = split_user_interactions(build_interactions(bundle), 0.5, 0.25)
    train_ints = [it for acts in split.train.values() for it in acts]
    item_ids = sorted(r.resource_id for r in bundle.resources)
    enc = LocalTfidfSvdEncoder(dim=cfg.encoder_dim, seed=cfg.seed)
    item_texts = {r.resource_id: resource_text(r) for r in bundle.resources}
    model = train_tower(enc, train_ints, item_ids, cfg, item_texts=item_texts)
    return model, enc, bundle, split, item_ids, cfg


# --- 模型结构 ---

def test_model_rejects_bad_hyperparameters():
    with pytest.raises(ValueError, match="num_interests"):
        MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, num_interests=0)
    with pytest.raises(ValueError, match="head_temperature"):
        MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, head_temperature=0.0)


def test_interests_have_expected_shape_and_are_normalized():
    torch.manual_seed(0)
    m = MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, num_interests=3)
    tokens = torch.randn(5, 7, 4)
    interests, attn = m.student_interests(tokens)
    assert interests.shape == (5, 3, 4)
    assert attn.shape == (5, 3, 7)
    assert torch.allclose(interests.norm(dim=-1), torch.ones(5, 3), atol=1e-5)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(5, 3), atol=1e-5)


def test_padding_is_masked_and_does_not_change_interests():
    torch.manual_seed(0)
    m = MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, num_interests=3)
    tokens = torch.randn(2, 3, 4)
    interests_short, attn_short = m.student_interests(tokens)

    padded = torch.cat([tokens, torch.randn(2, 2, 4)], dim=1)
    mask = torch.tensor([[True, True, True, False, False],
                         [True, True, True, False, False]])
    interests_pad, attn_pad = m.student_interests(padded, mask)
    assert torch.allclose(interests_short, interests_pad, atol=1e-6)
    assert torch.allclose(attn_short, attn_pad[:, :, :3], atol=1e-6)
    assert torch.allclose(attn_pad[:, :, 3:], torch.zeros(2, 3, 2), atol=1e-6)


def test_all_masked_history_stays_finite():
    torch.manual_seed(0)
    m = MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, num_interests=2)
    tokens = torch.randn(1, 2, 4)
    interests, attn = m.student_interests(
        tokens, torch.tensor([[False, False]]))
    assert torch.isfinite(interests).all()
    assert torch.allclose(interests, torch.zeros_like(interests))
    assert torch.allclose(attn, torch.zeros_like(attn))


def test_single_item_history_degenerates_to_that_item_for_all_heads():
    torch.manual_seed(0)
    m = MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, num_interests=3)
    token = torch.tensor([[[3.0, 4.0, 0.0, 0.0]]])       # 归一化后 [0.6, 0.8, 0, 0]
    interests, attn = m.student_interests(token)
    expect = torch.tensor([0.6, 0.8, 0.0, 0.0])
    for k in range(3):
        assert torch.allclose(interests[0, k], expect, atol=1e-5)
    assert torch.allclose(attn, torch.ones(1, 3, 1), atol=1e-5)


def test_multi_interest_scoring_keeps_both_peaks():
    """历史同时包含两个正交兴趣时，max_k 打分应当两个峰都拿高分。

    构造 K=2、out_dim=2 的模型并手动把两个头的注意力指向各自 token：
    单向量平均只能拿到 0.707，而多兴趣 max 可以拿到 ~1。
    """
    m = MultiInterestTwoTower(in_dim=4, out_dim=2, hidden=4, num_interests=2,
                              diversity_weight=0.0)
    with torch.no_grad():
        m.student_tower.attn_scores.weight.zero_()
        m.student_tower.attn_scores.bias.zero_()
        m.student_tower.attn_scores.weight[0, 0] = 10.0
        m.student_tower.attn_scores.weight[1, 1] = 10.0
    history = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])       # 两个正交历史 token
    interests, _ = m.student_interests(history)
    item_matrix = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    scores = m.score_interests(interests, item_matrix).detach()
    assert float(scores.min()) > 0.999                       # max_k 命中各自兴趣峰
    # 对照：如果压成单点平均，两个方向都只有 0.707
    avg = torch.nn.functional.normalize(history.mean(dim=1), dim=-1)
    assert float((avg @ item_matrix.T).max()) < 0.8


def test_score_pairs_matches_manual_max():
    torch.manual_seed(0)
    m = MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, num_interests=3)
    interests = torch.randn(2, 3, 4)
    unit = torch.nn.functional.normalize(interests, dim=-1)
    item = torch.randn(2, 4)
    item = torch.nn.functional.normalize(item, dim=-1)
    manual = torch.einsum("bkd,bd->bk", unit, item).max(dim=1).values
    assert torch.allclose(m.score_pairs(unit, item), manual, atol=1e-6)


def test_diversity_loss_is_zero_for_orthogonal_and_one_for_collapsed():
    ortho = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    same = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    assert float(MultiInterestTwoTower.diversity_loss(ortho)) == pytest.approx(0.0)
    assert float(MultiInterestTwoTower.diversity_loss(same)) == pytest.approx(1.0)
    single = torch.tensor([[[1.0, 0.0]]])
    assert float(MultiInterestTwoTower.diversity_loss(single)) == 0.0


def test_interest_report_detects_collapse_vs_distinct_heads():
    m = MultiInterestTwoTower(in_dim=4, out_dim=2, hidden=4, num_interests=2)
    history = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    with torch.no_grad():
        m.student_tower.attn_scores.weight.zero_()
        m.student_tower.attn_scores.bias.zero_()
        collapsed = m.interest_report(history)
        assert collapsed["pairwise_cosine_mean"] == pytest.approx(1.0, abs=1e-5)

        m.student_tower.attn_scores.weight[0, 0] = 10.0
        m.student_tower.attn_scores.weight[1, 1] = 10.0
        distinct = m.interest_report(history)
        assert distinct["pairwise_cosine_mean"] == pytest.approx(0.0, abs=1e-3)
        assert distinct["attn_entropy_mean"] >= 0.0


def test_forward_loss_decreases_and_negatives_change_it():
    torch.manual_seed(0)
    m = MultiInterestTwoTower(in_dim=8, out_dim=4, hidden=6, num_interests=2,
                              diversity_weight=0.05)
    item_enc = torch.randn(10, 8)
    history_idx = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])
    pos_idx = torch.tensor([1, 3, 5, 7])
    base = float(m(item_enc, history_idx, pos_idx).detach())
    with_neg = float(m(item_enc, history_idx, pos_idx,
                       neg_idx=torch.tensor([8, 9])).detach())
    assert base != with_neg
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(15):
        loss = m(item_enc, history_idx, pos_idx)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(m(item_enc, history_idx, pos_idx).detach()) < base


# --- 样本构造 ---

def test_build_examples_tracks_history_item_indices_without_leakage():
    rows = []
    ts = 1
    for user, items in {1: (10, 110, 20, 120, 30, 130, 40, 140),
                        2: (130, 20, 140, 10, 110, 30, 120, 40)}.items():
        for item in items:
            ts += 1
            rows.append((user, item, ts))
    bundle = _bundle(rows)
    item_ids = sorted(r.resource_id for r in bundle.resources)
    item_index = {item: i for i, item in enumerate(item_ids)}
    ex = build_examples(build_interactions(bundle), item_index,
                        max_need_items=5, mode="all_prefixes")
    assert len(ex.history_items) == len(ex.pos) == len(ex.need_texts)
    for pos, hist, text in zip(ex.pos, ex.history_items, ex.need_texts):
        assert 0 <= pos < len(item_ids)
        assert 1 <= len(hist) <= 5
        assert pos not in hist                    # 防泄漏：正样本不在历史里
        if text:
            assert _TEXT[item_ids[hist[-1]]] in text


def test_build_history_index_tensor_pads_with_minus_one():
    tensor = build_history_index_tensor([[1], [2, 3, 4], []])
    assert tensor.tolist() == [[1, -1, -1], [2, 3, 4], [-1, -1, -1]]
    assert build_history_index_tensor([]).shape == (0, 1)


# --- 训练 / 评估 / 推理 ---

def test_build_model_selects_multi_interest_and_config_validates():
    cfg = _cfg(multi_interest_k=3)
    cfg.validate()
    m = build_model("multi_interest", 8, cfg)
    assert isinstance(m, MultiInterestTwoTower)
    assert m.num_interests == 3
    with pytest.raises(ValueError, match="multi_interest_k"):
        EngineConfig(multi_interest_k=0).validate()
    with pytest.raises(ValueError, match="diversity"):
        EngineConfig(multi_interest_diversity_weight=-1).validate()
    with pytest.raises(ValueError, match="head_temperature"):
        EngineConfig(multi_interest_head_temperature=0).validate()


def test_train_multi_interest_learns_and_is_reproducible():
    m1, enc1, bundle, _, item_ids, _ = _trained_multi()
    m2, enc2, bundle2, _, item_ids2, _ = _trained_multi()
    assert m1.tower_kind == "multi_interest"
    assert len(m1.loss_history) == 3
    assert m1.loss_history[-1] < m1.loss_history[0]
    assert np.allclose(m1.loss_history, m2.loss_history)
    p1 = torch.cat([p.flatten() for p in m1.parameters()])
    p2 = torch.cat([p.flatten() for p in m2.parameters()])
    assert torch.allclose(p1, p2)
    assert enc1.version == enc2.version


def test_evaluate_sampled_with_multi_interest_uses_same_protocol():
    model, enc, bundle, split, item_ids, cfg = _trained_multi()
    n = cfg.eval_n_negatives
    mi = evaluate_sampled(model, enc, bundle, split, item_ids, cfg, n_negatives=n)
    text = evaluate_text_similarity_sampled(enc, bundle, split, item_ids, cfg, n_negatives=n)
    pop = evaluate_popularity_sampled(split, item_ids, cfg, n_negatives=n)
    assert mi["n_users"] > 0
    assert 0.0 <= mi["hitrate@1"] <= 1.0
    assert mi["n_users"] == text["n_users"] == pop["n_users"]
    assert mi["mean_candidates"] == pytest.approx(text["mean_candidates"])


def test_score_users_requires_history_items_for_multi_interest():
    model, enc, bundle, _, item_ids, cfg = _trained_multi()
    prepare_item_matrix(model, enc, [resource_text(r) for r in
                                     sorted(bundle.resources, key=lambda x: x.resource_id)])
    with pytest.raises(ValueError, match="history_items"):
        score_users(model, enc, ["线性代数"])
    out = score_users(model, enc, [], history_items=[[0, 1], [4, 5]])
    assert out.shape == (2, len(item_ids))
    # 多兴趣打分 = 各兴趣头对所有资源的最大相似度
    hist = build_history_index_tensor([[0, 1], [4, 5]])
    interests, _ = model.interests_from_history_idx(hist, model.item_embs_cache)
    expect = (interests @ model.item_embs_cache.T).max(dim=1).values.detach().numpy()
    assert np.allclose(out, expect, atol=1e-6)


def test_infer_batch_with_multi_interest_respects_contract():
    model, enc, bundle, split, item_ids, cfg = _trained_multi(
        cfg=_cfg(top_n=2))
    result = infer_batch(model, enc, bundle, cfg, item_ids=item_ids)
    assert set(result.recommendations) == {u.user_id for u in bundle.users}
    assert result.cold_start_users == 0
    seen = {}
    for b in bundle.behaviors:
        seen.setdefault(b.user_id, set()).add(b.resource_id)
    for user, rec in result.recommendations.items():
        assert len(rec.item_ids) <= cfg.top_n
        assert len(set(rec.item_ids)) == len(rec.item_ids)
        assert not (set(rec.item_ids) & seen[user])
        assert len(rec.scores) == len(rec.item_ids)
    again = infer_batch(model, enc, bundle, cfg, item_ids=item_ids)
    assert result.as_id_lists() == again.as_id_lists()


def test_infer_batch_multi_interest_keeps_cold_start_fallback():
    bundle = _multi_peak_bundle()
    # 追加一个无行为用户
    rows = [(b.user_id, b.resource_id, b.ts) for b in bundle.behaviors]
    bundle2 = _bundle(rows)
    bundle2.users.append(User(user_id=99))
    cfg = _cfg(top_n=2)
    model, enc, _, _, item_ids, _ = _trained_multi(cfg=cfg, bundle=bundle2)
    result = infer_batch(model, enc, bundle2, cfg, item_ids=item_ids)
    assert result.cold_start_users == 1
    assert set(result.recommendations[99].item_ids) <= set(item_ids)
    assert len(result.recommendations[99]) == cfg.top_n


# --- checkpoint 加载与交接 ---

def _save_multi_checkpoint(model, enc, bundle, item_ids, cfg, path: Path,
                           tower_kind: str = "multi_interest") -> None:
    import hashlib
    texts = [resource_text(r) for r in
             sorted(bundle.resources, key=lambda x: x.resource_id)]
    fingerprint = hashlib.sha256("".join(sorted(texts)).encode("utf-8")).hexdigest()[:16]
    ckpt = {
        "student_tower": model.student_tower.state_dict(),
        "item_tower": model.item_tower.state_dict(),
        "in_dim": model.in_dim,
        "out_dim": model.out_dim,
        "encoder_version": enc.version,
        "corpus_fingerprint": fingerprint,
        "item_ids": item_ids,
        "model_name": ("semantic_two_tower" if tower_kind == "deterministic"
                       else f"semantic_{tower_kind}_two_tower"),
        "tower_kind": tower_kind,
        "config": {
            "recall_embed_dim": cfg.recall_embed_dim,
            "recall_hidden_dim": cfg.recall_hidden_dim,
            "quality_w_semantic": cfg.quality_w_semantic,
            "quality_w_rating": cfg.quality_w_rating,
            "quality_w_popularity": cfg.quality_w_popularity,
            "top_n": cfg.top_n,
        },
    }
    if tower_kind == "multi_interest":
        ckpt["multi_interest_k"] = cfg.multi_interest_k
        ckpt["config"].update({
            "multi_interest_k": cfg.multi_interest_k,
            "multi_interest_diversity_weight": cfg.multi_interest_diversity_weight,
            "multi_interest_head_temperature": cfg.multi_interest_head_temperature,
        })
    torch.save(ckpt, str(path))


def test_load_model_restores_multi_interest_checkpoint(tmp_path):
    model, enc, bundle, _, item_ids, cfg = _trained_multi()
    path = tmp_path / "semantic_recall.pt"
    _save_multi_checkpoint(model, enc, bundle, item_ids, cfg, path)

    load_cfg = _cfg(model_dir=str(tmp_path))
    loaded, loaded_enc, ckpt = load_model(load_cfg, bundle, str(path))
    assert isinstance(loaded, MultiInterestTwoTower)
    assert loaded.num_interests == cfg.multi_interest_k
    assert ckpt["tower_kind"] == "multi_interest"

    texts = [resource_text(r) for r in
             sorted(bundle.resources, key=lambda x: x.resource_id)]
    prepare_item_matrix(model, enc, texts)
    prepare_item_matrix(loaded, loaded_enc, texts)
    histories = [[0, 1], [4, 5]]
    a = score_users(model, enc, [], history_items=histories)
    b = score_users(loaded, loaded_enc, [], history_items=histories)
    assert np.allclose(a, b, atol=1e-6)

    result = infer_batch(loaded, loaded_enc, bundle, cfg, item_ids=item_ids)
    assert set(result.recommendations) == {u.user_id for u in bundle.users}


def test_load_model_still_rejects_gaussian_checkpoint(tmp_path):
    model, enc, bundle, _, item_ids, cfg = _trained_multi()
    path = tmp_path / "gaussian.pt"
    _save_multi_checkpoint(model, enc, bundle, item_ids, cfg, path,
                           tower_kind="gaussian")
    with pytest.raises(SystemExit, match="gaussian"):
        load_model(_cfg(model_dir=str(tmp_path)), bundle, str(path))


# --- 生产化：历史去重、可解释、可度量、灰度与回滚 ---

def test_select_history_ids_keeps_latest_unique_and_bounded():
    assert select_history_ids([1, 2, 1, 3, 2], 3, dedup=True) == [1, 3, 2]
    assert select_history_ids([1, 2, 1, 3, 2], 3, dedup=False) == [1, 3, 2]
    assert select_history_ids([1, 2, 3], 2, dedup=True) == [2, 3]
    assert select_history_ids([], 5) == []


def test_build_examples_dedups_history_items_when_enabled():
    rows = []
    ts = 1
    # 用户先反复看 10，再看 110、20：去重后历史应只保留 [10, 110, 20]
    for item in (10, 10, 10, 110, 20, 30):
        ts += 1
        rows.append((1, item, ts))
    bundle = _bundle(rows)
    item_ids = sorted(r.resource_id for r in bundle.resources)
    item_index = {item: i for i, item in enumerate(item_ids)}
    ex = build_examples(build_interactions(bundle), item_index,
                        max_need_items=10, mode="last_prefix", dedup_history=True)
    assert len(ex) == 1
    idx_to_id = {v: k for k, v in item_index.items()}
    hist_ids = [idx_to_id[h] for h in ex.history_items[0]]
    assert hist_ids == [10, 110, 20]
    ex_nodedup = build_examples(build_interactions(bundle), item_index,
                                max_need_items=10, mode="last_prefix",
                                dedup_history=False)
    assert len(ex_nodedup.history_items[0]) == 5


def test_multi_interest_inference_generates_aligned_reasons():
    model, enc, _, _, item_ids, cfg = _trained_multi(cfg=_cfg(top_n=3))
    bundle = _infer_bundle()
    result = infer_batch(model, enc, bundle, cfg, item_ids=item_ids)
    assert all(len(rec.item_ids) == 3 for rec in result.recommendations.values())
    assert reason_coverage(result) > 0.0
    for rec in result.recommendations.values():
        assert len(rec.reasons) == len(rec.item_ids)
        assert all(r for r in rec.reasons)
    reasons = [r for rec in result.recommendations.values() for r in rec.reasons]
    assert any("兴趣方向" in r for r in reasons)
    assert any("课程" in r or "资源" in r for r in reasons)


def test_deterministic_inference_also_generates_reasons():
    cfg = _cfg(tower_kind="deterministic", top_n=2)
    model, enc, _, _, item_ids, _ = _trained_multi(cfg=cfg)
    bundle = _infer_bundle()
    result = infer_batch(model, enc, bundle, cfg, item_ids=item_ids)
    assert all(len(rec.item_ids) == 2 for rec in result.recommendations.values())
    for rec in result.recommendations.values():
        assert len(rec.reasons) == len(rec.item_ids)
        assert all(r for r in rec.reasons)
    reasons = [r for rec in result.recommendations.values() for r in rec.reasons]
    assert any("与你学过的" in r for r in reasons)


def test_write_handoff_writes_reasons_aligned_with_main(tmp_path):
    from contracts.v1.validate import validate_envelope, validate_recommendations
    model, enc, _, _, item_ids, cfg = _trained_multi(cfg=_cfg(top_n=2))
    result = infer_batch(model, enc, _infer_bundle(), cfg, item_ids=item_ids)
    main = tmp_path / "recommendations.json"
    env = tmp_path / "recommendations.meta.json"
    write_handoff(result, str(main), str(env), {"contract_version": 1})
    assert validate_recommendations(str(main)) == []
    assert validate_envelope(str(env), json.loads(main.read_text("utf-8"))) == []
    payload = json.loads(main.read_text("utf-8"))
    env_payload = json.loads(env.read_text("utf-8"))
    assert set(env_payload["reasons"]) == set(payload)
    for uid, items in payload.items():
        assert len(env_payload["reasons"][uid]) == len(items)
        assert all(env_payload["reasons"][uid])


def test_catalog_diversity_and_interest_usage_metrics():
    model, enc, bundle, split, item_ids, cfg = _trained_multi()
    metrics = evaluate_catalog_diversity(model, enc, bundle, split, item_ids, cfg,
                                         top_k=2)
    assert metrics["n_users"] > 0
    assert metrics["top_k"] == 2
    assert 0.0 <= metrics["category_entropy_mean"] <= 1.0 + 1e-9
    assert 0.0 <= metrics["catalog_coverage"] <= 1.0 + 1e-9
    assert metrics["effective_heads"] >= 1
    assert sum(metrics["head_usage_share"]) == pytest.approx(1.0, abs=1e-6)


def test_collect_interest_diagnostics_reports_non_collapse_or_finite():
    model, enc, bundle, _, item_ids, cfg = _trained_multi()
    diag = collect_interest_diagnostics(model, enc, bundle, item_ids, cfg)
    assert set(diag) >= {"pairwise_cosine_mean", "attn_entropy_mean"}
    assert -1.0 <= diag["pairwise_cosine_mean"] <= 1.0 + 1e-9
    assert diag["attn_entropy_mean"] >= 0.0


def test_rollout_bucketing_is_stable_and_boundary_exact():
    users = list(range(1, 501))
    assert assign_rollout_users(users, 0, seed=0) == set()
    assert assign_rollout_users(users, 100, seed=0) == set(users)
    picked = assign_rollout_users(users, 20, seed=7)
    again = assign_rollout_users(users, 20, seed=7)
    assert picked == again
    assert 0.1 < len(picked) / len(users) < 0.3
    assert all(0.0 <= rollout_bucket_fraction(u, 7) < 1.0 for u in users[:20])


def test_merge_batch_results_combines_disjoint_users_and_rejects_overlap():
    model, enc, bundle, _, item_ids, cfg = _trained_multi(cfg=_cfg(top_n=1))
    a = infer_batch(model, enc, bundle, cfg, item_ids=item_ids, target_users=[1, 2])
    b = infer_batch(model, enc, bundle, cfg, item_ids=item_ids, target_users=[3, 4])
    merged = merge_batch_results(a, b)
    assert set(merged.recommendations) == {1, 2, 3, 4}
    assert merged.model_usage == {"multi_interest": 2, "deterministic": 2}
    with pytest.raises(ValueError, match="重复用户"):
        merge_batch_results(a, a)


def test_config_validates_rollout_bounds():
    with pytest.raises(ValueError, match="rollout_percent"):
        EngineConfig(multi_interest_rollout_percent=101).validate()
    with pytest.raises(ValueError, match="rollout_percent"):
        EngineConfig(multi_interest_rollout_percent=-1).validate()
    with pytest.raises(ValueError, match="rollout_seed"):
        EngineConfig(multi_interest_rollout_seed=-1).validate()


def test_envelope_validator_checks_rollout_and_multi_interest_fields(tmp_path):
    from contracts.v1.validate import validate_envelope
    bad = tmp_path / "bad.meta.json"
    bad.write_text(json.dumps({
        "contract_version": 1,
        "model": {"name": "x", "multi_interest_k": 0},
        "rollout": {"mode": "canary", "percent": 120},
        "diagnostics": [],
    }), encoding="utf-8")
    errors = validate_envelope(str(bad))
    assert any("multi_interest_k" in e for e in errors)
    assert any("rollout.percent" in e for e in errors)
    assert any("diagnostics" in e for e in errors)


def test_run_batch_infer_cli_canary_rollout_end_to_end(tmp_path):
    """端到端：多兴趣 + 50% 灰度回退 + 解释对齐 + 诊断/摘要 + 契约校验。"""
    import os
    import subprocess
    import sys
    from engine.data.io import load_bundle, save_bundle
    from engine.data.schema import Rating
    from engine.features.encoder import build_encoder
    from contracts.v1.validate import validate_envelope, validate_recommendations

    root = Path(__file__).resolve().parents[1]
    fixture = _infer_bundle()
    fixture.ratings.append(Rating(user_id=1, resource_id=10, score=5, ts=1001))
    save_bundle(fixture, str(tmp_path / "dataset" / "sim"))
    bundle = load_bundle(str(tmp_path / "dataset" / "sim"))
    item_ids = sorted(r.resource_id for r in bundle.resources)
    texts = {r.resource_id: resource_text(r) for r in bundle.resources}
    interactions = build_interactions(bundle)

    cfg_det = EngineConfig(
        data_source="sim", seed=42, recall_epochs=2, recall_batch_size=4,
        model_dir=str(tmp_path / "model" / "deterministic"))
    cfg_mi = EngineConfig(
        data_source="sim", seed=42, recall_epochs=2, recall_batch_size=4,
        model_dir=str(tmp_path / "model" / "multi_interest"),
        tower_kind="multi_interest", multi_interest_k=4)
    for cfg, kind in ((cfg_det, "deterministic"), (cfg_mi, "multi_interest")):
        enc = build_encoder(cfg)
        model = train_tower(enc, interactions, item_ids, cfg,
                            kind=kind, item_texts=texts)
        path = tmp_path / "model" / kind / "semantic_recall.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_multi_checkpoint(model, enc, bundle, item_ids, cfg, path,
                               tower_kind=kind)

    out_dir = tmp_path / "out"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(root / "src"), env.get("PYTHONPATH", "")])
    cmd = [
        sys.executable, "-m", "scripts.run_batch_infer",
        "--data-source", "sim",
        "--model-dir", str(tmp_path / "model" / "multi_interest"),
        "--fallback-model-dir", str(tmp_path / "model" / "deterministic"),
        "--out-dir", str(out_dir),
        "--top-n", "2", "--rollout-percent", "50", "--rollout-seed", "7",
    ]
    proc = subprocess.run(cmd, cwd=str(tmp_path), env=env,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    main_path = out_dir / "recommendations.json"
    env_path = out_dir / "recommendations.meta.json"
    summary_path = out_dir / "run_summary.json"
    assert main_path.is_file() and env_path.is_file() and summary_path.is_file()
    payload = json.loads(main_path.read_text("utf-8"))
    meta = json.loads(env_path.read_text("utf-8"))
    summary = json.loads(summary_path.read_text("utf-8"))
    assert validate_recommendations(str(main_path)) == []
    assert validate_envelope(str(env_path), payload) == []
    assert meta["rollout"]["mode"] == "canary"
    assert meta["rollout"]["percent"] == 50.0
    assert meta["rollout"]["primary_users"] + meta["rollout"]["fallback_users"] == 4
    assert set(meta["reasons"]) == set(payload)
    for uid, items in payload.items():
        assert len(meta["reasons"][uid]) == len(items)
        assert all(meta["reasons"][uid])
    assert meta["diagnostics"]["reason_coverage"] == 1.0
    assert summary["contract_validation"] == "passed"
    assert sum(summary["model_usage"].values()) == 4
    assert "offline" in meta["diagnostics"] or "interest" in meta["diagnostics"]
