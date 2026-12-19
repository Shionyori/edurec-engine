"""阶段一训练与评估入口：语义双塔召回。

用法：
    python -m scripts.train_semantic --data-source mooccube
    python -m scripts.train_semantic --data-source sim --epochs 3

产出：
    model/semantic_recall.pt        双塔权重 + 编码器版本 + 配置摘要
    model/metrics_semantic.json     本次评估指标（含三条对照基线）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from engine.config import EngineConfig
from engine.data.io import load_bundle
from engine.data.mooccube import load as load_mooccube
from engine.data.platform import load as load_platform
from engine.features.encoder import build_encoder, resource_text
from engine.models.recall.trainer import (
    build_history_index_tensor, build_interactions, prepare_item_matrix,
    select_history_ids, train_tower,
)
from engine.pipeline.recall_pipeline import (
    evaluate_catalog_diversity, evaluate_popularity_sampled, evaluate_sampled,
    evaluate_text_similarity_sampled, need_text_from, split_user_interactions,
)


def load_data(cfg: EngineConfig):
    if cfg.data_source == "mooccube":
        return load_mooccube(cfg.mooccube_config())
    if cfg.data_source == "platform":
        if not cfg.snapshot_dir:
            raise SystemExit("--data-source platform 需要 --snapshot-dir 指定快照目录")
        return load_platform(cfg.snapshot_dir)
    if cfg.data_source == "sim":
        return load_bundle(os.path.join(cfg.data_dir, "sim"))
    raise SystemExit(f"未知的数据源: {cfg.data_source}")


def main() -> None:
    ap = argparse.ArgumentParser()
    # 不设默认值：数据源错选会造成白跑或错误交付；也可用 ENGINE_DATA_SOURCE。
    ap.add_argument("--data-source", default=None,
                    choices=["mooccube", "sim", "platform"])
    ap.add_argument("--snapshot-dir", default="")
    ap.add_argument("--model-dir", default="",
                    help="模型目录（默认 model/；相对当前工作目录）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tower-kind", default=None,
                    choices=["deterministic", "gaussian", "multi_interest"],
                    help="deterministic=阶段一（默认）；gaussian=阶段二概率式表示；"
                         "multi_interest=阶段三多峰多兴趣表示")
    ap.add_argument("--multi-interest-k", type=int, default=None,
                    help="多峰多兴趣模型的兴趣峰数 K（仅 --tower-kind multi_interest 生效）")
    ap.add_argument("--multi-interest-diversity", type=float, default=None,
                    help="多兴趣头两两余弦平方正则权重（默认 1.0）")
    ap.add_argument("--multi-interest-temperature", type=float, default=None,
                    help="多兴趣注意力打分温度（默认 0.1）")
    ap.add_argument("--sample-mode", default=None,
                    choices=["last_prefix", "all_prefixes"])
    ap.add_argument("--negatives", type=int, default=None,
                    help="评估时每用户采样的负样本数（0 = 全量候选）")
    ap.add_argument("--sparse-tail", type=int, default=None,
                    help="额外跑一次「历史稀疏」评估（训练期只保留最近 N 条交互）")
    ap.add_argument("--no-baselines", action="store_true",
                    help="跳过纯文本相似度与热门基线（省时间）")
    args = ap.parse_args()

    data_source = args.data_source or os.environ.get("ENGINE_DATA_SOURCE")
    if not data_source:
        ap.error("必须指定 --data-source（或设置 ENGINE_DATA_SOURCE）")
    snapshot_dir = args.snapshot_dir or os.environ.get("ENGINE_SNAPSHOT_DIR", "")
    if snapshot_dir:
        args.snapshot_dir = snapshot_dir

    cfg = EngineConfig(data_source=data_source)
    if args.snapshot_dir:
        cfg.snapshot_dir = args.snapshot_dir
    if args.model_dir:
        cfg.model_dir = args.model_dir
    if args.epochs is not None:
        cfg.recall_epochs = args.epochs
    if args.tower_kind is not None:
        cfg.tower_kind = args.tower_kind
    if args.multi_interest_k is not None:
        cfg.multi_interest_k = args.multi_interest_k
    if args.multi_interest_diversity is not None:
        cfg.multi_interest_diversity_weight = args.multi_interest_diversity
    if args.multi_interest_temperature is not None:
        cfg.multi_interest_head_temperature = args.multi_interest_temperature
    if args.sample_mode is not None:
        cfg.recall_sample_mode = args.sample_mode
    if args.negatives is not None:
        cfg.eval_n_negatives = args.negatives
    cfg.validate()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    t0 = time.time()
    bundle = load_data(cfg)
    print(f"[data] {cfg.data_source}: 用户 {len(bundle.users)} "
          f"资源 {len(bundle.resources)} 行为 {len(bundle.behaviors)} "
          f"({time.time() - t0:.1f}s)")

    interactions = build_interactions(bundle)
    split = split_user_interactions(interactions, cfg.train_ratio, cfg.val_ratio)
    train_ints = [it for acts in split.train.values() for it in acts]
    item_ids = sorted(r.resource_id for r in bundle.resources)
    print(f"[split] 训练用户 {len(split.train)} 训练交互 {len(train_ints)}")

    encoder = build_encoder(cfg)
    # 资源语料取自完整 bundle，而不是只取训练期交互里出现过的资源：否则
    # 只在验证/测试期出现的资源会以空文本参与训练，且训练/推理语料指纹不一致。
    item_texts = {r.resource_id: resource_text(r) for r in bundle.resources}
    t0 = time.time()
    model = train_tower(encoder, train_ints, item_ids, cfg, item_texts=item_texts)
    print(f"[train:{cfg.tower_kind}] {time.time() - t0:.1f}s  "
          f"loss {model.loss_history[0]:.4f} -> {model.loss_history[-1]:.4f}")

    n_neg = cfg.eval_n_negatives
    report: dict = {
        "data_source": cfg.data_source,
        "encoder": encoder.version,
        "model": {"name": f"semantic_{cfg.tower_kind}_two_tower", "version": "v1"},
        "tower_kind": cfg.tower_kind,
        "loss_history": model.loss_history,
        "eval_n_negatives": n_neg,
        "sample_mode": cfg.recall_sample_mode,
    }

    # 概率式表示必须附带不确定性诊断：方差没有区分度时，W₂ 的协方差项等于常数，
    # 这个扩展就不成立（MOOCCube 上实测正是如此，见 gaussian.py 顶部结论）。
    if cfg.tower_kind == "gaussian":
        item_texts = [resource_text(r) for r in
                      sorted(bundle.resources, key=lambda x: x.resource_id)]
        prepare_item_matrix(model, encoder, item_texts)
        need_texts, hist_lens = [], []
        for user, acts in split.test.items():
            history = split.train.get(user, [])
            if history and acts:
                need_texts.append(need_text_from(history, cfg.recall_max_need_items))
                hist_lens.append(min(len(history), cfg.recall_max_need_items))
        report["uncertainty"] = model.uncertainty_report(
            torch.tensor(encoder.encode(need_texts), dtype=torch.float32),
            hist_lens,
            torch.tensor(encoder.encode(item_texts), dtype=torch.float32))

    # 多兴趣扩展需要确认「K 个头确实分成了多个峰」，而不是塌缩成同义向量。
    if cfg.tower_kind == "multi_interest":
        item_texts = [resource_text(r) for r in
                      sorted(bundle.resources, key=lambda x: x.resource_id)]
        prepare_item_matrix(model, encoder, item_texts)
        item_index = {item: i for i, item in enumerate(item_ids)}
        histories = []
        for user, acts in split.test.items():
            history = split.train.get(user, [])
            if not history or not acts:
                continue
            ordered = sorted(history, key=lambda x: (x.ts, x.item))
            raw_ids = [item_index[it.item] for it in ordered
                       if it.item in item_index]
            histories.append(select_history_ids(
                raw_ids, cfg.recall_max_need_items,
                cfg.multi_interest_dedup_history))
        if histories:
            hist_idx = build_history_index_tensor(histories)
            tokens = model.item_embs_cache[hist_idx.clamp(min=0)]
            report["interest_diagnostics"] = model.interest_report(
                tokens, hist_idx >= 0)

    t0 = time.time()
    report["semantic_two_tower"] = evaluate_sampled(
        model, encoder, bundle, split, item_ids, cfg, n_negatives=n_neg)
    report["recommendation_diversity"] = evaluate_catalog_diversity(
        model, encoder, bundle, split, item_ids, cfg, top_k=10)
    if args.sparse_tail:
        report[f"semantic_two_tower_sparse{args.sparse_tail}"] = evaluate_sampled(
            model, encoder, bundle, split, item_ids, cfg, n_negatives=n_neg,
            history_tail=args.sparse_tail)
    if not args.no_baselines:
        report["baseline_text_similarity"] = evaluate_text_similarity_sampled(
            encoder, bundle, split, item_ids, cfg, n_negatives=n_neg)
        report["baseline_popularity"] = evaluate_popularity_sampled(
            split, item_ids, cfg, n_negatives=n_neg)
        if args.sparse_tail:
            report[f"baseline_popularity_sparse{args.sparse_tail}"] = \
                evaluate_popularity_sampled(split, item_ids, cfg, n_negatives=n_neg,
                                            history_tail=args.sparse_tail)
    print(f"[eval] {time.time() - t0:.1f}s")

    print("\n=== 指标（采样候选协议）===")
    keys = [k for k in ("hitrate@5", "hitrate@10", "hitrate@20", "ndcg@10", "mrr")
            if k in report["semantic_two_tower"]]
    print(f"{'方法':<30}" + "".join(f"{k:>13}" for k in keys))
    for name in sorted(k for k in report if isinstance(report[k], dict)
                       and ("semantic" in k or "baseline" in k)):
        row = report[name]
        print(f"{name:<30}" + "".join(f"{row.get(k, float('nan')):>13.4f}" for k in keys))
    m = report["semantic_two_tower"]
    if "random_hitrate@10" in m:
        print(f"{'随机':<30}" + "".join(
            f"{m.get('random_' + k, float('nan')):>13.4f}" for k in keys))
    if "uncertainty" in report:
        print("\n=== 不确定性诊断（概率式扩展是否成立）===")
        for k, v in report["uncertainty"].items():
            print(f"  {k:20s} {v:+.4f}")
    if "interest_diagnostics" in report:
        print("\n=== 多兴趣诊断（K 个头是否分峰）===")
        for k, v in report["interest_diagnostics"].items():
            print(f"  {k:20s} {v:+.4f}")
    if "recommendation_diversity" in report:
        print("\n=== 推荐多样性 / 兴趣利用率（全量 top-10）===")
        for k, v in report["recommendation_diversity"].items():
            if isinstance(v, float):
                print(f"  {k:26s} {v:+.4f}")
            else:
                print(f"  {k:26s} {v}")

    os.makedirs(cfg.model_dir, exist_ok=True)
    # 语料指纹：编码器的 IDF 权重来自语料，换一份资源数据就会产出不同的向量。
    # 单看 encoder_version 只反映参数、不反映语料，因此这里单独存一份指纹，
    # 供推理侧校验「训练与推理用的是同一批资源」。
    corpus_fingerprint = hashlib.sha256(
        "".join(sorted(resource_text(r) for r in bundle.resources)).encode("utf-8")
    ).hexdigest()[:16]
    model_name = ("semantic_two_tower" if cfg.tower_kind == "deterministic"
                  else f"semantic_{cfg.tower_kind}_two_tower")
    checkpoint = {
        "student_tower": model.student_tower.state_dict(),
        "item_tower": model.item_tower.state_dict(),
        "in_dim": model.in_dim,
        "out_dim": model.out_dim,
        "encoder_version": encoder.version,
        "corpus_fingerprint": corpus_fingerprint,
        "item_ids": item_ids,
        "model_name": model_name,
        "tower_kind": getattr(model, "tower_kind", "deterministic"),
        "config": {
            "recall_embed_dim": cfg.recall_embed_dim,
            "recall_hidden_dim": cfg.recall_hidden_dim,
            "quality_w_semantic": cfg.quality_w_semantic,
            "quality_w_rating": cfg.quality_w_rating,
            "quality_w_popularity": cfg.quality_w_popularity,
            "top_n": cfg.top_n,
        },
    }
    if cfg.tower_kind == "multi_interest":
        checkpoint["multi_interest_k"] = cfg.multi_interest_k
        checkpoint["config"].update({
            "multi_interest_k": cfg.multi_interest_k,
            "multi_interest_diversity_weight": cfg.multi_interest_diversity_weight,
            "multi_interest_head_temperature": cfg.multi_interest_head_temperature,
        })
    torch.save(checkpoint, os.path.join(cfg.model_dir, "semantic_recall.pt"))
    with open(os.path.join(cfg.model_dir, "metrics_semantic.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[out] {cfg.model_dir}/semantic_recall.pt, metrics_semantic.json")


if __name__ == "__main__":
    main()
