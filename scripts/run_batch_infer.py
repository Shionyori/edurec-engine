"""批量推理入口：产出对齐 platform 契约的推荐结果。

用法：
    python -m scripts.run_batch_infer --data-source mooccube
    python -m scripts.run_batch_infer --data-source platform --snapshot-dir <dir>

产出（`docs/contracts/platform-contract.md` 方向 B）：
    model/recommendations.json        主文件，{平台 user_id: [平台 resource_id, …]}
    model/recommendations.meta.json   旁挂信封（分数、模型标识、快照 run_id），可选
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from engine.config import EngineConfig
from engine.data.io import load_bundle
from engine.data.mooccube import load as load_mooccube
from engine.data.platform import load as load_platform
from engine.features.encoder import build_encoder, resource_text
from engine.models.recall.multi_interest import MultiInterestTwoTower
from engine.models.recall.semantic import TwoTowerSemantic
from engine.pipeline.diagnostics import (
    collect_interest_diagnostics, reason_coverage,
)
from engine.pipeline.infer_batch import (
    BatchResult, infer_batch, write_handoff,
)
from engine.pipeline.rollout import assign_rollout_users, merge_batch_results

RECALL_CKPT = "semantic_recall.pt"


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


def load_model(cfg: EngineConfig, bundle, checkpoint_path: str):
    """从 checkpoint 恢复编码器与双塔。

    编码器是统计型的（IDF 来自语料），因此必须用**同一份资源语料**重新拟合；
    再用 checkpoint 里的 `encoder_version` 校验一致性——版本里含语料指纹，
    换了语料或改了 n-gram 参数都会不匹配，此时应当明确报错而不是给出错误推荐。
    """
    if not os.path.isfile(checkpoint_path):
        raise SystemExit(f"找不到模型文件 {checkpoint_path}，请先运行 "
                         f"`python -m scripts.train_semantic`")
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    # 高斯塔（阶段二）学生塔输入多一维（历史长度），权重形状与确定性塔不同，
    # 且默认不启用；仍然明确拒绝，避免误加载后静默打出错误分数。
    # 多峰多兴趣塔（阶段三）有独立的学生塔结构，这里按 checkpoint 类型恢复。
    tower_kind = ckpt.get("tower_kind", "deterministic")
    if tower_kind == "gaussian":
        raise SystemExit(
            f"当前批量推理不支持 tower_kind={tower_kind!r} 的 checkpoint。\n"
            "高斯双塔（阶段二）已实现并评测，但默认不启用；"
            "如需推理，请先用 --tower-kind deterministic 或 multi_interest 重新训练，"
            "或为 run_batch_infer 补齐高斯塔的批量打分入口。")
    if tower_kind not in ("deterministic", "multi_interest"):
        raise SystemExit(
            f"未知的 tower_kind={tower_kind!r}，无法安全恢复 checkpoint。")

    item_texts = [resource_text(r) for r in
                  sorted(bundle.resources, key=lambda x: x.resource_id)]
    encoder = build_encoder(cfg)
    encoder.fit(item_texts)

    expect = ckpt.get("encoder_version")
    if expect and encoder.version != expect:
        raise SystemExit(
            "编码器与训练时不一致，推荐结果不可信：\n"
            f"  训练时: {expect}\n"
            f"  当前  : {encoder.version}\n"
            "（encoder_* 参数变了；请用同一份配置重新训练）")

    # 编码器的 IDF 权重来自语料，因此还要确认资源数据本身没换。
    # 只比 encoder_version 是不够的：它反映的是参数，不反映语料。
    expect_corpus = ckpt.get("corpus_fingerprint")
    if expect_corpus:
        import hashlib
        current = hashlib.sha256(
            "".join(sorted(item_texts)).encode("utf-8")).hexdigest()[:16]
        if current != expect_corpus:
            raise SystemExit(
                "资源语料与训练时不一致，推荐结果不可信：\n"
                f"  训练时指纹: {expect_corpus}\n"
                f"  当前指纹  : {current}\n"
                "（换了数据集或资源内容变了；请用同一份数据重新训练）")

    # 优先使用 checkpoint 自带的模型结构参数，避免推理端默认配置与训练时不同
    # 导致 state_dict 形状不匹配或注意力温度被悄悄改成别的值。
    saved_cfg = ckpt.get("config") or {}
    hidden = int(saved_cfg.get("recall_hidden_dim", cfg.recall_hidden_dim))
    in_dim = int(ckpt["in_dim"])
    out_dim = int(ckpt["out_dim"])
    if tower_kind == "multi_interest":
        model = MultiInterestTwoTower(
            in_dim=in_dim, out_dim=out_dim, hidden=hidden,
            dropout=cfg.recall_dropout, temperature=cfg.recall_temperature,
            num_interests=int(ckpt.get(
                "multi_interest_k",
                saved_cfg.get("multi_interest_k", cfg.multi_interest_k))),
            diversity_weight=float(saved_cfg.get(
                "multi_interest_diversity_weight",
                cfg.multi_interest_diversity_weight)),
            head_temperature=float(saved_cfg.get(
                "multi_interest_head_temperature",
                cfg.multi_interest_head_temperature)))
    else:
        model = TwoTowerSemantic(in_dim=in_dim, out_dim=out_dim, hidden=hidden,
                                 dropout=cfg.recall_dropout,
                                 temperature=cfg.recall_temperature)
    model.student_tower.load_state_dict(ckpt["student_tower"])
    model.item_tower.load_state_dict(ckpt["item_tower"])
    model.tower_kind = tower_kind
    model.eval()
    return model, encoder, ckpt


def _model_meta(ckpt: dict, encoder, cfg: EngineConfig) -> dict:
    """从 checkpoint 生成信封里的模型标识（含多兴趣 K）。"""
    meta = {"name": ckpt.get("model_name", "semantic_two_tower"),
            "version": "v1",
            "encoder": encoder.version}
    if ckpt.get("tower_kind") == "multi_interest":
        meta["multi_interest_k"] = int(ckpt.get(
            "multi_interest_k",
            (ckpt.get("config") or {}).get("multi_interest_k",
                                           cfg.multi_interest_k)))
    return meta


def _method_meta(ckpt: dict) -> dict:
    return {
        "recall": ("multi_interest_two_tower"
                   if ckpt.get("tower_kind") == "multi_interest"
                   else "semantic_two_tower"),
        "rank": "quality_fusion",
        "rerank": "seen_filter + top_n",
    }


def _read_offline_metrics(model_dir: str) -> dict:
    """读取训练阶段写出的 metrics_semantic.json（若存在），供运行摘要/信封引用。"""
    path = os.path.join(model_dir, "metrics_semantic.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def _write_json_atomic(path: str, payload: dict) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    # 不设默认值：产物会被 platform 导入，数据源错选会造成「导入成功但推荐没变化」。
    # 也可用 ENGINE_DATA_SOURCE / ENGINE_SNAPSHOT_DIR。
    ap.add_argument("--data-source", default=None,
                    choices=["mooccube", "sim", "platform"])
    ap.add_argument("--snapshot-dir", default="")
    ap.add_argument("--model-dir", default="",
                    help="模型目录（默认 model/；相对当前工作目录）")
    ap.add_argument("--top-n", type=int, default=None)
    ap.add_argument("--out-dir", default="",
                    help="产物目录（默认 model/；相对当前工作目录）")
    ap.add_argument("--no-envelope", action="store_true",
                    help="不写旁挂信封（主文件不受影响）")
    ap.add_argument("--rollout-percent", type=float, default=None,
                    help="多兴趣用户级灰度比例 0-100（<100 时需要 --fallback-model-dir）")
    ap.add_argument("--rollout-seed", type=int, default=None,
                    help="用户分桶稳定种子（默认 0）")
    ap.add_argument("--fallback-model-dir", default="",
                    help="灰度/回滚时的回退模型目录（通常是 deterministic 模型目录）")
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
    if args.top_n is not None:
        cfg.top_n = args.top_n
    if args.rollout_percent is not None:
        cfg.multi_interest_rollout_percent = args.rollout_percent
    if args.rollout_seed is not None:
        cfg.multi_interest_rollout_seed = args.rollout_seed
    cfg.validate()

    t0 = time.time()
    bundle = load_data(cfg)
    print(f"[data] {cfg.data_source}: 用户 {len(bundle.users)} "
          f"资源 {len(bundle.resources)} 行为 {len(bundle.behaviors)} "
          f"({time.time() - t0:.1f}s)")

    t_start = time.time()
    model, encoder, ckpt = load_model(cfg, bundle,
                                      os.path.join(cfg.model_dir, RECALL_CKPT))
    primary_kind = ckpt.get("tower_kind", "deterministic")
    primary_meta = _model_meta(ckpt, encoder, cfg)
    primary_item_ids = ckpt.get("item_ids") or sorted(
        r.resource_id for r in bundle.resources)

    rollout_percent = float(cfg.multi_interest_rollout_percent)
    rollout_seed = int(cfg.multi_interest_rollout_seed)
    fallback_dir = (args.fallback_model_dir
                    or os.environ.get("ENGINE_FALLBACK_MODEL_DIR", ""))
    targets = sorted(u.user_id for u in bundle.users)
    fallback_meta = None
    fallback_item_ids = []
    rollout_meta = {
        "mode": "full",
        "percent": 100.0 if rollout_percent >= 100 else rollout_percent,
        "seed": rollout_seed,
        "primary_model": primary_meta["name"],
        "fallback_model": None,
    }

    if primary_kind != "multi_interest" and rollout_percent < 100.0:
        raise SystemExit("--rollout-percent < 100 只支持主模型为 multi_interest 的 checkpoint")

    active_ckpt = ckpt
    active_dir = cfg.model_dir
    if primary_kind == "multi_interest" and rollout_percent < 100.0:
        if not fallback_dir:
            raise SystemExit(
                "多兴趣灰度/回滚需要 --fallback-model-dir（或 ENGINE_FALLBACK_MODEL_DIR）指定确定性模型目录")
        fallback_path = os.path.join(fallback_dir, RECALL_CKPT)
        if not os.path.isfile(fallback_path):
            raise SystemExit(
                f"回退模型不存在: {fallback_path}；先用 --tower-kind deterministic 训练")
        fallback_cfg = copy.copy(cfg)
        fallback_cfg.model_dir = fallback_dir
        fallback_model, fallback_encoder, fallback_ckpt = load_model(
            fallback_cfg, bundle, fallback_path)
        fallback_meta = _model_meta(fallback_ckpt, fallback_encoder, fallback_cfg)
        fallback_item_ids = fallback_ckpt.get("item_ids") or sorted(
            r.resource_id for r in bundle.resources)
        rollout_meta.update({
            "fallback_model": fallback_meta["name"],
            "percent": rollout_percent,
        })

        if rollout_percent <= 0.0:
            # percent=0 等价于全量回退（回滚到确定性模型）
            t0 = time.time()
            result = infer_batch(fallback_model, fallback_encoder, bundle, cfg,
                                 item_ids=fallback_item_ids)
            rollout_meta["mode"] = "fallback"
            rollout_meta["primary_users"] = 0
            rollout_meta["fallback_users"] = len(result.recommendations)
            active_ckpt = fallback_ckpt
            active_dir = fallback_dir
            usage = {"multi_interest": 0,
                     "deterministic": len(result.recommendations)}
            model_for_diagnostics = None
        else:
            multi_users = assign_rollout_users(targets, rollout_percent, rollout_seed)
            fallback_users = set(targets) - multi_users
            t0 = time.time()
            primary_result = (infer_batch(
                model, encoder, bundle, cfg, item_ids=primary_item_ids,
                target_users=sorted(multi_users)) if multi_users else
                BatchResult(n_items=len(primary_item_ids)))
            fallback_result = (infer_batch(
                fallback_model, fallback_encoder, bundle, cfg,
                item_ids=fallback_item_ids,
                target_users=sorted(fallback_users)) if fallback_users else
                BatchResult(n_items=len(fallback_item_ids)))
            result = merge_batch_results(primary_result, fallback_result)
            rollout_meta["mode"] = "canary"
            rollout_meta["primary_users"] = len(multi_users)
            rollout_meta["fallback_users"] = len(fallback_users)
            usage = result.model_usage
            model_for_diagnostics = model
    else:
        # 推理用「已知的全部历史」（要预测的是未来）；不传 split，因此不会只看训练期
        t0 = time.time()
        result = infer_batch(model, encoder, bundle, cfg,
                             item_ids=primary_item_ids)
        usage = result.model_usage or {
            ("multi_interest" if primary_kind == "multi_interest"
             else "deterministic"): len(result.recommendations)}
        model_for_diagnostics = model if primary_kind == "multi_interest" else None
        rollout_meta["primary_users"] = len(result.recommendations)
        rollout_meta["fallback_users"] = 0
        active_ckpt = ckpt

    print(f"[infer] {time.time() - t0:.1f}s  覆盖 {len(result.recommendations)} 用户 "
          f"（其中冷启动 {result.cold_start_users}）  模型分流 {usage}")

    # 运行期诊断与离线指标摘要（可度量 / 可运维）
    interest_diag = {}
    if model_for_diagnostics is not None and rollout_percent > 0:
        interest_diag = collect_interest_diagnostics(
            model_for_diagnostics, encoder, bundle, primary_item_ids, cfg)
    offline_raw = _read_offline_metrics(active_dir)
    offline = {}
    if offline_raw:
        offline = {
            "semantic": offline_raw.get("semantic_two_tower", {}),
            "diversity": offline_raw.get("recommendation_diversity", {}),
            "interest": offline_raw.get("interest_diagnostics", {}),
        }
        if not interest_diag and offline_raw.get("interest_diagnostics"):
            interest_diag = dict(offline_raw["interest_diagnostics"])
    rc = reason_coverage(result)
    diagnostics = {
        "reason_coverage": round(rc, 6),
        "model_usage": usage,
        "interest": {k: round(float(v), 6) for k, v in interest_diag.items()},
    }
    if offline:
        diagnostics["offline"] = offline

    out_dir = args.out_dir or cfg.model_dir
    out_path = os.path.join(out_dir, "recommendations.json")
    envelope_path = os.path.join(out_dir, "recommendations.meta.json")
    summary_path = os.path.join(out_dir, "run_summary.json")
    now = int(time.time())
    run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    model_meta = (fallback_meta if rollout_meta["mode"] == "fallback"
                  else primary_meta)
    method = _method_meta(active_ckpt)
    envelope = {
        "contract_version": 1,
        "generated_at": now,
        "run_id": run_id,
        "model": model_meta,
        "method": method,
        "rollout": rollout_meta,
        "diagnostics": diagnostics,
        "top_n": cfg.top_n,
        "users_count": len(result.recommendations),
        "cold_start_users": result.cold_start_users,
        "quality_weights": {"semantic": cfg.quality_w_semantic,
                            "rating": cfg.quality_w_rating,
                            "popularity": cfg.quality_w_popularity},
    }
    snap = cfg.snapshot_dir or (cfg.mooccube_dir if cfg.data_source == "mooccube" else "")
    snapshot_run_id = (os.path.basename(os.path.normpath(snap)) if snap else "")
    if snapshot_run_id:
        envelope["snapshot_run_id"] = snapshot_run_id

    write_handoff(result, out_path,
                  None if args.no_envelope else envelope_path,
                  envelope)

    # 出口自检：主文件 + 信封都跑 contracts/v1 校验器（不用 assert，-O 下也不会消失）。
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from contracts.v1.validate import validate_envelope, validate_recommendations
    errors = validate_recommendations(out_path)
    payload = json.loads(open(out_path, encoding="utf-8").read())
    if not args.no_envelope:
        errors += validate_envelope(envelope_path, payload)
    if errors:
        for err in errors[:20]:
            print(f"[check] 违规: {err}", file=sys.stderr)
        raise SystemExit(
            "推荐产物不符合 contracts/v1，已拒绝交付（文件保留供排查）")

    summary = {
        "contract_version": 1,
        "run_id": run_id,
        "generated_at": now,
        "data_source": cfg.data_source,
        "snapshot_run_id": snapshot_run_id,
        "model": model_meta,
        "method": method,
        "rollout": rollout_meta,
        "top_n": cfg.top_n,
        "users_count": len(result.recommendations),
        "cold_start_users": result.cold_start_users,
        "model_usage": usage,
        "diagnostics": diagnostics,
        "contract_validation": "passed",
        "duration_seconds": round(time.time() - t_start, 3),
    }
    _write_json_atomic(summary_path, summary)

    n_empty = sum(1 for v in payload.values() if not v)
    print(f"[out] {out_path}")
    if not args.no_envelope:
        print(f"[out] {envelope_path}")
    print(f"[out] {summary_path}")
    print(f"[check] 用户 {len(payload)}  空列表 {n_empty}  "
          f"平均条数 {np.mean([len(v) for v in payload.values()]):.1f}  "
          f"解释覆盖 {rc:.1%}")


if __name__ == "__main__":
    main()
