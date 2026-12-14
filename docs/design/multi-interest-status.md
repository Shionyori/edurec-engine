# 多峰多兴趣召回（multi_interest）：可行性、设计与实现

> **状态：已实现、已评测，作为 `tower_kind="multi_interest"` 可选启用；默认仍为 `deterministic`。**
> 代码：`src/engine/models/recall/multi_interest.py`；测试：`tests/test_multi_interest.py`。
> 关联：[`gaussian-recall-status.md`](gaussian-recall-status.md)（阶段二负面结论）、
> [`model-design.md`](model-design.md)、根仓库 `多峰多兴趣相关研究.md`。

---

## 1. 为什么做：阶段一/阶段二的未解问题

当前主线（`deterministic`）把学生最近的行为历史**拼成一段文本 → 编码成一个向量**。
这有两个直接后果：

1. 一个学生同时喜欢数学和烹饪时，两个方向被迫压进同一个点，语义被平均；
2. 阶段二尝试用高斯分布表达「多峰/不确定」，但 MOOCCube 实测失败——方差没有区分度
   （资源侧变异系数 0.26%），说明**分布型方差**在当前拼接文本设定下不是多峰的有效载体。

多峰多兴趣换一个更贴合推荐系统的载体：**用 K 个向量表示 K 个兴趣峰**，每个历史资源
单独编码，候选资源只需命中任意一个兴趣峰即可得高分。这与 MIND（动态路由多兴趣）、
ComiRec（多头自注意力多兴趣）的思想一致，但实现为适合本项目的轻量内容式版本。

---

## 2. 可行性分析（结合仓库现状）

| 维度 | 现状 | 结论 |
|---|---|---|
| 数据信号 | 历史已逐条保存在 `behaviors`，每条资源已有标题+正文（`description`） | **可行**：不需要新数据源/新字段；历史资源本身就能提供多个兴趣峰 |
| 编码器 | 已提供逐文本 `Encoder.encode(texts)`，且资源编码可缓存/离线预计算 | **可行**：把历史从「拼文本」改成「逐条取编码」，成本可控 |
| 契约 | platform 只认 `{user_id: [resource_id,…]}` 与旁挂信封，模型可替换 | **可行**：不改主契约、不改 platform 代码；信封只是多一个模型名/`multi_interest_k` |
| 评估协议 | 已有时间序切分、1 vs N 采样候选、三条基线、防泄漏规则 | **可行**：直接复用同一协议与候选集；只需给 `score_users` 额外传历史资源下标 |
| 训练/推理链路 | `train_tower` 按 `tower_kind` 构造塔；`run_batch_infer` 按 checkpoint 恢复；`infer_batch` 全量用户 + 质量融合 + 去重 | **可行**：扩展枚举与 checkpoint 恢复分支即可；多兴趣与质量融合、冷启动兜底完全兼容 |
| 真实数据规模 | 平台真实快照（最新小快照 51 用户 / 36 资源 / 186 行为，单一类目）；MOOCCube 本地缺失；sim 2000 用户 / 500 资源 / 10 万行为 | **有条件可行**：算法与交付闭环可验证；真实大样本收益仍需等真实行为积累/更大快照 |
| 主要风险 | 兴趣头塌缩、短历史退化为单兴趣、历史缺少时间/行为类型权重 | 通过**注意力温度 + 多样性正则 + 诊断指标**缓解；短历史安全退化；更复杂建模留作后续 |

---

## 3. 设计

### 3.1 结构

```
资源文本 ──Encoder──► e_i ──ItemTower──► v_i ∈ R^d (L2 归一化)
                                             │ 离线缓存为 item_embs_cache
学生历史 [i1, i2, …, iL] ──取 v_{i_t}──► K 头注意力池化 ──► c_1 … c_K ∈ R^d
                                                         │
候选资源打分：score(u, i) = max_k <c_k, v_i>
```

关键点：

- **历史逐条编码**，不再把多门课拼成一段文本；
- **K 头注意力池化**：每个头 k 有线性注意力打分 `a_{k,t} = softmax_t(W_k v_t + b_k)`，
  兴趣向量 `c_k = normalize(Σ_t a_{k,t} v_t)`；padding（`history_idx=-1`）被 mask 掉；
- **max 打分**：`score(u,i)=max_k <c_k,v_i>`，对应「命中任一兴趣峰」；
- **安全退化**：历史只有 1 条时，所有头都等于该资源向量，退化为最相近内容；
  空历史（冷启动）仍走平台热门兜底，不进入模型；
- **质量融合不变**：语义分在 `infer_batch` 里按用户 min-max 后与评分/热度按配置权重融合，
  与阶段一同一套口径。

### 3.2 训练目标

对 batch 内每个正样本（对角线）与 in-batch 负样本、可选热门负样本：

```
logits[i, j] = max_k <c_{i,k}, v_j> / τ
L_nce = cross_entropy(logits, arange(B))
L_div = mean_{i} mean_{k≠l} cos(c_{i,k}, c_{i,l})²     （K=1 时为 0）
L = L_nce + λ_div · L_div
```

- `τ` 沿用 `recall_temperature=0.05`；
- `λ_div` 默认 `1.0`，注意力温度默认 `0.1`；
- 数据构造复用 `build_examples(..., mode=last_prefix/all_prefixes)`，并新增
  `history_items`（与 `need_texts` 对齐的历史资源下标，仍严格只用正样本之前的历史，
  防止泄漏）；
- 训练语料使用**完整 bundle 的资源文本**（`item_texts` 可选参数），避免只在验证/测试期
  出现的资源以空文本参与训练，同时保证训练/推理语料指纹一致。

### 3.3 为什么默认参数改成「温度 0.1 + 多样性 1.0」

这是实现过程中踩出来的真实坑（保留为后续经验）：

1. 初始版本用温度 `1.0`、多样性权重 `0.1`，在 sim 上训练后诊断
   `pairwise_cosine_mean = 0.9999`、注意力熵 2.82（接近 ln 20），即 **K 个头几乎完全
   重合**，实际退化成单兴趣；
2. 根因有两层：① 资源向量在 128 维空间里投影差异只有 ~0.04 量级，温度 1.0 的注意力
   接近均匀；② InfoNCE 的 `max_k` 会让一个头赢者通吃，而 `cos²` 正则在头和头完全重合
   处导数为零（驻点），权重太小无法打破对称；
3. 改为温度 `0.1` + 多样性权重 `1.0` 后，sim 上 `pairwise_cosine_mean` 降到约 `0.37`，
   注意力熵约 `1.85`，K 个头真正分峰；评测指标也从退化版提升。

### 3.4 诊断接口

`MultiInterestTwoTower.interest_report(...)`（训练入口在 `metrics_semantic.json` 中写出
`interest_diagnostics`）：

- `pairwise_cosine_mean` / `pairwise_cosine_abs_mean`：不同兴趣头之间余弦均值；接近 1 即塌缩；
- `attn_entropy_mean`：注意力分布平均熵；越低说明注意力越集中。

换数据集/调参前先看这两个数：**余弦接近 1 就说明多兴趣没有真正成立**。

### 3.5 配置与 checkpoint

`EngineConfig` 新增：

```yaml
tower_kind: multi_interest          # deterministic | gaussian | multi_interest
multi_interest_k: 4
multi_interest_head_temperature: 0.1
multi_interest_diversity_weight: 1.0
```

命令行：

```bash
python -m scripts.train_semantic --data-source sim --tower-kind multi_interest --multi-interest-k 4
python -m scripts.run_batch_infer --data-source sim
```

`semantic_recall.pt` 里除 `tower_kind` 外新增 `multi_interest_k`，`config` 记录完整结构参数；
`run_batch_infer.load_model` 优先按 checkpoint 结构参数重建模型（并继续拒绝 gaussian
checkpoint），模型名/信封 method 分别写为 `semantic_multi_interest_two_tower` /
`multi_interest_two_tower`，`model.multi_interest_k` 记录 K；主文件形状与 contracts/v1
完全不变，platform 无需改动。

---

## 4. 实现落地清单

| 文件 | 改动 |
|---|---|
| `src/engine/models/recall/multi_interest.py` | 新增 `MultiInterestTwoTower`、K 头注意力池化、max 打分、InfoNCE + 多样性正则、rank/诊断 |
| `src/engine/config.py` | `tower_kind` 增加 `multi_interest`；新增 3 个多兴趣配置与校验 |
| `src/engine/models/recall/trainer.py` | `RecallExamples.history_items`；`build_model` 分支；多兴趣训练循环；`score_users` 支持 `history_items`；训练语料可传 `item_texts` |
| `src/engine/pipeline/recall_pipeline.py` | 采样候选帧记录历史下标并传给 `score_users`；`evaluate_ranking` 同步 |
| `src/engine/pipeline/infer_batch.py` | 多兴趣模型按最近历史下标序列打分；保留质量融合/已见过滤/去重/冷启动 |
| `src/engine/pipeline/explain.py` | 逐条推荐理由：多兴趣匹配兴趣头+代表历史资源；确定性双塔同源解释 |
| `src/engine/pipeline/diagnostics.py` | 推理期兴趣诊断、解释覆盖率 |
| `src/engine/pipeline/rollout.py` | 用户级稳定分桶灰度、主/回退模型结果合并 |
| `scripts/train_semantic.py` | CLI 参数、多兴趣诊断、多样性指标、checkpoint 字段 |
| `scripts/run_batch_infer.py` | 多兴趣 checkpoint 恢复、灰度/回滚、信封模型名/方法/K/rollout/diagnostics、`run_summary.json` |
| `tests/test_multi_interest.py` | 32 项单测/链路测试（含 CLI 灰度端到端） |

---

## 4.5 生产化能力（可灰度 / 可度量 / 可回滚 / 可解释）

### 可灰度

- `run_batch_infer --rollout-percent P --rollout-seed S --fallback-model-dir DIR`：
  按 `sha256(seed:user_id)` 稳定分桶，P% 用户走多兴趣主模型，其余走回退模型
  （通常是确定性双塔），合并为同一份符合契约的推荐文件；
- `P=100` 全量多兴趣；`P=0` 等价于全量回退；中间值为用户级灰度；
- 平台 `handoff.sh` 通过环境变量透传：
  `TOWER_KIND=multi_interest`、`MULTI_INTEREST_K`、`MULTI_INTEREST_ROLLOUT_PERCENT`、
  `MULTI_INTEREST_ROLLOUT_SEED`；缺省保持 `TOWER_KIND=deterministic`；
- 信封 `rollout` 记录模式（`full`/`canary`/`fallback`）、比例、种子、主/回退模型与
  各自服务用户数，平台运行记录落库并在管理后台展示「灰度/回滚」。

### 可回滚

- 模型按类型分目录保存：`model/<tower_kind>/semantic_recall.pt`，
  训练多兴趣不会覆盖已有确定性 checkpoint；
- 回滚方式一：`bash scripts/handoff.sh --rollback`（等价于
  `TOWER_KIND=deterministic bash scripts/handoff.sh --infer-only`，复用已保存确定性模型）；
- 回滚方式二：多兴趣 checkpoint 上设 `--rollout-percent 0`，全量走回退模型；
- 升级兼容：旧版单槽位 `model/semantic_recall.pt` 类型匹配时会自动迁移到对应类型目录；
- 信封 `model.name` 随实际生效模型变化，平台运行记录可区分回滚行为。

### 可度量

- 训练报告新增 `recommendation_diversity`（全量 top-10）：
  `category_coverage_mean`、`category_entropy_mean`、`dominant_category_share_mean`、
  `catalog_coverage`；多兴趣额外输出 `head_usage_entropy_mean`、`head_usage_share`、
  `effective_heads`；
- 推理期新增 `collect_interest_diagnostics`（按当前快照计算兴趣头余弦/注意力熵）、
  `reason_coverage`（解释覆盖率）写入信封 `diagnostics`；
- 每次推理写出 `run_summary.json`：run_id、快照、模型、方法、灰度/回滚、用户/冷启动、
  模型分流计数、诊断、离线指标摘要、契约校验结果、耗时；
- 平台导入时落库 `recall_method / multi_interest_k / rollout_mode / rollout_percent /
  reason_coverage / diagnostics`，管理后台展示召回方式、灰度、K、解释覆盖与多兴趣诊断。

### 可解释

- 多兴趣逐条解释：对推荐资源取 `argmax_k <interest_k, item>` 得命中兴趣头，
  再取该头注意力权重最大的历史资源，理由形如
  「匹配第 k 个兴趣方向：与《历史资源标题》相关」；
- 确定性双塔：取与该推荐最相似的历史资源，理由形如「与你学过的《标题》相关」；
- 冷启动：理由「热门内容推荐（新用户/暂无行为）」；
- 理由写入信封 `reasons`，与主文件数组一一对应，经 `contracts/v1` 校验；
  平台已支持导入并前端展示推荐理由。

### 历史序列生产化

- `multi_interest_dedup_history=True`：同一资源重复交互只保留最近一次，
  避免重复点击主导注意力与推荐理由；训练/评估/推理均走
  `select_history_ids` 同一口径。

---

## 5. 实测结果（当前项目本机数据）

命令与 `/tmp` 运行产物（`metrics_semantic.json`）：

```bash
# sim 数据对比（seed=42，10 epochs，last_prefix，1 vs 99 采样候选）
python -m scripts.train_semantic --data-source sim --model-dir /tmp/edurec-det-sim --tower-kind deterministic
python -m scripts.train_semantic --data-source sim --model-dir /tmp/edurec-mi-sim --tower-kind multi_interest --multi-interest-k 4
```

**sim（2000 用户 / 500 资源 / 10 万行为，n_users=1981）**

| 方法 | HitRate@5 | HitRate@10 | HitRate@20 | NDCG@10 | MRR | 兴趣余弦 |
|---|---:|---:|---:|---:|---:|---:|
| 随机 | 0.0483 | 0.0966 | 0.1932 | – | – | – |
| 纯文本相似度（不训练） | 0.2256 | 0.3912 | 0.6153 | 0.0832 | 0.1573 | – |
| 纯热门 | **0.4210** | **0.6153** | **0.7940** | **0.1599** | **0.2654** | – |
| 确定性双塔（默认） | 0.2004 | 0.3725 | 0.5856 | 0.0755 | 0.1484 | – |
| **多峰多兴趣 K=4（去重历史后）** | **0.2347** | **0.3907** | **0.6047** | **0.0817** | **0.1596** | **0.3753** |
| 多峰多兴趣 K=4（去重前基线） | 0.2186 | 0.3847 | 0.6058 | 0.0778 | 0.1502 | 0.3661 |
| 多峰多兴趣 K=2 | 0.2206 | 0.3892 | 0.6012 | 0.0798 | 0.1530 | 0.1244 |
| 多峰多兴趣 K=8 | 0.2292 | 0.3892 | 0.6315 | 0.0813 | 0.1628 | 0.4509 |

说明：

- 多兴趣相对确定性双塔在小指标上有稳定提升（K=4：HR@10 +3.3% 相对 / +0.0122 绝对；
  K=2/8 也高于确定性），但**语义单路仍然弱于纯热门**——这与主线已记录的 sim/MOOCCube
  结论一致，线上/交付仍依赖「语义 0.6 + 热度 0.4」质量融合；
- 多兴趣诊断显示 K 个头确实分峰（余弦 0.12–0.45，远低于塌缩阈值 1）；
- 真实平台小快照（51 用户 / 36 资源 / 186 行为，单类目，n_users=36）仅作为**端到端冒烟**：
  `multi_interest` HR@10 0.4167 vs 确定性 0.3056，但样本太小且所有资源同一类目，
  诊断 `pairwise_cosine_mean=0.9895`（头塌缩），**不能据此判断真实收益**；
  真实收益需等更大平台快照/真实行为或真 transformer 编码器就绪后重跑。

**全链路交付验证**（sim 与平台小快照均通过）：

```bash
python -m scripts.run_batch_infer --data-source sim --model-dir /tmp/edurec-mi-sim --top-n 10
python contracts/v1/validate.py recommendations /tmp/edurec-mi-sim/recommendations.json \
  --envelope /tmp/edurec-mi-sim/recommendations.meta.json
# → OK；2000 用户覆盖、3 冷启动；平台小快照 51 用户覆盖、1 冷启动；均通过校验
```

---

## 6. 限制与后续

1. **默认不启用**：保持 `tower_kind="deterministic"`，避免在真实大样本未验证时改变线上口径；
   生产接入使用 `TOWER_KIND=multi_interest` 灰度/验证，异常时 `--rollback` 秒级回退；
2. **真实数据验证**：目前平台真实快照很小且类目单一，需要更多真实行为/多类目快照重跑
   `train_semantic` 与 `interest_diagnostics`，并按实测重调质量权重；
3. **历史时间/行为类型未建模**：已实现重复资源去重与统一历史口径；相对时间衰减、
   行为强度（view/click/favorite）的 token 权重仍可后续加在注意力 logits 中；
4. **注意力实现轻量**：使用多头注意力池化而非 MIND 动态路由，后续可替换为学生侧
   capsule routing / self-attentive multi-interest，接口（K 个兴趣 + max 打分）不变；
5. **真 transformer 编码器**：语义差异变大后，注意力温度/多样性权重需重扫；
6. **平台接入已完成**：`handoff.sh` 已支持 `TOWER_KIND`/`MULTI_INTEREST_K`/
   灰度比例/`--rollback`，信封与平台运行记录包含 rollout/diagnostics；
   契约主文件格式不变。

## 7. 验收命令

```bash
cd edurec-engine
.venv/bin/python -m pytest -q                 # 222 项通过（含新增多兴趣生产化测试）
.venv/bin/python -m scripts.train_semantic --data-source sim \
  --tower-kind multi_interest --multi-interest-k 4 --model-dir /tmp/edurec-mi-sim
.venv/bin/python -m scripts.run_batch_infer --data-source sim \
  --model-dir /tmp/edurec-mi-sim --out-dir /tmp/edurec-mi-sim --top-n 10
# 灰度 10% + 回退确定性模型
.venv/bin/python -m scripts.run_batch_infer --data-source sim \
  --model-dir /tmp/edurec-mi-sim --out-dir /tmp/edurec-canary --top-n 10 \
  --rollout-percent 10 --fallback-model-dir /tmp/edurec-det-sim
.venv/bin/python contracts/v1/validate.py recommendations \
  /tmp/edurec-mi-sim/recommendations.json \
  --envelope /tmp/edurec-mi-sim/recommendations.meta.json
```
