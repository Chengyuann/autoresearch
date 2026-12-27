# AutoResearch v0.8.0 自主发现与迭代升级指南

AutoResearch v0.8.0 针对长期无人值守实验中最常见的五类低效问题，新增了五套以标准库实现的自主发现与防跑偏机制：多分支进化搜索树与培育期保护、组件消融瓶颈定位与假设锦标赛、双重交叉核验与线下线上背离中断、负向知识库与干净会话轮换，以及零验证改代码限制与 30 分钟首分超时检查。

| 升级模块 | 解决的实际问题 | 核心模块与状态文件 | 对应命令 |
| :--- | :--- | :--- | :--- |
| **1. 多分支搜索树与培育期** | 单主线贪心爬坡过早淘汰有潜力的新范式 | `tree_search.py` · `.autoresearch/tree_archive.json` | `autoresearch tree` |
| **2. 组件消融与假设锦标赛** | 落后开源最高分时盲目微调非瓶颈模块 | `tree_search.py` · `.autoresearch/ablation_plan.json` | `autoresearch ablate` |
| **3. 双重交叉核验与背离中断** | 多候选盲选赢家诅咒、本地验证与公榜长期脱节 | `evaluator.py` · `guardrails.py` | `autoresearch guard` |
| **4. 负向知识库与会话轮换** | 反复重试已证伪想法、长会话上下文污染导致退化 | `knowledge.py` · `KNOWLEDGE_BASE.md` · `FRESH_SESSION_BRIEF.md` | `autoresearch kb` / `autoresearch handoff` |
| **5. 改代码上限与首分检查** | 长时间重构辅助代码却没有跑出一次有效本地验证分数 | `guardrails.py` · `.autoresearch/events.jsonl` | `autoresearch guard` |

## 整体运行流程

每一轮自动研究巡检按「读干净简报 → 跑前置风险检查 → 定位瓶颈并过筛假设 → 选分支执行 → 核验结果并入库 → 判断是否轮换会话」顺序推进：

```text
新短会话启动（仅注入 <120 行 FRESH_SESSION_BRIEF.md）
                  │
                  ▼
  [1] 前置检查（autoresearch guard）
      • 开工超过 30 分钟仍无首个有效本地 CV → 强制先跑通最小基线
      • 上次有效本地 CV 后累积 >=5 次提交或 >=3000 行新增代码 → 禁止继续重构
      • 本地 CV 与线上 LB 持续背离 → 暂停微调，先重新校准验证集划分
                  │
                  ▼
  [2] 瓶颈定位与假设过筛（autoresearch ablate + autoresearch kb）
      • 落后外部 SOTA 超过 3% 且无消融记录 → 先对五大模块做组件消融并锁定瓶颈
      • 候选假设先做负向知识冲突比对，再进假设锦标赛按综合得分排序
                  │
                  ▼
  [3] 多分支选择与培育（autoresearch tree）
      • 并行兼顾 sota_fork / novel_paradigm / incumbent_refine
      • 新范式在培育期内按本分支自身进步保留，不因暂落后旧冠军被立即淘汰
                  │
                  ▼
  [4] 双重核验与知识入库（evaluator.py + autoresearch kb）
      • 多候选晋升经按域分层 50/50 交叉核验过滤赢家诅咒
      • 无论成功或失败，记录 PROVEN_GAIN / REFUTED / 行为准则到 knowledge.jsonl
                  │
                  ▼
  [5] 会话轮换检查（autoresearch handoff）
      • 单会话达到 12 轮或持续 6 小时 → 重新编译 FRESH_SESSION_BRIEF.md 并开启新会话
```

## 五项核心机制

### 1. 多分支搜索树与培育期保护

参考 Darwin Gödel Machine（`arXiv:2505.22954`）与 AIDE（`arXiv:2502.13138`），`autoresearch_core/tree_search.py` 中的 `EvolutionaryTreeArchive` 以 `.autoresearch/tree_archive.json` 记录完整实验谱系树，支持四类分支：`sota_fork`、`novel_paradigm`、`incumbent_refine` 与 `ablation`。

- **输入与状态**：每个 `TreeNode` 记录父节点、`branch_id`、`branch_kind`、操作类型（`draft`/`debug`/`improve`/`ablate`）、假设说明、本地 CV 分数、线上公榜分数、验证标记与 `incubation_budget`（默认 `4` 轮）。
- **培育期保护规则**：`novel_paradigm` 和 `sota_fork` 分支在前 `incubation_budget` 轮内，只要能刷新本分支自身的最好成绩，就会以 `INCUBATING` 状态保留为踏脚石，不会因为暂时低于已经打磨多轮的旧冠军而被直接舍弃；若分支连续多轮无本分支进步，则自动标记为已退役分支，避免继续浪费算力。
- **并行槽位分配**：当线上分数落后外部开源最高分时，系统优先分配并行槽位同时推进开源方案改版（`sota_fork`）、新范式探索（`novel_paradigm`）与当前冠军稳步迭代（`incumbent_refine`）。

### 2. 组件消融定位与假设锦标赛

参考 MLE-STAR 的定向消融思路，`GapAblationPlanner` 与 `HypothesisTournament` 把「到处乱改」收束到对最终分数贡献最大的单个模块，状态保存在 `.autoresearch/ablation_plan.json`。

- **差距触发消融**：当本地或公榜成绩落后外部 SOTA 超过相对阈值（默认 `3%`）且当前基线还没有组件消融数据时，系统返回 `ablation_required=True`，要求先依次验证五大默认模块：`data_and_split`、`features_and_representation`、`backbone_architecture`、`loss_and_training`、`postproc_and_ensemble`。
- **锁定最高收益瓶颈**：每次调用 `record_ablation` 记录某模块相对基线的 `impact_delta` 后，系统自动把正向收益最大的模块设为 `locked_bottleneck`，后续提案优先围绕该模块发力。
- **假设锦标赛过筛**：`HypothesisTournament.rank_and_filter` 在消耗算力前按六项因子为候选假设打分：命中锁定瓶颈（`+0.35`）、单位耗时预期收益 ROI（最高 `+0.30`）、新颖度（最高 `+0.25`）、具备可证伪指标（`+0.15`）、属于结构性范式切换（`+0.15`），以及命中负向知识库已证伪关键词惩罚（`-0.50`）。低于阈值或超出前 `top_k` 的提案直接淘汰。

### 3. 双重交叉核验与线下线上背离中断

为避免从大量候选里「挑出运气最好但实为过拟合的版本」以及在失真的验证集上越跑越偏，v0.8.0 同时加强了统计准入与线上校准检查：

- **双重交叉核验（`double_checked_acceptance`）**：参考针对赢家诅咒的研究（`arXiv:2612.35155`），`autoresearch_core/evaluator.py` 将候选与父版本的公共评测任务按域分层切分为互不重叠的两半（`half_a` 与 `half_b`），分别选出两半的最优候选后再放到另一半上交叉计算无偏收益（`unbiased_cross_gain`）并估算确认偏差（`confirmation_bias_estimate`）。在默认的 `consensus` 模式下，只有两半选出同一赢家且双方交叉收益都大于 `min_gain` 时才允许晋升。
- **线下线上背离中断（`check_cv_lb_divergence`）**：`autoresearch_core/guardrails.py` 读取按时间排列的 `(local_cv, online_lb)` 成对记录，核对绝对差距、相对差距、Spearman 秩相关系数与「本地 CV 连续上升但公榜不涨」次数。当差距超限且相关性低于 `0.2` 或连续失灵达上限（或相对差距达到阈值两倍）时，立即返回 `BLOCKED_CV_LB_DIVERGENCE` 与 `RECALIBRATE_VALIDATION_SPLIT`，要求先修正验证集划分再继续建模。

### 4. 负向知识库与干净会话轮换

参考 MSRA `R&D-Agent`（`arXiv:2505.14738`）、Tencent `NOVA`（`arXiv:2612.08441`）、自演进行为准则研究（`arXiv:2612.33053`）以及 Anthropic 长时代理实践，v0.8.0 在 `autoresearch_core/knowledge.py` 中把经验保存与会话上下文刷新做成确定性文件机制：

- **负向知识库与行为准则（`KnowledgeBase`）**：每轮实验结束后以追加方式写入 `.autoresearch/knowledge.jsonl`（受 `.knowledge.lock` 文件锁保护，按 `entry_id` 自动去重），区分 `PROVEN_GAIN`、`REFUTED`、`INCONCLUSIVE`、`INFRA_LESSON` 四类结论，并可附带 `falsified_hypothesis`、`behavioral_rubric` 与 `tags`。每次写入自动重新编译严格少于 `80` 行的 `.autoresearch/KNOWLEDGE_BASE.md`，按「已证实有效」「已证伪禁止重试」「可复用行为准则」分组展示。
- **提案冲突预检**：新想法立项前调用 `check_proposal_conflict` 比对所有 `REFUTED` 记录的标签与词元重叠，并将 `refuted_keywords` 直接输入 `HypothesisTournament`，避免不同代理或新会话重复做已经失败的实验。
- **干净会话轮换（`SessionHygieneManager` 与 `compile_clean_session_handoff`）**：系统在 `.autoresearch/session_hygiene.json` 中按 `bot_id` 追踪当前会话轮数与运行时长。默认达到 `12` 轮或持续 `6.0` 小时后，`should_rotate_session` 返回 `rotate=True`；调用 `compile_clean_session_handoff` 会综合 `NEXT_RESEARCH_PACKET.md`、`tree_archive.json`、`ablation_plan.json` 与 `KNOWLEDGE_BASE.md` 四份文件，编译出严格少于 `120` 行的 `.autoresearch/FRESH_SESSION_BRIEF.md`，作为下一个全新短会话的唯一初始上下文，再通过 `mark_rotated` 清零计数并记录轮换时间。

### 5. 零验证改代码限制与 30 分钟首分检查

针对代理在项目前期过度搭框架、改工具脚本却迟迟不出本地基准分数的问题，`autoresearch_core/guardrails.py` 提供了两项自动拦截规则，并通过 `run_all_discovery_guardrails` 汇总输出统一状态：

- **零验证改代码上限（`check_code_without_cv_guard`）**：比对 `.autoresearch/events.jsonl` 与 `.rsi_daemon/cv_ledger.jsonl` 中最近一次有效完整 CV 的时间戳，统计此后 Git 仓库的新增提交数与新增代码行数。只要达到 `5` 次提交或新增 `3000` 行代码仍无新 CV 分数，立即返回 `BLOCKED_UNSCORED_CODE_CHURN`，仅放行 `baseline_score_run`、`audit_certification`、`validation_recalibration` 三类恢复任务。
- **30 分钟首分时限（`check_time_to_first_score`）**：从项目最早一次 Git 提交或 `.autoresearch/project_spec.json` 创建时间起算，若超过 `30` 分钟仍未记录任何有效本地 CV 分数，立即触发 `FIRST_SCORE_OVERDUE` 并给出 `RUN_MINIMAL_END_TO_END_BASELINE_NOW` 动作，督促先跑通最小端到端基线拿到首个真实数字。

## 常用命令行示例

以下命令均在项目根目录运行（可通过 `--root /path/to/project` 指定目标工程）：

```bash
# 1. 多分支搜索树：查看当前活跃分支、培育期节点与推荐并行父节点
autoresearch tree status --root /path/to/project
autoresearch tree recommend --root /path/to/project --our-lb 0.812 --sota-score 0.850 --slots 3

# 2. 组件消融与假设锦标赛：检查是否需要消融、记录组件消融收益并筛选假设
autoresearch ablate check --root /path/to/project --our-lb 0.812 --sota-score 0.850
autoresearch ablate record --root /path/to/project --component features_and_representation --baseline 0.812 --variant 0.841 --evidence "新增交互特征后 5 折 CV 提升 0.029"

# 3. 发现期前置风险检查：一次检查 CV-LB 背离、零验证改代码量与 30 分钟首分时限
autoresearch guard check --root /path/to/project --direction max --max-commits 5 --max-lines 3000 --deadline-minutes 30

# 4. 负向知识库：记录证伪结论/行为准则，并在新实验立项前检查是否撞上已失败方案
autoresearch kb record --root /path/to/project --entry-id kb-ref-01 --exp-id exp-14 --outcome REFUTED --component loss_and_training --what-changed "将 BCE 替换为 Focal Loss gamma=2" --evidence "5 折 CV 下降 0.011" --falsified "Focal Loss 可提升长尾类别 AUC" --tags focal_loss,gamma=2
autoresearch kb check --root /path/to/project --component loss_and_training --proposal "尝试使用 focal loss gamma=2 改善少数类召回"

# 5. 会话轮换与交接简报：检查当前代理是否需要开新会话，并编译 <120 行干净简报
autoresearch handoff check --root /path/to/project --bot-id scientist-1
autoresearch handoff compile --root /path/to/project --max-lines 120
autoresearch handoff rotate --root /path/to/project --bot-id scientist-1 --session-id sess-20261227-02
```

## 日常巡检接入顺序

1. 新会话开启时，只读取 `.autoresearch/FRESH_SESSION_BRIEF.md` 与必要的项目规范，不把历史长对话拖入上下文。
2. 先执行 `autoresearch guard check`，确认没有触发 30 分钟首分超时、零验证改代码上限或线下线上背离中断。
3. 当成绩落后外部 SOTA 超过 `3%` 时，先按 `ablation_plan.json` 锁定收益最大的瓶颈模块，并用 `autoresearch kb check` 排除已经证伪的想法。
4. 通过 `autoresearch tree` 选择父节点与并行槽位，给培育期的新范式留足迭代预算，不因单次略低就立刻放弃。
5. 实验完成后通过双重交叉核验把关晋升，并立刻调用 `autoresearch kb record` 记下有效改动、证伪结论或可复用行为准则。
6. 回合结束前执行 `autoresearch handoff check`；达到 `12` 轮或 `6` 小时即编译最新 `FRESH_SESSION_BRIEF.md` 并切换至全新短会话。
