# AutoResearch vNext

一套面向机器学习竞赛与代码自演进任务的**融合型自动研究框架**。它在三套长期实跑的自动研究系统实践复盘之上重构而成，融合了**异步任务托管、轻量权限与配额守卫、三层零泄漏同层盲测评估、反事实差分快筛与单一事件流编译**，全部核心模块基于 Python 标准库实现，零重型第三方依赖。

---

## 为什么需要这套融合方案

在多场长期无人值守实验中，我们先后验证过三类不同风格的自动研究系统，它们各自跑通了关键环节，也都暴露了明确的结构短板：

| 演进路线 | 跑通的优势机制 | 暴露的典型问题 | 本仓库的融合取舍 |
| :--- | :--- | :--- | :--- |
| **路线 A（重审计多代理型）** | 规划者与凭证执行者分离、冻结评估器校验、免费算力按秒核算、脱敏归档 | 根目录堆积两千多个临时脚本、无 Git、单轮数十个审计文件、大文本日志膨胀并停用原设计引擎 | **保留**权限分离、冻结文件 SHA-256 校验与配额守卫；**砍掉**繁重文本仪式与无限追加日志 |
| **路线 B（轻量异步托管型）** | 独立后台任务进程（资源互斥、ID 去重、超时即停）、静默巡检、GPU 耗尽自动切 CPU 分支、账号隔离 | 无 Git、冲刺期绕开旧记录表退回单文件 JSON、缺独立本地盲测防线导致线下涨而公榜跌 | **保留** `JobSupervisor` 异步执行与静默调度模式；**补齐** Git 快照绑定、自动事件记录与盲测防线 |
| **路线 C（代码反过拟合型）** | 三层零泄漏划分、AST 复杂度检查、反事实 CPU 回放差分加速、自动编译 73 行摘要 | 缺外层定时守护、跨测试集混比导致排名倒挂与退化误放行、单文件复制膨胀、零正式线上提交 | **保留**三层盲测、差分快筛与浓缩摘要；**彻底修复**跨层混比、分层等权抽样、Canary 覆盖与 UCB 调度 |

完整脱敏复盘见 [docs/RETROSPECTIVE_AND_DESIGN_RULES.md](docs/RETROSPECTIVE_AND_DESIGN_RULES.md)，四层架构详解见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，新项目 30 分钟接入步骤见 [docs/ADOPTION_CHECKLIST.md](docs/ADOPTION_CHECKLIST.md)，**双 Agent 长期免干预 `1+1>2` 协作协议**见 [docs/DUAL_AGENT_PROTOCOL.md](docs/DUAL_AGENT_PROTOCOL.md)，**两路并行开源 SOTA 即时分叉改版 + 全算力饱和执行协议（v0.5.0）**见 [docs/DUAL_TRACK_SOTA_FORK.md](docs/DUAL_TRACK_SOTA_FORK.md)，**发现型 RSI 五项核心机制（v0.8.0）**见 [docs/V080_DISCOVERY_RSI.md](docs/V080_DISCOVERY_RSI.md)。

---

## 核心特性

1. **零阻塞异步任务托管与看守作业拦截（`autoresearch_core/job_runner.py`）**  
   文件锁、按 `resource` 互斥防重复启动、按 `job_id` 幂等、独立进程组超时终止、不盲目自动重试；自动把作业分类为 `compute` / `test` / `io` / `watcher`，默认拦截浪费槽位的长时轮询看守作业（`blocked_watcher_job`）；退出时自动把结果与失败类型（`TRANSIENT_INFRA` / `CODE_OR_CONTRACT` / `METHOD_REFUTED`）写入 `job_events.jsonl`。
2. **严格同层盲测与统计准入（`autoresearch_core/evaluator.py`）**  
   - **严禁跨测试集混比**：`explore` 层只与 `explore` 层对比，`audit` 层只与 `audit` 层对比；父子比较只取双方都跑完的最高公共测试集，缺少公共集时直接返回 `PENDING_SAME_SPLIT_AUDIT`；全局冠军硬性要求通过 `audit` 层。
   - **按域分层等权配对 Bootstrap**：不同领域题量不等时（如 30/60/60），仍在域内重采样后按官方等权聚合计算 95% 置信区间，并把置信区间下界接入晋升检查。
   - **真正的 AST 文档字符串剥离**：通过抽象语法树节点定位并剔除真实 docstring 与注释后再做复杂度与窄规则审查。
3. **带强制活体抽检的反事实差分快筛（`autoresearch_core/diff_replay.py`）**  
   Stage-0 在 CPU 上校验父算法自证一致与候选逐步骤不变性；只要域内源码哈希变化，即便 Stage-0 判定零差异，也会强制抽取活体 Canary 同时核对**最终得分**与**行为轨迹摘要**，任一漂移立即作废整域继承并回退全量运行。
4. **单一事实源、外部前沿锚定（SOTA Anchor）、硬停滞切断与待审背压（`autoresearch_core/ledger.py`）**  
   以追加式 `events.jsonl` 作为唯一权威状态，接入 UCB + 成本惩罚 + 停滞硬切断（`STAGNATION_LOCKED`）、待审背压限流（`BLOCKED_AUDIT_BACKPRESSURE`）与**外部前沿防局部最优锁（`frontier_target` + `BLOCKED_FRONTIER_LAG`）**——当项目当前公榜分数落后已核验的外部开源前沿超过设定阈值（默认 `5%`）时，直接阻断在劣势局部最优上继续微调或消耗正式提交配额，强制要求先基于合规前沿重设基线（`change_class='frontier_rebase'`）或做结构性换向（`structural_pivot`）；单向自动编译不到 100 行的 `NEXT_RESEARCH_PACKET.md`。
5. **轻量安全、版本与多通道并行守卫（`autoresearch_core/security.py`）**  
   提供冻结文件 SHA-256 核验、敏感字段与私钥扫描、每次运行独立随机盐匿名化、Git 工作区干净与提交哈希校验、每日/总量/GPU 并发配额与 `--candidate-score` 前沿落后预检；推荐使用按资源正交切分的 4 通道并行拓扑（GPU 训练 / 数据与权重上传 / 异步提交与只读退避轮询 / 主线程建模与融合），彻底避免多代理串行审批导致效率下滑。
6. **内置 Field Benchmark v1 实战自测基准（`autoresearch_core/bench.py`）**  
   通过 `autoresearch bench --window-hours 12` 自动从 Git 历史、`events.jsonl`、`job_events.jsonl` 与可选 Token/群聊日志计算 **6 大硬指标（有效建模代码占比 MSR、认证产出转化率 CYR、算力有效训练比 ECR、单位提分 Token 成本 TPC、真自进化复用与停滞逃逸 RSI、协作通信摩擦 CFI）** 与 **3 条反刷分惩罚项（Trap A 反无涨分代码/单测膨胀、Trap B 反零正式提交或无认证冠军封顶、Trap C 反落后外部 SOTA 仍死抠局部最优封顶 50 分）**，可直接用于横向测评不同模型与多代理协作策略的真实科研效率。
7. **事件驱动 RSI 守护引擎、动态谱系晋升与第一性原理 RSI Velocity（`autoresearch_core/rsi_daemon.py` · `v0.7.0`）**  
   彻底打破“固定 cron 等 LLM 醒来才派单”的 30 分钟空闲间隔，采用 **0 秒事件驱动双层循环**：
   - **内层（Executor Daemon + `EvolutionaryArchive`）**：一个波次结束即刻触发下一波（0 秒空窗），按尺度无关 UCB 调度多条正交算子谱系；**获胜的 Scientist 提案会自动晋升为持久可执行谱系**并跨重启保留；每条谱系在当前父解上连续 `max_zero_gain_per_parent` 次零增益后自动按父解退役（父解进步后自动解冻），全员退役时立即发 `PIVOT_REQUIRED` 停掉无效重复；支持 `depends_on` 硬依赖检查（确保开源 SOTA `S0` 复现通过后才解锁 `S1..S3` 改版）、严格分离 Local CV 与 Online LB、所有完成波次自动同步 `.autoresearch/events.jsonl`，并持续计算 **RSI Velocity**（`distinct_hypotheses_per_hour` 独立假设吞吐、真实改进率、平均净增益与赢家继承延迟 `winner_inheritance_lag_s`）。
   - **外层（LLM Scientist 异步热注入）**：在 `NEW_RECORD` / `PIVOT_REQUIRED` / `SOTA_FORK_REQUIRED` / `SCIENTIST_PROPOSAL_COMPLETED` 时通过持久化 `signals.jsonl` 与锁外回调即时唤醒 Scientist；Scientist 随时可通过 `autoresearch rsi enqueue --proposal-id ... --depends-on ...` 跨进程安全热注入新算子提案。
8. **发现型 RSI 五项自主发现与防跑偏机制（`v0.8.0`：`tree_search.py` / `guardrails.py` / `knowledge.py` / `evaluator.py`）**  
   针对长期无人值守研究中最容易拖慢进度的五类瓶颈（单线贪心过早淘汰新范式、落后 SOTA 时无目标微调、多候选赢家诅咒与 CV–LB 长期脱节、重复尝试已证伪想法与长会话上下文污染、大量写代码却迟迟不出本地验证分），新增五项纯标准库确定性机制：
   - **多分支进化搜索树与培育期保护（`EvolutionaryTreeArchive`）**：`novel_paradigm` 与 `sota_fork` 新路线在默认 4 轮培育期内只看自身分支进步（`INCUBATING`），避免被已经打磨多轮的旧冠军过早淘汰，并按踏脚石价值 + 少子节点优先采样父节点。
   - **组件消融定位与假设锦标赛（`GapAblationPlanner` + `HypothesisTournament`）**：落后外部开源最高分超过 `3%` 时强制先对五大模块做组件消融并锁定收益最大的瓶颈模块；新提案按瓶颈匹配、预期 ROI、新颖度、可证伪指标与负向知识库冲突扣分自动排序筛选。
   - **双重交叉核验与 CV–LB 背离中断（`double_checked_acceptance` + `check_cv_lb_divergence`）**：多候选晋升按域分层切分为互不重叠的两半交叉验证，抑制赢家诅咒；一旦本地验证分数与公榜分数持续偏离，自动返回 `BLOCKED_CV_LB_DIVERGENCE` 强制先校准验证集。
   - **负向知识库与干净会话轮换（`KnowledgeBase` + `SessionHygieneManager` + `compile_clean_session_handoff`）**：将 `PROVEN_GAIN` / `REFUTED` / 行为准则追加进 `knowledge.jsonl` 并自动编译少于 80 行的 `KNOWLEDGE_BASE.md`；会话超过 12 轮或 6 小时自动编译少于 120 行的 `FRESH_SESSION_BRIEF.md` 切换干净短会话。
   - **零验证改代码上限与 30 分钟首分检查（`check_code_without_cv_guard` + `check_time_to_first_score`）**：上次有效完整本地 CV 后累计提交达到 5 次或新增代码达到 3000 行仍无新分数时，自动阻断常规重构并强制转回最小端到端出分；新项目超过 30 分钟无首分立即告警。

---

## 目录结构

```text
autoresearch/
├── autoresearch_core/
│   ├── models.py          # 强类型数据结构（SplitTier / FailureClass / ExperimentRecord 等）
│   ├── security.py        # 冻结校验、敏感扫描、随机盐匿名化、Git 快照与配额守卫
│   ├── job_runner.py      # 异步后台任务托管器（互斥、幂等、看守作业拦截、自动写事件流）
│   ├── evaluator.py       # 同层盲测晋升、按域分层 Bootstrap、双重交叉核验与 AST 复杂度审查
│   ├── diff_replay.py     # 反事实差分计划与源码变更强制 Canary 双重核验
│   ├── ledger.py          # 单一事实源、UCB/硬停滞切断、待审背压限流与 <100 行 Packet 编译
│   ├── bench.py           # Field Benchmark v1 实战效率与 RSI 质量自动测评引擎
│   ├── rsi_daemon.py      # 事件驱动 0 秒波次 RSI 守护引擎 + 进化档案库与培育期保护
│   ├── tree_search.py     # 多分支进化搜索树、培育期保护、MLE-STAR 组件消融与假设锦标赛 (v0.8.0)
│   ├── guardrails.py      # CV-LB 背离中断、零验证改代码上限与 30 分钟首分检查 (v0.8.0)
│   ├── knowledge.py       # 负向知识库 (<80行) 与干净会话轮换交接简报 (<120行) (v0.8.0)
│   └── cli.py             # 统一命令行入口
├── configs/
│   └── project_spec.example.json
├── templates/
│   └── AGENTS.template.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── RETROSPECTIVE_AND_DESIGN_RULES.md
│   ├── ADOPTION_CHECKLIST.md
│   └── V080_DISCOVERY_RSI.md
└── tests/
    ├── test_autoresearch_core.py
    ├── test_rsi_daemon.py
    ├── test_tree_search.py
    ├── test_v080_guardrails.py
    ├── test_knowledge.py
    └── test_v080_integration.py
```

---

## 快速开始

需要 Python 3.9 及以上版本，核心运行不依赖第三方包。

```bash
# 1. 在新项目目录初始化自动研究状态
python3 -m autoresearch_core.cli init --root /path/to/your_project --spec configs/project_spec.example.json

# 2. 托管任意超过 30 秒的训练或评测命令到后台独立进程
python3 -m autoresearch_core.cli job start \
  --root /path/to/your_project \
  --id exp01-train-v1 \
  --resource gpu-slot-0 \
  --timeout 3600 \
  -- python3 train.py

# 3. 查看在跑与历史作业（纯本地读取，不触发远端请求）
python3 -m autoresearch_core.cli job list --root /path/to/your_project

# 4. 生成/刷新 <100 行的 NEXT_RESEARCH_PACKET.md 与 graph.json
python3 -m autoresearch_core.cli snapshot --root /path/to/your_project

# 5. 启动新实验前检查停滞硬切断与待审背压准入
python3 -m autoresearch_core.cli admit --root /path/to/your_project --branch b2_structured_features

# 6. 运行过去 12 小时的 Field Benchmark v1 实战效率与 RSI 体检
python3 -m autoresearch_core.cli bench --root /path/to/your_project --window-hours 12

# 7. 正式提交前执行 Git 干净度、冻结文件哈希、配额与外部前沿差距预检
python3 -m autoresearch_core.cli verify-submit --root /path/to/your_project --daily-used 1 --total-used 1 --candidate-score 0.785

# 8. 运行事件驱动 RSI 守护引擎（单步试跑 / 常驻循环 / Scientist 热注入提案 / 查看档案库状态）
python3 -m autoresearch_core.cli rsi step --root /path/to/your_project --config .rsi_daemon/config.json
python3 -m autoresearch_core.cli rsi run  --root /path/to/your_project --config .rsi_daemon/config.json
python3 -m autoresearch_core.cli rsi enqueue --root /path/to/your_project --proposal-id prop01 --lineage new_op --family structural --branch-kind novel_paradigm --hypothesis "New structural operator" -- python3 run_wave.py
python3 -m autoresearch_core.cli rsi status --root /path/to/your_project

# 9. v0.8.0 发现型 RSI 常用命令（多分支树 / 组件消融 / 风险检查 / 负向知识库 / 干净会话交接）
python3 -m autoresearch_core.cli guard check --root /path/to/your_project
python3 -m autoresearch_core.cli ablate check --root /path/to/your_project --our-lb 0.778 --sota-score 0.814
python3 -m autoresearch_core.cli tree recommend --root /path/to/your_project --our-lb 0.778 --sota-score 0.814 --slots 3
python3 -m autoresearch_core.cli kb show --root /path/to/your_project
python3 -m autoresearch_core.cli handoff compile --root /path/to/your_project

# 10. 运行全套单元测试与回归测试
python3 -m pytest -v
```
