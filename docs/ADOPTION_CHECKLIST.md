# 新项目 30 分钟接入检查清单

将 `AutoResearch vNext` 应用到一场新竞赛或一个持续优化类研发项目时，按以下 6 步逐项落实即可：

---

## 第一步：建立干净仓库与环境隔离（5 分钟）

- [ ] 新建独立项目根目录并执行 `git init`，确保提交物目录（如 `submission/`、`algorithms/`）与自动研究工具目录物理分离。
- [ ] 配置项目专属 `.venv`，在 `sitecustomize.py` 中锁定该项目独立的凭证和缓存目录，禁止读取全局默认密钥。
- [ ] 复制 [templates/AGENTS.template.md](../templates/AGENTS.template.md) 到项目根目录命名为 `AGENTS.md`，按项目实际命令补充说明。

## 第二步：冻结数据划分与评估口径（10 分钟）

- [ ] 划定严格去重的三层测试集：
  - `explore`（Tier-1）：允许查看错误轨迹，用于快速试错；
  - `audit`（Tier-2）：剥离题目明文与轨迹，仅返回聚合得分与每题匿名分数，用于晋升冠军；
  - `lockbox`（Tier-3）：默认封存，仅在正式提交前一次性使用。
- [ ] 计算评估脚本与数据切分文件的 SHA-256，填入 `.autoresearch/project_spec.json` 的 `frozen_files`。
- [ ] 明确主指标、同分裁决指标（如跨领域标准差）和 `domain_weights`。

## 第三步：声明真正的正交研究分支（5 分钟）

- [ ] 复制 [configs/project_spec.example.json](../configs/project_spec.example.json) 并按赛题定义 3–4 个方法论真正独立的分支（例如纯 CPU 特征线、结构化先验线、预训练神经网络线、以及后置融合路由线）。
- [ ] 禁止按实验编号临时新建单节点分支；每个分支设置合理的 `stagnation_limit`（建议 2–3 轮）。
- [ ] 执行 `python3 -m autoresearch_core.cli init --root . --spec project_spec.json` 完成初始化并做首次 Git 提交。

## 第四步：接入异步任务托管与自动记账（5 分钟）

- [ ] 规定所有超过 30 秒的训练、评测、下载与提交监听统一通过 `autoresearch job start --id <唯一ID> --resource <资源名> --timeout <秒> -- <命令>` 启动。
- [ ] 在评测脚本收尾处自动调用 `ExperimentLedger.append_record(...)` 和 `build_snapshot()`，保证每跑完一次实验自动更新 `events.jsonl` 与 `NEXT_RESEARCH_PACKET.md`，不依赖代理额外手工记账。

## 第五步：配置短周期静默巡检（3 分钟）

- [ ] 配置单条 30 分钟定时巡检任务，每轮仅读取 `<100` 行的 `.autoresearch/NEXT_RESEARCH_PACKET.md` 和 `autoresearch job list`。
- [ ] 确认通知规则：常规巡检静默，只在出现需要人工介入的故障、配额外阻塞或通过 `audit` 认证的新冠军时发送单条简短通知。
- [ ] 配置每周自动运行一次 `autoresearch job prune --keep-days 7` 防止日志堆积。

## 第六步：跑通首次端到端正式提交（2 分钟设置，尽早执行）

- [ ] 在 `project_spec.json` 中设置 `first_submit_after_audits: 2`。
- [ ] 达到前 2 次 `audit` 认证后，运行 `autoresearch verify-submit` 通过干净 Git、冻结文件哈希与配额校验，立刻消耗 1 次正式提交验证完整打包与线上出分链路。
