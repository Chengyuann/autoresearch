# 双轨并行：开源 SOTA 即时分叉改版 + 全算力饱和执行协议（v0.5.0）

## 为什么必须同时打破两大隐性瓶颈

1. **瓶颈 A（保守“节省资源”思维）**：
   - 多 Agent 系统在默认提示词下天然倾向于串行“一次只跑 1 个实验，等完再看下一轮”，导致 GPU 显存空置 80%+、同节点 20–30 核 CPU 闲置、或者多卡/多机出现长时间 0% 空窗。
   - **第一性原理铁律**：除明确标记为“保留余量”的开发宿主机（如共享 DevBox `<= 75%`）外，所有专用算力节点（GPU / 集群 CPU）**彻底摒弃节省资源概念**——只要显存、功耗墙与内存有余量，必须通过独立后台进程或 `EventDrivenRSIDaemon(max_parallel_waves=N)` **并行拉起多组正交实验**，把空闲时间压缩到接近 0。

2. **瓶颈 B（对开源最高分只看不跑，或一味停掉己方主线）**：
   - 仅仅把开源最高分（Open-Source SOTA）写成文字调研笔记，几乎永远无法转化为实分；而如果直接冻结己方主线，又会丢掉己方积累的异构特征与后处理多样性。
   - **双轨并行解决方案（`Track S ∥ Track N`）**：

```text
发现合规开源最高分 SOTA > 我方当前最优分数
                 │
    ┌────────────┴────────────────────────────┐
    ▼                                         ▼
[Track S：开源 SOTA 分叉改版线]        [Track N：己方原生主线（不中断！）]
  • S0：原样复现 SOTA 并跑通我方统一完整 CV      • 继续推进高 EVI 己方结构实验
  • S1：在 S0 上移植我方最强特征 / 损失 / 后处理  • 产出正交 OOF / 异构解池
  • S2：在 S0 上换主干 / 架构 / 超参尺度
  • S3：直接将 S0 与 Track N 做跨范式融合
    └────────────┬────────────────────────────┘
                 ▼
      [统一完整本地 CV 仲裁 & 跨轨融合 (S ⊕ N)]
        • 胜者立即晋升为新唯一父冠军
        • 严格打穿公榜且过本地冒烟即按配额变现
```

## 在 `autoresearch_core.rsi_daemon` 中的原生落地

1. **配置双轨与多槽并发**（`.rsi_daemon/config.json`）：
   - 设置 `"max_parallel_waves": 2`（或 `3`，匹配物理槽位数）；
   - 设置 `"open_source_sota": {"score": 0.792, "label": "public_sota_0.792", "mutation_variants": 3}`；
   - 在 `"sota_fork_lineages"` 中挂入 `S0_repro`、`S1_mutate`、`S2_mutate`、`S3_fuse`，与 `"lineages"` 中的 `Track N` 并存。
2. **动态更新外部开源最高分**：
   ```bash
   python3 -m autoresearch_core.cli rsi set-sota --root /path/to/project --score 0.792 --label public_sota_0.792 --mutation-variants 3
   ```
3. **自动双轨调度与毕业**：
   - 一旦 `open_source_sota` 严格领先 `best_score`，守护引擎立刻发出 `SOTA_FORK_REQUIRED` 信号并在并行槽位中强制将 `Track S`（`sota_fork`）与 `Track N`（`native`）同屏并行调度；
   - 一旦 `S1/S2/S3` 或 `S ⊕ N` 反超开源 SOTA，状态自动毕业为 `LEADING_SOTA`，恢复全谱系 UCB 探索。
