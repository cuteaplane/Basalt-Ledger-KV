# Basalt Ledger KV

[Ledger 原项目视频 · B 站 @skeleton_x](https://www.bilibili.com/video/BV1voCLzaEbf/)　·　[Ledger 源码](https://github.com/Mr-Skeleton-Max/Ledger)　·　[本实验复现步骤](docs/reproduce.md)

**只带三分之一的笔记，开卷考试还能过几题？**

我们让原版 Qwen4-35B-A3B 读完 128K 模拟日志，先整理缓存，再给它做工单。保留标识符和编号之间的整段文字后，单会话的 **KV 与索引映射省了 66.5%**，**解码快了约 4.1%**，64 题通过 58 题。三组用同一份 NVFP4 权重和 INT8 KV，无需微调。

## 智能体测试成绩

### 128K 工作记忆 · 同一模型换缓存

智能体要从日志里找编号，调用模拟工具查全工单，按优先级正确操作一次，再交回正确回执。全部完成才算通过。每种策略都做同样的 64 题。

| 保留策略 | 单会话映射 | 节省 | 通过 | 通过率 | 解码 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` 全部保留 | 1,510 MiB | — | 56 / 64 | 87.5% | 325.73 |
| `joined` 保留字段之间的文字及两端各一页 | **506 MiB** | **66.5%** | **58 / 64** | **90.6%** | **339.06** |
| `fields` 只选标识符和编号所在页 | 326 MiB | 78.4% | 42 / 64 | 65.6% | 341.57 |

**笔记变薄了，写答案也快了一点。** 在这 64 题里，保留关联后每秒多生成约 13 个 token。另用同一张卡、同一串 token 复测，解码也快了 4.25%。这里只计首个 token 之后的生成，读日志、整理缓存和执行工具的时间另算。[测速方法和记录](speed/README.md)

逐题比较，`joined` 有 4 题由错转对，2 题由对转错。样本来自 4 段合成日志，不能据此认定模型能力提升。[逐题结果](results/episodes.csv) · [各批成绩与微调对照](docs/results.md)

### 多轮工具调用 · 完整缓存下换权重

从 BFCL v3 抽取 32 道多轮工具题。每段对话必须整题通过，满分 100 分。

| 权重 | 常规会话 | 缺少参数 | 通过 | 能力分 |
| --- | ---: | ---: | ---: | ---: |
| 原版 Qwen4-35B-A3B | 7 / 16 | 3 / 16 | 10 / 32 | 31.25 |
| AgentMemory 微调版 | 8 / 16 | 3 / 16 | 11 / 32 | 34.38 |

微调版多通过 1 道常规题。两组都用完整 KV，这份抽测只比较权重，不能用来衡量压缩效果或代表 BFCL 全榜。

另在 **首批 32 道工单** 上，原版和微调版各试了完整保留（1,510 MiB）和整行筛选（788 MiB）。四组都通过 **30 / 32，得 93.75 分**，错的是同两题。这 32 题已经计入上面的 64 题。整行筛选和后来的 `joined` 是两种策略。[两场考试的判分与记录](docs/agent-exam.md)

## 和普通 KV 缓存有什么区别？

把 KV 缓存想成一盒索引卡。K 像标签，V 像内容。普通完整缓存里，即使这次回答主要靠几张卡，整盒仍占显存。这里先按日志格式挑卡，再把留下的卡排紧，保留原来的位置关系，让显卡收回空出的页。两个筛选方案都保留工具说明和最近一段历史。

例如 `青松 对应的七位代码为 5218406`。只留两头能省更多空间，但碰上行文顺序变化，模型更容易把编号配错。保留中间文字的办法在这组题上表现更稳。

节省量只算预填后的 KV、缩放和索引映射。仍要先读完整历史，首次预填峰值和整卡显存另计。当前补丁仅支持单卡离线回放。

## 自己验证

```bash
git clone https://github.com/bishikira/Basalt-Ledger-KV.git
cd Basalt-Ledger-KV
python3 scripts/verify_results.py
python3 agent-exam/verify.py
python3 speed/verify.py
```

- **看成绩**　三条 Python 命令分别复核 64 题工单、两场 32 题考试和解码速度，只用标准库。下载后直接打开 [results/index.html](results/index.html) 查看图表，逐题结果见 [episodes.csv](results/episodes.csv)。
- **跑模型**　按[从零复现](docs/reproduce.md)下载指定版本，先验输入，再跑 16 题或全部 64 题。[AI 操作指南](AGENTS.md)和[版本清单](artifacts.json)给出命令、哈希与验收值。
- **看实现**　[Basalt 补丁](patches/basalt-kv.patch) · [引擎及协议](docs/engine.md) · [工单与判分](docs/benchmark.md) · [小模型和微调对照](docs/results.md)

## 来源与许可

灵感来自 [Ledger](https://github.com/Mr-Skeleton-Max/Ledger)。原版 Ledger 按 token 保留最近一次出现，本项目的 35B 实验在完整预填后按日志字段选页。这两条路线的结果分开报告。

本项目原创部分沿用 Ledger 的 [Apache-2.0](LICENSE)。[Basalt](https://github.com/jesdga95/basalt) 衍生代码保留 [MIT 许可](LICENSES/Basalt-MIT.txt)。详见 [NOTICE](NOTICE)。仓库不含权重或适配器。

**English** · An offline KV compaction patch for Basalt with a reproducible 128K synthetic tool-use benchmark. Same stock Qwen4-35B-A3B weights, 1,510 → 506 MiB of post-prefill KV and index mappings, 56 → 58 of 64 tasks passed, 325.73 → 339.06 tokens/s during decode after the first token. No claim of lower peak VRAM or improved general ability.
