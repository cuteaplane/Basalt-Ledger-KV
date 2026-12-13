# Basalt Ledger KV

**只带三分之一的笔记，开卷考试还能过几题？**

我们让原版 Qwen4-35B-A3B 读完 128K 模拟日志，先整理缓存，再给它做工单。保留标识符和编号之间的整段文字后，单会话的 **KV 与索引映射省了 66.5%**，64 题通过 58 题。三组用同一份 NVFP4 权重和 INT8 KV，无需微调。

| 怎么留 | 预填后映射 | 通过工单 |
| --- | ---: | ---: |
| `full` 全部保留 | 1,510 MiB | 56 / 64 |
| `joined` 连同中间文字及两端各一页 | **506 MiB** | **58 / 64** |
| `fields` 只选标识符和编号所在页 | 326 MiB | 42 / 64 |

把 KV 缓存想成一盒索引卡。K 像标签，V 像内容。普通完整缓存里，即使这次回答主要靠几张卡，整盒仍占显存。这里先按日志格式挑卡，再把留下的卡排紧，保留原来的位置关系，让显卡收回空出的页。两个筛选方案都保留工具说明和最近一段历史。

例如 `青松 对应的七位代码为 5218406`。只留两头能省更多空间，但碰上行文顺序变化，模型更容易把编号配错。保留中间文字的办法在这组题上表现更稳。

**能说明什么？** 跟完整缓存逐题比，4 题由错转对，2 题由对转错。样本只有 4 段合成日志，不能据此说模型变聪明了。节省量只算预填后的 KV、缩放和索引映射。仍要先读完整历史，首次预填峰值和整卡显存另计。当前补丁仅支持单卡离线回放。

## 自己验证

```bash
git clone https://github.com/bishikira/Basalt-Ledger-KV.git
cd Basalt-Ledger-KV
python3 scripts/verify_results.py
```

- **看成绩**　上面的命令只用 Python 标准库重算已记录的数据。下载后直接打开 [results/index.html](results/index.html) 查看图表，逐题结果见 [episodes.csv](results/episodes.csv)。
- **跑模型**　按[从零复现](docs/reproduce.md)下载指定版本，先验输入，再跑 16 题或全部 64 题。[AI 操作指南](AGENTS.md)和[版本清单](artifacts.json)给出命令、哈希与验收值。
- **看实现**　[Basalt 补丁](patches/basalt-kv.patch) · [引擎及协议](docs/engine.md) · [工单与判分](docs/benchmark.md) · [全部实验，包括小模型和微调对照](docs/results.md)

## 来源与许可

灵感来自 [Ledger](https://github.com/Mr-Skeleton-Max/Ledger)。原版 Ledger 按 token 保留最近一次出现，本项目的 35B 实验在完整预填后按日志字段选页。这两条路线的结果分开报告。

本项目原创部分沿用 Ledger 的 [Apache-2.0](LICENSE)。[Basalt](https://github.com/jesdga95/basalt) 衍生代码保留 [MIT 许可](LICENSES/Basalt-MIT.txt)。详见 [NOTICE](NOTICE)。仓库不含权重或适配器。

**English** · An offline KV compaction patch for Basalt with a reproducible 128K synthetic tool-use benchmark. Same stock Qwen4-35B-A3B weights, 1,510 → 506 MiB of post-prefill KV and index mappings, 56 → 58 of 64 tasks passed. No claim of lower peak VRAM or improved general ability.
