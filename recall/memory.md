# 四轮查询的 KV 占用怎么算？

[回到首页](../README.md) · [四轮成绩和运行命令](README.md#连续四轮对话) · [逐轮输入长度](latency.csv)

同一张 RTX PRO 6000 Blackwell，原版 Qwen4-35B-A3B NVFP4，INT8 KV。每个方案都运行 16 组、每组 4 轮。比较节省比例时只取同一份 1M A 卷。4M 指外部日志长度，单独报告。

| 方案 | 最长输入 token | 输入纯 KV | 槽位容量 token | 槽位分配估算 |
| --- | ---: | ---: | ---: | ---: |
| 1M 完整 KV | 1,046,627 | 10,540.38 MiB | 1,048,515 | 约 12,139 MiB |
| 1M 回读 | 424 | 4.27 MiB | 2,614 | 92.67 MiB |
| 4M 回读 | 430 | 4.35 MiB | 2,614 | 92.67 MiB |

## 为什么 4.27 MiB 的 KV 要分配 92.67 MiB？

**纯 KV** 按该组最长一次输入计算，只含 K、V 和量化缩放值。每 4 个位置一页，最后一页向上取整。10 个 QSA 层，每层有 2 个 KV 头，每头 256 维。每个 INT8 值占 1 字节，每 64 个值共用 2 字节缩放值。每位置占用 `10 × 2 × 2 × 256 × (1 + 2/64) = 10,560` 字节。算法见 [Basalt 补丁中的计数和测试](../patches/basalt-kv.patch)。生成阶段新增的位置另计。按未取整的字节数比较，1M 的输入 KV 减少 99.96%。

**会话槽位** 还要为更多输入、生成、注意力索引和循环状态留空间。1M 和 4M 回读都设置了 2,614 个位置，因此分配量相同。完整 KV 使用弹性映射，长前缀读入后按需增加显存。下表按 [Basalt 加载计数](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/models/qwen4exp/load/sessions.cpp#L421-L431)和[运行时映射增量](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/models/qwen4exp/serve/kv.cpp#L595-L600)估算。

| 四轮运行日志 | 初始槽位字节 | 正式请求的弹性增量 |
| --- | ---: | ---: |
| `1m/full.log` | 120,712,704 | +12,024 MiB |
| `1m/engine.log` | 97,166,592 | 0 |
| `4m/engine.log` | 97,166,592 | 0 |

引擎预热曾扩容两次，均已退回初始的 4,096 个位置。正式预填后长前缀映射到 1,046,732 个位置。上表只计这次净增长。按该口径，1M 单槽位减少 **99.24%**。增量按整 MiB 输出，弹性映射与[固定槽位](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/models/qwen4exp/decode/session.cpp#L138-L150)对共享旋转位置编码表的记账也有差异，建议概括为约省 **99.2%**。

以上数据不含模型权重、全局工作区、CPU 原文和检索索引。整卡峰值需另测。[4M 文件](results/sessions.json)为 13,191,485 字节，约 12.58 MiB，需原样保留。

## 复核

从仓库根目录执行以下标准库代码。它读取公开的 192 轮输入记录，再用上表的引擎计数计算分配量。

```python
import csv
from pathlib import Path

with Path("recall/latency.csv").open(encoding="ascii", newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["mode"] == "dialogue"]

kv = []
slots = []
for name, arm, initial, growth in [
    ("1m", "full", 120712704, 12024),
    ("1m", "isolate", 97166592, 0),
    ("4m", "isolate", 97166592, 0),
]:
    lengths = [int(r["tokens"]) for r in rows if (r["corpus"], r["arm"]) == (name, arm)]
    assert len(lengths) == 64
    pages = (max(lengths) + 3) // 4
    kv.append(pages * 4 * 10560 / 2**20)
    slots.append(initial / 2**20 + growth)
    print(name, arm, max(lengths), round(kv[-1], 2), round(slots[-1], 2))

for label, values in [("Input KV", kv), ("Slot", slots)]:
    print(label, f"{1 - values[1] / values[0]:.2%}")
```

自己跑完[四轮推理](README.md#5-复跑四轮对话)后，可从输出目录核对加载时的字节数和容量，以及正式预填的净增量。

```bash
grep -E 'kv slot cuda|cells backed' "$DIR"/recall-chat/{1m/full,1m/engine,4m/engine}.log
```

## 早期实验为什么数字不同？

- [128K 工单](../docs/results.md)先预填再裁剪，统计 KV 与索引映射，1,510 → 506 MiB，节省 66.49%。
- [1M 离线回放](results/README.md#两个容易混淆的对照)保留 68 个头部位置和末尾 512 个位置，另预留 2,048 个位置。会话分配估算为 12,170.17 → 100.51 MiB，节省 99.17%。该组单键回读为 63/64。
- 本页的四轮回读每次发送问题、匹配行和本组历史，沿用上一轮的真实回答。它无需保留整份外部日志的 KV。
