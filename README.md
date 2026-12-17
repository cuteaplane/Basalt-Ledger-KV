# Basalt Ledger KV

> [!NOTE]
> 本仓库原为疑似B站站长碧诗（[bishikira](https://github.com/bishikira)）的 [Basalt-Ledger-KV](https://github.com/bishikira/Basalt-Ledger-KV) 的 Fork。2026 年 12 月 17 日，原仓库已无法公开访问，本仓库也不再显示 Fork 标识，疑似原仓库删除之后被Github设为Upstream。
>
> 此处保留原项目的代码、实验记录、提交历史及许可证，供查阅。项目及实验成果归原作者。若您是该仓库权利人，需要我配合删库等，请开issue说明情况。
> 
> 原 B 站视频：[qwen4但是上下文](https://www.bilibili.com/video/BV1SoCCzNER8/)（被设为仅自见）
>
> 原视频简介中提供了原仓库链接。
>
> 

## 原视频存档

碧诗于 B 站发布的相关视频目前已设为仅自己可见。以下保留原视频封面及观看记录截图，供查阅。

- 视频标题：qwen4但是上下文
- UP 主：碧诗
- BV 号：`BV1SoCCzNER8`
- 原视频链接：https://www.bilibili.com/video/BV1SoCCzNER8/

### 原视频封面

![原视频封面](cover.png)

### 历史观看记录

![B站历史观看记录](history.png)

视频及封面的相关权利归原权利人所有。

**让原生窗口 1M 的千问查到 4M 日志里的原文。** 在合成工具日志中，原版 Qwen4-35B-A3B 按标识符查号答对 **64/64** 题，其中 48 条记录在最后 1M 之外。模型权重和原生窗口保持不变。

[复现实验](recall/README.md) · [逐题成绩](recall/results/README.md) · [多轮性能](recall/agent_perf/README.md) · [AI 操作指南](AGENTS.md)

## 程序怎么处理历史

完整 KV 要先让模型读完日志，后续提问复用整段缓存。回读版把原文留在文件里，由 CPU [按标识符建立索引](recall/restore.py)，**只把命中的原文和当前对话交给模型**。

![CPU 给原始日志建立位置索引。收到问题后，程序按标识符找到第 64,113 行，把原文、问题和本组历史交给千问，模型回答 1795664。](docs/lookup.svg)

同一标识符有多次赋值时，程序取最后一条。[连续追问](recall/dialogue.py)会带上之前查到的原文和模型的实际回答。4M 四轮测试中，单次输入最长 **430 个 token**。目前适合带明确标识符的日志。[没有编号时会怎样？](recall/results/README.md#追问原来的原因)

## KV 能省多少？

在同一份 1M 日志上跑 16 组四轮追问，回读版的单会话显存估算**减少 99.24%**，约为原来的 **1/131**。按最长输入计算，纯 KV 数据量减少 **99.96%**。

| 四轮测试 | 输入纯 KV | 单会话显存估算 | 四轮全对 |
| --- | ---: | ---: | ---: |
| 1M 完整 KV | 10,540.38 MiB | 约 12,139 MiB | 10/16 组 |
| 1M 按需回读 | 4.27 MiB | **92.67 MiB** | **16/16 组** |
| 4M 按需回读 | 4.35 MiB | **92.67 MiB** | **16/16 组** |

显存按 Basalt 会话槽位估算，含索引、状态和预留空间，排除模型权重、全局工作区与 CPU 存储。4M 原文另占 12.58 MiB，CPU 索引另计。4M 只测外部回读。[计算方法与引擎记录](recall/memory.md)

## 智能体实测

- **连续查号**　在 1M 日志上，双方准备好后，64 轮累计从 4.412 秒降到 4.252 秒。回读每轮重发对话，到第 4 轮慢了 4.55 毫秒。[逐轮对照](recall/README.md#连续四轮对话)
- **工具调用**　另一个实验用 [Basalt 补丁](patches/basalt-kv.patch)在读完 128K 日志后裁剪 KV 页。映射节省 66.49%，解码快 4.09%。单工单通过数从 56/64 提高到 58/64，三轮双工单从 26/32 提高到 30/32。[智能体考试](docs/agent-exam.md) · [解码测速](speed/README.md) · [裁剪复现](docs/reproduce.md)

实验使用原版 NVFP4 权重和 INT8 KV，无需微调。灵感来自 [Ledger](https://github.com/Mr-Skeleton-Max/Ledger)（[原作者视频](https://www.bilibili.com/video/BV1voCLzaEbf/)）。原创部分采用 [Apache-2.0](LICENSE)，Basalt 衍生部分保留 [MIT](LICENSES/Basalt-MIT.txt)。[NOTICE](NOTICE)
