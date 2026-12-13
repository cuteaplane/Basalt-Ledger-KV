# Basalt Ledger KV

[Ledger 原项目视频 · B 站 @skeleton_x](https://www.bilibili.com/video/BV1voCLzaEbf/)　·　[Ledger 源码](https://github.com/Mr-Skeleton-Max/Ledger)　·　[本实验复现步骤](docs/reproduce.md)

## 原生窗口 1M，能查到 4M 日志里的原文吗？

**能。** 原版 Qwen4-35B-A3B 在 4,194,304 个 token 的外部工具日志中，按标识符查号 **64/64**，一次跨四段查四个号码 **16/16 组全对**。把每组拆成连续四轮，带着模型刚才的回答继续问，仍有 **16/16 组全对**。三种问法共用目标，分别计分。

![外部日志均分四段，每段答对 16 题。最后 1M 以外的 48 条记录全部找回。](docs/history.svg)

模型的[原生上限](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/docs/models/qwen4-35b-a3b.md)仍是 1,048,576 个 token。**扩大到 4 倍的是能查到的历史范围。** 这次 4M 四轮实验，模型单次最多收到 430 个 token。4M 只测了外部日志回读，没有完整 KV 对照。全部使用原版 NVFP4 权重、INT8 KV，未经微调。

[自己重建 4M 日志](recall/README.md) · [逐题召回](recall/results/README.md) · [多轮请求耗时](recall/agent_perf/README.md) · [AI 复现指南](AGENTS.md)

### 书桌和书架

显存像书桌，完整 KV 给已经读过的文字留下一摞卡片。我们试了两种办法。

- **先查书架**。原始日志放在模型外，CPU 记录标识符和原文的字节位置。问题来了，取出匹配行，让模型读原文、写答案。例子里的 `ash-r415-upper` 对应第 64,113 行，千问回答 `1795664`。保留原始文件后，130,241 行逐行重建，13,191,485 字节和 SHA-256 全部一致。索引本身不能代替原文。
- **整理书桌**。128K 工单实验先用模型读完日志，再由 Basalt 保留相关字段及连接它们的 KV 页。它节省预填后的显存，仍要付出完整预填的成本。下方工单成绩单独报告。

### 同题对照，回读能找回多少？

每题给出一个明确的键。模型回复里只有一种独立七位数，且等于目标值才计入**单键召回率**。四键题按指定顺序全部答对才得分。合成题只衡量可定位的记录查询。

| 历史 | 完整 KV 单键 | 回读单键 | 完整 KV 四键 | 回读四键 | 单键耗时中位数，完整 → 回读 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128K | 63/64 | 63/64 | 15/16 | 16/16 | 48.3 → 59.3 ms |
| 1M 两份日志 | 95/128（74.2%） | **128/128（100%）** | 4/32 | **32/32** | 69.2 → 59.6 ms |
| 4M 外部日志 | — | **64/64** | — | **16/16** | 仅回读 56.8 ms |

这里的完整 KV 已经预填，回读已经建好索引。1M 若要求整条回复与答案完全一致，则是 92/128 和 127/128。另在 4M **独立复跑**时，64 个单键加 16 个四键请求共 5.776 秒，加一次建索引共 6.055 秒。题间不带历史回答。[全部独立请求及 P95](recall/README.md#6-连续发起独立请求的速度)

**显存另测。** 1M 离线回放保留头部 68 个位置和最后 512 个位置，提问时再补原文。单会话分配估算从 12,170.17 降至 100.51 MiB，单键从 48/64 到 63/64。此处排除了权重、工作区、预填峰值、CPU 日志和索引。上表只送命中行，不能套用这个显存数字。[测量范围](recall/results/README.md)

### 连着问，时间花在哪儿？

把一组四键拆成四次请求，每次给出一个键，保留此前真实问答。每种方法跑 16 组，64 轮都各生成 8 个 token。1M 用同一份 A 卷。4M 的键来自它自己的四段日志。

| 方案 | 全对组数 | 首 token 中位 | 第 1 → 4 轮完成中位 | 64 轮合计 | 加一次准备 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M 完整 KV | 10/16 | 38.45 ms | 68.39 → 70.48 ms | 4.412 s | 47.930 s |
| 1M 回读 | **16/16** | 46.98 ms | 56.67 → 75.03 ms | 4.252 s | 4.328 s |
| 4M 回读 | **16/16** | 46.37 ms | 56.20 → 74.65 ms | 4.211 s | 4.493 s |

1M 完整 KV 首次传入前缀、预填和建检查点用了 43.518 秒，回读建索引用了 76.53 毫秒。两边都准备好以后，64 轮总计只差 **0.160 秒**。完整 KV 能接着用上一轮的缓存，回读每轮重发短对话，第四轮反而慢了 4.55 毫秒。文件已在系统缓存中，单卡串行，不含加载模型和准备数据。[逐轮明细、计时边界与复跑命令](recall/README.md#连续四轮对话)

### 智能体多次请求，省时也可能丢分

以下三组均为 128K，统计准备完成后的离线请求。整段用时取各会话累计耗时的中位数。双工单由模型调用模拟工具，改派和预订按脚本连续追问。

| 任务 | 方法 | 模型请求 | 整段全对 | 整段耗时 |
| --- | --- | ---: | ---: | ---: |
| 三轮双工单 | 完整 → 保留关联 KV | 191 → 190 | 26/32 → 30/32 | 1.735 → 1.319 s |
| 十二轮改派 | 完整 → 直接回读 | 144 → 144 | 10/12 → 5/12 | 21.644 → 5.884 s |
| 十二轮改派 | 回读并注明先后顺序 | 144 | 11/12 | 6.789 s |
| 四轮短预订 | 完整 → 先查原文 | 192 → 192 | 42/48 → 47/48 | 0.465 → 1.590 s |

- **双工单**只取双方均通过的 26 组，各 156 次请求、78 次工具调用，用时 1.637 → 1.319 秒。保留关联少生成了 1,417 个 token。单看 32 对追加输入相同的首请求，等到第一个 token 的中位时间缩短 **3.61%**。
- **连续改派**每轮新增 528–560 个无关 token，少读长回执省时。顺序提示来自同题错例分析，仍需新题验证。短预订的首轮要补读证据，第一次请求就花了约 1.1 秒。[1,773 次模型请求和准备时间](recall/agent_perf/README.md)
- **“记得带橘子，还记得为什么吗？”** 在 24 组寄存对话中，第三轮重新搜索会串到别的物品，原因答对 0/24。沿用原文后同题回到 20/24。相似备注增至 96 条，完整 KV 有 19/24 组全对，保留部分备注再补查有 17/24。没有明确编号时，找到正确的那一页仍是难点。[指代测试](recall/results/README.md#追问原来的原因)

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

## Basalt 怎样整理已读完的 KV？

把 KV 缓存想成一盒索引卡。K 像标签，V 像内容。普通完整缓存里，即使这次回答主要靠几张卡，整盒仍占显存。这里先按日志格式挑卡，再把留下的卡排紧，保留原来的位置关系，让显卡收回空出的页。两个筛选方案都保留工具说明和最近一段历史。

例如 `青松 对应的七位代码为 5218406`。只留两头能省更多空间，但碰上行文顺序变化，模型更容易把编号配错。保留中间文字的办法在这组题上表现更稳。

节省量只算预填后的 KV、缩放和索引映射。仍要先读完整历史，首次预填峰值和整卡显存另计。当前补丁仅支持单卡离线回放。

## 自己验证

```bash
git clone https://github.com/bishikira/Basalt-Ledger-KV.git
cd Basalt-Ledger-KV
python3 recall/results/verify.py
python3 -m recall.timing
python3 recall/agent_perf/verify.py
python3 -m unittest recall.test_recall
python3 scripts/verify_results.py
python3 agent-exam/verify.py
python3 speed/verify.py
```

- **看成绩**　前四条核对日志实验、请求计时和 CPU 逻辑，后三条分别复核 64 题工单、两场 32 题考试和解码速度，只用标准库。下载后直接打开 [results/index.html](results/index.html) 查看图表，逐题结果见 [episodes.csv](results/episodes.csv)。
- **跑模型**　按[从零复现](docs/reproduce.md)下载指定版本，先验输入，再跑 16 题或全部 64 题。[AI 操作指南](AGENTS.md)和[版本清单](artifacts.json)给出命令、哈希与验收值。
- **看实现**　[Basalt 补丁](patches/basalt-kv.patch) · [引擎及协议](docs/engine.md) · [工单与判分](docs/benchmark.md) · [小模型和微调对照](docs/results.md)

## 来源与许可

灵感来自 [Ledger](https://github.com/Mr-Skeleton-Max/Ledger)。原版 Ledger 按 token 保留最近一次出现。本项目分别测试外部日志回读和预填后按字段选页，单独报告各自成绩。

本项目原创部分沿用 Ledger 的 [Apache-2.0](LICENSE)。[Basalt](https://github.com/jesdga95/basalt) 衍生代码保留 [MIT 许可](LICENSES/Basalt-MIT.txt)。详见 [NOTICE](NOTICE)。仓库不含权重或适配器。

**English** · Stock Qwen4-35B-A3B with a native 1M window retrieved 64/64 explicit keys from a 4M-token external journal. Four-turn lookup passed 16/16 groups with at most 430 input tokens per request. There is no native 4M baseline. See the [reproduction guide](recall/README.md) and [multi-request benchmarks](recall/agent_perf/README.md).

An offline KV compaction patch for Basalt with a reproducible 128K synthetic tool-use benchmark. Same stock Qwen4-35B-A3B weights, 1,510 → 506 MiB of post-prefill KV and index mappings, 56 → 58 of 64 tasks passed, 325.73 → 339.06 tokens/s during decode after the first token. No claim of lower peak VRAM or improved general ability.
