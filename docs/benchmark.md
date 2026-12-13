# 复测原版 Qwen4 的 64 道工单

[运行器](../bench/__main__.py) 会生成合成历史、提交真实的逐轮请求、在内存中执行模拟工具，并独立判分。它只用原版 NVFP4 权重。默认运行 4 份历史 × 3 种策略，每份历史 16 道工单，共 192 次任务执行。每个策略都做独立预填，每组 16 题共用同一份干净检查点。

从仓库根目录执行命令。未指定 GPU 时 Basalt 使用第一个可见设备。不同实验应使用不同输出目录，防止旧记录混入。

## 第一步，在 CPU 上核对输入

推荐 Python 3.12。只跑单元测试时连分词器也不需要。

```bash
python3 -m unittest discover -s tests -p 'test_bench*.py' -v
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-bench.txt
```

按[下载说明](reproduce.md)取得固定版本的 Qwen4 分词器，设置 `TOK` 指向 `tokenizer-compat` 目录。只需这个目录里的 `tokenizer.json` 和 `chat_template.jinja`。对应 [Qwen/Qwen4-35B-A3B 的分词器目录](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat)。此步骤不读取模型权重或执行模型仓库的 Python 代码。

```bash
python scripts/check_assets.py --tokenizer "$TOK"
python -m bench check --tokenizer "$TOK"
```

预期有 12 行 `OK`。每组均会校验以下四个 SHA-256 和保留位置数，任一不匹配便退出。对照值取自 [memory.csv](../results/memory.csv) 中 `arm=base` 的相应行。

| 字段 | 计算对象 |
| --- | --- |
| history_sha256 | 131,072 个 token 的完整合成日志，UTF-8 编码 |
| cases_sha256 | 16 道工单的题面、目标、票据、优先级和预期操作 |
| prefix_sha256 | 含系统消息和工具定义的公共前缀，以十进制 token ID 写成一行 |
| replay_sha256 | 选中的四位置页及回放协议头 |

单独检查第一组时，可给命令追加 `--seeds 81341027 --policies joined`。再追加 `--out runs/inputs` 可写出引擎输入。默认 check 只做校验。

## 第二步，运行一个真实的 16 题样本

按[引擎说明](engine.md)构建带补丁的 Basalt。设置以下变量后，在同一终端中执行。

| 变量 | 所需内容 |
| --- | --- |
| TOK | 上一步已核对的 tokenizer-compat 目录 |
| BASALT | Basalt 源码树，包含构建完成的 bin/basalt |
| MODEL | [下载说明](reproduce.md)指定的约 34.38 GB 原始 Qwen4-35B-A3B-NVFP4.basalt 文件 |

```bash
python scripts/check_assets.py --tokenizer "$TOK" --model "$MODEL"
python -m bench run --tokenizer "$TOK" \
  --basalt "$BASALT/bin/basalt" --model "$MODEL" \
  --seeds 81341027 --policies joined --out runs/one
```

参考结果为 14/16，38,995 个位置，506 MiB。检查 `runs/one/summary.json`，其中 `changed` 是相对于已发布记录改变了通过状态的题号列表。空列表表示每道题的通过状态都一致。二进制的哈希会随构建工具链变化，不作为输入校验条件。

## 第三步，完整复测三档预算

```bash
python -m bench run --tokenizer "$TOK" \
  --basalt "$BASALT/bin/basalt" --model "$MODEL" \
  --out runs/all
```

| 策略 | 81341027 | 81341139 | 92851391 | 92851417 | 合计 | KV 与索引映射 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 15 | 15 | 15 | 11 | 56/64 | 1,510 MiB |
| joined | 14 | 15 | 15 | 14 | 58/64 | 506 MiB |
| fields | 8 | 14 | 11 | 9 | 42/64 | 326 MiB |

以上为原始测试的对照值。代码依据模型实际输出判分，在任务执行结束后才读取 [episodes.csv](../results/episodes.csv) 做比较。若硬件或内核版本导致输出变化，命令保留新结果，并在 `changed` 列出差异。合计分数相同也可能错在不同的题上。

发布前用本仓库补丁重编译 Basalt，再运行上述 12 组。192 次任务共发起 615 次模型交互，26,967 个生成 token ID、逐题判分和 KV 映射字节数均与原实验一致。对齐检查在原实验机器上完成。仓库提供输入哈希和逐题判分，未附原始引擎日志。

### 机器可读输出

| 相对输出路径 | 用途 |
| --- | --- |
| summary.json | runs 按种子和策略记录实测、参考分数与映射量；全部完成后才写 totals |
| SEED-POLICY/inputs.json | 4 个输入哈希及保留位置数 |
| SEED-POLICY/input.ids 和 input.replay | 送入 Basalt 的公共前缀和保留页 |
| SEED-POLICY/stats.json | 从 record_kv 读取的实际映射字节数、预留和张量统计 |
| SEED-POLICY/episodes.json | 每题 valid、found、needed、state_ok、receipt_ok、error_type 和步数 |
| SEED-POLICY/engine.log | 引擎输出，含生成 token ID 与分支复用记录，仅供本机诊断 |

## 实验约束

- [日志生成器](../bench/journal.py) 每 3 行生成 1 个键值记录，混入 5 种版式，名字和数字的顺序会变化。四个种子中的前两个用于早期探索，后两个用来复测冻结后的选择规则。每份日志的 16 道题共享历史，统计上存在相关性。
- [页选择器](../bench/inputs.py) 只读取公共历史。full 保留全部位置。fields 保留标识符与七位数字覆盖的所有页。joined 取同一行首个字段到末个字段的完整范围，并额外保留前后各一页。每页 4 个 token。压缩时始终保留工具说明、系统消息、最近 32 个位置及尾部未满页。这两种规则利用了固定的日志格式。
- 公共前缀含 388 个头部位置和 131,071 个历史位置。日志末尾换行随提问提交，以避免在分词合并处截断。所有策略都先完整预填，再在看到提问前决定可用位置，并为后续交互预留 2,048 个位置。绝对位置坐标不因搬移而改变。
- [工单判分](../bench/tasks.py) 每段各有 8 道单工单和 8 道双工单。模型必须按标识符和七位编号查全目标，从双工单选出优先级较高者，优先级至少为 50 时处理，否则暂缓。只允许一次成功变更，最终回复要带上正确的八位回执。允许重查。每题最多 6 步，每步最多生成 256 个 token。模型的工具名和参数只传入本地模拟器。
- [引擎交互](../bench/engine.py) 采用贪心、关闭思考和投机解码、INT8 KV、预填分块 8,192、PLE 放主机内存，单卡执行。遇到工具结果时保留模型原始输出 token，后续交互不做二次淘汰。通过 `--gpu 1` 可以显式设置子进程的 CUDA_VISIBLE_DEVICES。二进制若已移出源码树，用 `--expert-profile "$BASALT/data/profiles/qwen4exp-40x256.prof"` 指明对应文件。
- 映射量为 `group_after / 1048576`，包括 KV、缩放参数、索引、对齐与预留。仅统计单会话预填后映射的这一部分。模型权重、RoPE、固定状态、工作区和预填峰值另计。不要把 66.5% 直接套到整卡显存上。

## 常见问题

| 现象 | 检查顺序 |
| --- | --- |
| 输入 SHA-256 不匹配 | 检查 Qwen4 revision、tokenizer-compat 子目录、Python 版本和依赖锁定。先通过 CPU check |
| 未读到 record_kv 或参数无法识别 | 检查 engine.log 和 bin/basalt 是否为本项目的补丁版，核对 expert profile |
| 映射减少量为零 | 检查 GPU、驱动和弹性映射支持，查看 stats.json 的 group_before、group_after 和 released_bytes |
| 预填阶段显存不足 | 此方案先读满 128K，先腾出足够的预填显存。调低保留比例不能降低该峰值 |
| 模型输出与已发布结果不一致 | 先核对模型整包哈希，再按 changed 中的题号核对对应 episodes.json 和 engine.log |
