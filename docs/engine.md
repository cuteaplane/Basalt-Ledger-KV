# 在 Basalt 上复现 KV 压缩

[Basalt 上游源码](https://github.com/jesdga95/basalt/tree/c696074aa19b348df8efcdf2ce5da31f3a61293e) · [补丁](../patches/basalt-kv.patch) · [Basalt MIT 许可](../LICENSES/Basalt-MIT.txt) · [工单复现](benchmark.md) · [已有结果](results.md)

补丁为 Qwen4 添加单卡离线回放。模型先读完整历史，脚本只根据历史选出要留的页。引擎在第一个问题到来前搬移这些页，释放尾部映射，再从同一段历史回答多个问题。两组都用相同的 NVFP4 权重和 INT8 KV。压缩只改变历史页的数量，不降低每个值的位宽。

这条路径只在指定 `--record-replay` 时启用。默认服务、模型文件格式和常规生成流程保持原样。首次预填仍需要完整缓存。这里没有实现在线滚动淘汰，也没有让模型重新读取已丢弃的页。

## 1. 构建和自检

以下命令从本仓库根目录执行，另建一份 Basalt 源码。按上游要求准备 Linux x86-64、支持 AVX2 的 CPU、Blackwell GPU（sm_120）、CUDA Toolkit 13、GCC 13+、CMake 3.24+、Ninja 和 Python 3.12+。本次验证用 RTX PRO 6000 Blackwell Workstation Edition、驱动 595.112.07、CUDA 13.0.88、GCC 13.3 和 CMake 4.1.2。

```bash
BASALT=../basalt-kv-src
git clone https://github.com/jesdga95/basalt.git "$BASALT"
git -C "$BASALT" checkout --detach c696074aa19b348df8efcdf2ce5da31f3a61293e
CUDA_VISIBLE_DEVICES=0 CMAKE_BUILD_PARALLEL_LEVEL=8 bash scripts/build.sh "$BASALT"
"$BASALT/bin/basalt" --list-flags 2>&1 | grep '^--record-'
```

期望看到 `--record-replay`、`--record-stdin`、`--record-trace`、`--record-extra` 四项。版本号仍为上游 v0.7.2。工单程序需要 `$BASALT/bin/basalt` 和 `$BASALT/data/profiles/qwen4exp-40x256.prof`，模型包另按[工单说明](benchmark.md)准备。

- 只检查和应用补丁时运行 `bash scripts/build.sh "$BASALT" --apply-only`。脚本会核对上游提交，首次应用需要干净的工作树。已应用同一补丁后可重复运行构建命令。
- 脚本使用 `$BASALT/build-ledger` 和 Ninja，仅编译 `qwen4exp` 引擎及相关测试。其余参数传给 CMake 配置步骤。多套 CUDA 并存时先查 `nvcc --version`。第一次配置就指定 `-DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME"`，让 `CUDA_HOME` 指向 CUDA 13。若 cuBLAS 在另一个目录，另传 `-DCUDA_cublas_LIBRARY:FILEPATH="$LIB/libcublas.so.13" -DCUDA_cublasLt_LIBRARY:FILEPATH="$LIB/libcublasLt.so.13"`，并让动态链接器能找到这些库。
- CTest 应显示 `kv_arena_test`、`record_kv_test`、`version_flag_test`、`list_flags_test` 四项均为 `Passed`。GPU 测试返回 77 时会显示 `Skipped`，此时尚未验证 GPU 路径。测试不依赖模型。新增的测试逐页核对 K、V、缩放值和索引，覆盖尾部剩余 0 到 3 个位置及释放后的重新映射。

## 2. 跑一次交互回放

跑完整工单直接用 [`python -m bench run`](benchmark.md)。如需对接自己的程序，可以先按同一说明设置本地分词器目录 `TOK` 和原版模型包路径 `MODEL`，用以下命令生成输入并单独检查引擎。选择未使用过的输出目录。

```bash
OUT=../kv-input-example
python -m bench check --tokenizer "$TOK" --out "$OUT" --seeds 81341027 --policies joined
INPUT="$OUT/81341027-joined"
N=$(wc -w < "$INPUT/input.ids")
printf '0\n' | CUDA_VISIBLE_DEVICES=0 "$BASALT/bin/basalt" \
  --model "$MODEL" --expert-profile "$BASALT/data/profiles/qwen4exp-40x256.prof" \
  --tokens-file "$INPUT/input.ids" --record-replay "$INPUT/input.replay" \
  --gpu 0 --kv int8 --spec 0 --greedy --prefill 8192 --max-context "$((N + 2048))" \
  --max-new 256 --ple-io ram --adapt-swaps 0 --reproducible --eos-ids 248046,248044 \
  --record-stdin --record-trace
```

这里的 `0` 让引擎在输出 `record_kv` 后结束，只验证预填和压缩。种子 81341027 的 `joined` 应有 `prefix 131459 cells 38995` 和 `reserve 2048`。比较基准时将生成命令和输入目录的 `joined` 改为 `full`，并选一个新输出目录。

实际交互参见 [`bench/engine.py`](../bench/engine.py)。启动后等待 `record_kv`，每次向标准输入发送一行 `L id_1 … id_L` 并刷新。发送内容应覆盖共享前缀之后的整个分支，包括模型上次生成的原始 token 和工具返回。满足 `1 ≤ L ≤ reserve - max_new`。读到对应的 `record_answer` 再发下一行。单独一行 `0` 结束。非法请求会使进程失败退出。

- `exam_branch i reused n total m` 由 `--record-trace` 启用。上一轮已提交的所有 token 必须是本次分支的精确前缀，才能复用这 n 个位置。上轮最后一个输出尚未提交。切换到其他问题会恢复共享前缀检查点。
- `record_answer mode i first_ms rest_ms id_1 …` 给出分支名、从 0 开始的请求序号、首 token 和后续生成耗时，以及输出 token。协议行在标准输出，其余引擎日志按标签过滤。

## 3. 自定义保留规则与静态回放

`--tokens-file` 接收共享前缀的 N 个十进制 token ID，含系统提示和工具定义。`--record-replay` 接收以下按空白分隔的文本。生成器见 [`bench/inputs.py`](../bench/inputs.py)。

| 顺序 | 数据 | 含义 |
| --- | --- | --- |
| 1 | `Q4REC1 N mode G Q R W T` | 前缀长度、模式、保留页数、问题数、计时重复次数、预热步数、计时步数 |
| 2 | G 个页号 | 每页 4 个 token，从 0 开始，严格递增，页号小于 `floor(N / 4)` |
| 3 | W + T 个 ID | 计时用的固定续写。即使 R 为 0，也要给出至少 1 个 ID，T 至少为 1 |
| 4 | Q 组 `L id_1 … id_L` | 各问题完整后缀，长度至少为 1 |

`mode=0` 使用全量 KV，写 G=0。`mode=1` 只跑压缩分支。`mode=2` 共享一次预填，先跑全量，再跑压缩。压缩要求 G≥1。未满 4 个 token 的尾页自动保留，压缩后有效位置数为 `4G + N % 4`。工单交互只接受模式 0 或 1，写 Q=1、R=W=0、T=1，页号后写占位续写 `1` 和占位问题 `1 1`。实际问题由标准输入提供。

静态回放移除 `--record-stdin --record-trace`，把真实问题写入文件。每题从共享前缀开始。引擎按最长后缀加 `--max-new` 计算预留量，启用计时时还要能容纳第一题加 W+T 个位置。令 R>0 会用第一题逐次恢复检查点并强制输入固定续写，输出 `record_ms mode repeat ms_per_token`。另跑贪心回答用于判分。

多档对比可在模式 2 下追加一个或多个 `--record-extra FILE`。附加文件选模式 1 或 2，N、问题和计时输入须与主文件相同。引擎只跑一次全量基准，按参数顺序逐个从原始快照恢复并压缩。用 `multi_replay k` 区分各档，主文件为 0。多档模式与标准输入互斥。额外的 GPU 快照会推高峰值，大小见 `multi_snapshot_bytes`。

## 4. 读懂显存统计

K、V、缩放值及 QSA 索引按相同页号搬移。循环状态和末尾的部分索引行保留，解码物理位置从 `cells` 继续，RoPE 加上 `prefix - cells`，使新 token 保持原来的逻辑位置。核心实现位于补丁的 `src/models/qwen4exp/measure/record_kv.hpp`，回放及检查点逻辑见同目录 `record_replay.cpp`。

| `record_kv` 字段 | 如何使用 |
| --- | --- |
| `group_before`、`group_after` | 单会话 KV、缩放值和索引的 GPU 映射字节，包含对齐和续写余量。报告用此口径 |
| `released_bytes` | 两者之差。平坦分配无法归还映射，不能只凭 `cells` 减少推断显存释放 |
| `mapped_before`、`mapped_after` | 还计入独立的 `rope_bytes`，位置编码映射始终保留 |
| `kv_bytes`、`index_bytes`、`fixed_bytes` | 分别统计 KV 页及缩放值、索引数据、固定会话状态的有效负载。与映射统计有重叠 |
| `scratch_bytes`、`prefill_ms`、`move_ms` | 临时搬移空间、预填时间、压缩操作耗时 |

例如 `81341027/joined` 的映射从 1,583,349,760 字节变为 530,579,456 字节，除以 2²⁰ 得到 1,510 和 506 MiB。按 `1 - group_after / group_before` 计算，节省 66.49%。模型权重、固定状态、RoPE、临时工作区和多档快照均在这个数字之外。整卡占用和峰值需另测。
