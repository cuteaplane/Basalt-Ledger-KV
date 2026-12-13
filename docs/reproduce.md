# 从零复现

按顺序在仓库根目录、同一 Bash 终端执行。前两步只用 CPU。已有本地资源时，把 `TOK`、`BASALT` 和 `MODEL` 指向相应路径即可。完整版本及文件指纹见 [artifacts.json](../artifacts.json)。

## 1 · 复核保存的成绩

```bash
python3 scripts/verify_results.py
python3 -m unittest discover -s tests
```

预期 17 个测试通过。核对 `joined_savings_percent` 为 66.49、`joined_changes` 为 `[4, 2]`。输出中的微调结果来自已存数据，下文只重跑原版 35B。

## 2 · 重建 128K 输入

使用 Python 3.12 和一个新的工作目录。只下载分词器的两个文件。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-bench.txt huggingface_hub
export DIR="$HOME/basalt-kv-repro"
mkdir -p "$DIR"
hf download Qwen/Qwen4-35B-A3B tokenizer-compat/tokenizer.json tokenizer-compat/chat_template.jinja \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir "$DIR/qwen"
export TOK="$DIR/qwen/tokenizer-compat"
python scripts/check_assets.py --tokenizer "$TOK"
python -m bench check --tokenizer "$TOK"
```

应有 12 行 `OK`。这一步验证 4 份日志在 3 种策略下的输入指纹和保留位置数。若有任何偏差，先检查版本和路径。

## 3 · 编译引擎

测试环境为 Linux x86-64、RTX PRO 6000 Blackwell（sm_120）、CUDA 13、GCC 13、CMake 4.1 和 Ninja。显存要容纳完整预填。多套 CUDA 共存时参考[引擎说明](engine.md)。

```bash
export BASALT="$DIR/basalt"
git clone https://github.com/jesdga95/basalt.git "$BASALT"
git -C "$BASALT" checkout --detach c696074aa19b348df8efcdf2ce5da31f3a61293e
CUDA_VISIBLE_DEVICES=0 bash scripts/build.sh "$BASALT"
```

四项 CTest 都应为 `Passed`。`Skipped` 表示缺少对应的实测。补丁应用于刚克隆的 Basalt 源码，编译产物位于 `$BASALT/bin`。

## 4 · 下载原版模型包并跑工单

[原版 NVFP4 文件](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/8d5b27684bcfd9c4950f443ac727a8802716aa4d)约 34.38 GB。上游同名文件有多个版本，请使用下方固定版本。

```bash
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt \
  --revision 8d5b27684bcfd9c4950f443ac727a8802716aa4d --local-dir "$DIR/pack"
export MODEL="$DIR/pack/Qwen4-35B-A3B-NVFP4.basalt"
python scripts/check_assets.py --tokenizer "$TOK" --model "$MODEL"

python -m bench run --tokenizer "$TOK" --basalt "$BASALT/bin/basalt" \
  --model "$MODEL" --gpu 0 --out "$DIR/one" --seeds 81341027 --policies joined
```

先看 `$DIR/one/summary.json`。参考值为 14/16，38,995 个位置，506 MiB。再运行三种策略各 64 题。

```bash
python -m bench run --tokenizer "$TOK" --basalt "$BASALT/bin/basalt" \
  --model "$MODEL" --gpu 0 --out "$DIR/all"
cat "$DIR/all/summary.json"
```

[按种子核对得分](benchmark.md)。每次运行使用新的输出目录。若 `changed` 非空，请保留结果，对照相应题号的模型输出和工具回执。跨机器或不同内核可能产生差异。

发布前在原实验机器上，用补丁重新编译并重跑了 192 次任务。615 次交互生成的 26,967 个 token ID 与原始记录逐个相同。仓库只附逐题判分和汇总统计，离线验证可核对分数及映射，不做逐 token 比对。
