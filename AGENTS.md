# Reproduce the Basalt KV benchmark

Run from the repository root. [README](README.md) gives the scope. [Pinned inputs](artifacts.json) and [the command sequence](docs/reproduce.md) cover the original NVFP4 Qwen4-35B-A3B pack with INT8 KV. Weights and raw inference logs are external.

## External journal lookup

Run these checks with the Python 3.12 standard library. They read saved observations or run CPU tests.

- `python3 recall/results/verify.py` checks [independent queries](recall/results/README.md). The two 1M journals together give 95/128 single-key hits with full KV and 128/128 with lookup. The 4M archive has lookup results only.
- `python3 -m recall.timing` checks 560 independent requests and 192 turns of dialogue. On 1M A, 10/16 full-KV conversations and 16/16 lookup conversations answered all four turns correctly. Run `python3 -m unittest recall.test_recall` for the CPU tests.
- `python3 recall/agent_perf/verify.py` summarizes 1,773 calls from [separate 128K tasks](recall/agent_perf/README.md). Only the dual-ticket test uses model-selected tools. These traces support score and timing checks only.

Follow [recall/README.md](recall/README.md) to regenerate inputs, verify byte recovery and rerun inference. Preserve the source journal. The Python client retrieves matching lines at query time and uses Basalt's regular `--serve` protocol. Treat 4M as the external journal length. Keep the separate 1M memory replay apart from the service scores.

## Offline 128K compaction

1. **Saved results.** Run `python3 scripts/verify_results.py` and `python3 -m unittest discover -s tests`. Run `python3 agent-exam/verify.py` for the historical 32-task comparisons. All three checks use the standard library. Expect 17 tests, `mapped_mib=[1510,506,326]`, `joined_savings_percent=66.49` and `joined_changes=[4,2]`.
2. **Regenerate CPU inputs.** Use Python 3.12 and `requirements-bench.txt`. Set `TOK` to the pinned tokenizer-compat directory. Run `python scripts/check_assets.py --tokenizer "$TOK"` and `python -m bench check --tokenizer "$TOK"`. Expect twelve matching sets of hashes. Selection belongs in `bench/inputs.py` and must use the history alone, before any question is seen.
3. **Replay on GPU.** Use a separate checkout at `basalt.commit`. Follow [steps 3 and 4](docs/reproduce.md) to build, check all four CTests, verify the model hash, run one 16-task sample and then all policies. Use a new output directory for each run. The 16-task target is 14 passes at 506 MiB.
4. **Compare.** Inspect `summary.json` and report per-policy passes, mapped MiB and any changed task IDs. The three baseline results are 56, 58 and 42 passes out of 64 in `full`, `joined` and `fields` order. Keep new results separate from `results/` so that regressions remain visible.

Always distinguish saved-score verification, input verification and actual GPU execution. Only the last one runs the model. Measure `group_after / 1048576` per session after full prefill. The scope excludes peak VRAM, model weights and workspace. The [Basalt patch](patches/basalt-kv.patch) enables offline `--record-replay` for the pinned Qwen4 engine. It leaves server eviction unchanged. The 64 synthetic tasks share four histories.

[Historical agent exams](docs/agent-exam.md) cover two distinct tests. The BFCL v3 subset uses full KV for both weights and yields 10/32 versus 11/32. Only the work-order exam overlaps the first batch of the 64-task benchmark. The four earlier work-order configurations all passed the same 30 of 32 tasks. Keep these results separate.

[Decode speed](speed/README.md) is measured after the first token. Run `python3 speed/verify.py` for all 615 model calls and `python3 -m bench.decode --csv speed/fixed.csv` for fixed continuations. Keep throughput separate from task completion time and prefill latency.
