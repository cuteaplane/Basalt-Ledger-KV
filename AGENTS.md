# Reproduce the Basalt KV benchmark

Run from the repository root. [README](README.md) gives the scope. [Pinned inputs](artifacts.json) and [the command sequence](docs/reproduce.md) cover the original NVFP4 Qwen4-35B-A3B pack with INT8 KV. Weights and raw inference logs are external.

1. **Saved results.** Run `python3 scripts/verify_results.py` and `python3 -m unittest discover -s tests`. Run `python3 agent-exam/verify.py` for the historical 32-task comparisons. All three checks use the standard library. Expect 17 tests, `mapped_mib=[1510,506,326]`, `joined_savings_percent=66.49` and `joined_changes=[4,2]`.
2. **Regenerate CPU inputs.** Use Python 3.12 and `requirements-bench.txt`. Set `TOK` to the pinned tokenizer-compat directory. Run `python scripts/check_assets.py --tokenizer "$TOK"` and `python -m bench check --tokenizer "$TOK"`. Expect twelve matching sets of hashes. Selection belongs in `bench/inputs.py` and must use the history alone, before any question is seen.
3. **Replay on GPU.** Use a separate checkout at `basalt.commit`. Follow [steps 3 and 4](docs/reproduce.md) to build, check all four CTests, verify the model hash, run one 16-task sample and then all policies. Use a new output directory for each run. The 16-task target is 14 passes at 506 MiB.
4. **Compare.** Inspect `summary.json` and report per-policy passes, mapped MiB and any changed task IDs. The three baseline results are 56, 58 and 42 passes out of 64 in `full`, `joined` and `fields` order. Keep new results separate from `results/` so that regressions remain visible.

Always distinguish saved-score verification, input verification and actual GPU execution. Only the last one runs the model. Measure `group_after / 1048576` per session after full prefill. The scope excludes peak VRAM, model weights and workspace. This offline patch does not enable online eviction in the server. The 64 synthetic tasks share four histories.


[Historical agent exams](docs/agent-exam.md) cover two distinct tests. The BFCL v3 subset uses full KV for both weights and yields 10/32 versus 11/32. Only the work-order exam overlaps the first batch of the 64-task benchmark. The four earlier work-order configurations all passed the same 30 of 32 tasks. Keep these results separate.

[Decode speed](speed/README.md) is measured after the first token. Run `python3 speed/verify.py` for all 615 model calls and `python3 -m bench.decode --csv speed/fixed.csv` for fixed continuations. Keep throughput separate from task completion time and prefill latency.
