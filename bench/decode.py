"""Single-GPU paired measurement of a fixed tool-call continuation."""

import argparse
import csv
import os
from pathlib import Path
import statistics
import subprocess

from .engine import RESERVE, command
from .inputs import Tokenizer, build_inputs
from .tasks import SEEDS, TOOLS, make_tasks, messages

REPEATS, WARMUP, TIMED = 10, 8, 32
COLUMNS = ("seed", "policy", "repeat", "ms_per_token", "mapped_mib")


def fixed_tokens(tok, tasks):
    journal, cases, head, _ = tasks
    case = cases[0]
    job = case["jobs"][0]
    prompt = tok.render(messages(journal, case["question"]), TOOLS)
    if not prompt.startswith(head):
        raise ValueError("Shared prefix mismatch")
    suffix = tok.encode(prompt[len(head):])
    # Construct the same continuation independently of the answers under each policy.
    call = (
        "<tool_call>\n<function=inspect_job>\n"
        f"<parameter=identifier>\n{job['key']}\n</parameter>\n"
        f"<parameter=code>\n{job['code']}\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>"
    )
    fixed = tok.encode(call)[:WARMUP + TIMED]
    if len(fixed) != WARMUP + TIMED:
        raise ValueError("Not enough continuation tokens")
    return suffix, fixed


def measure(args):
    tok = Tokenizer(args.tokenizer)
    args.basalt = args.basalt.resolve()
    args.expert_profile = args.basalt.parents[1] / "data/profiles/qwen4exp-40x256.prof"
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "fixed.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for i, seed in enumerate(SEEDS):
            tasks = make_tasks(tok, seed)
            offsets = tok.offsets(tasks[2], tasks[3])
            order = ("full", "joined") if i % 2 == 0 else ("joined", "full")
            for policy in order:
                ids, spec, info = build_inputs(seed, policy, tasks, offsets)
                suffix, fixed = fixed_tokens(tok, tasks)
                d = args.out / f"{seed}-{policy}"
                d.mkdir()
                (d / "input.ids").write_text(ids, encoding="ascii")
                header, pages, *_ = spec.splitlines()
                replay = " ".join(header.split()[:5]) + f" {REPEATS} {WARMUP} {TIMED}\n"
                replay += pages + "\n" + " ".join(map(str, fixed)) + "\n"
                replay += f"{len(suffix)} " + " ".join(map(str, suffix)) + "\n"
                (d / "input.replay").write_text(replay, encoding="ascii")
                cmd = command(args, d, len(tasks[3]))
                cmd.remove("--record-stdin")
                cmd.remove("--record-trace")
                # Static mode derives the reserve from the suffix plus the max-new limit.
                cmd[cmd.index("--max-new") + 1] = str(RESERVE - len(suffix))
                path = d / "engine.log"
                with path.open("w", encoding="utf-8") as log:
                    subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu)),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                lines = path.read_text(encoding="utf-8").splitlines()
                stats, = [s.split()[2:] for s in lines if s.startswith("record_kv ")]
                kv = dict(zip(stats[::2], stats[1::2], strict=True))
                if int(kv["reserve"]) != RESERVE or int(kv["cells"]) != info["cells"]:
                    raise ValueError("Cache layout mismatch")
                values = [s.split() for s in lines if s.startswith("record_ms ")]
                if len(values) != REPEATS:
                    raise ValueError("Missing timing record")
                for j, (_, mode, rep, ms) in enumerate(values):
                    if int(rep) != j or mode != ("full" if policy == "full" else "record"):
                        raise ValueError("Unexpected branch or repeat")
                    writer.writerow((seed, policy, rep, ms, int(kv["group_after"]) / 2**20))
                file.flush()
                print(seed, policy, kv["group_after"], flush=True)


def summarize(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    times = {}
    for seed in SEEDS:
        for policy, size in (("full", 1510), ("joined", 506)):
            group = [v for v in rows if v["seed"] == str(seed) and v["policy"] == policy]
            if [int(v["repeat"]) for v in group] != list(range(REPEATS)):
                raise ValueError("Incomplete or unordered measurements")
            if any(float(v["mapped_mib"]) != size for v in group):
                raise ValueError("Unexpected KV mapping")
            for row in group:
                ms = float(row["ms_per_token"])
                if not 0 < ms < float("inf"):
                    raise ValueError("Invalid timing")
                if int(row["repeat"]) > 0:
                    times.setdefault(policy, []).append(ms)
            print(seed, policy, f"{1000 / statistics.median(times[policy][-(REPEATS-1):]):.2f} tok/s")
    if len(rows) != len(SEEDS) * 2 * REPEATS:
        raise ValueError("Unexpected rows")
    rates = {p: 1000 / statistics.median(t) for p, t in times.items()}
    print(f"full {rates['full']:.2f} tok/s, joined {rates['joined']:.2f} tok/s, "
          f"change {(rates['joined'] / rates['full'] - 1):+.2%}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, help="Summarize an existing fixed.csv without a GPU")
    for key in ("tokenizer", "model", "basalt", "out"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    if args.csv:
        summarize(args.csv)
    else:
        if not all((args.tokenizer, args.model, args.basalt, args.out)):
            p.error("Run with --tokenizer --model --basalt --out or supply --csv")
        measure(args)
        summarize(args.out / "fixed.csv")


if __name__ == "__main__":
    main()
