"""Run from the repository root with python -m bench check or python -m bench run."""

import argparse
import hashlib
import json
from pathlib import Path

from .engine import asker, worker, write_json
from .inputs import POLICIES, Tokenizer, build_inputs, reference
from .tasks import SEEDS, judge, make_tasks


def options():
    parser = argparse.ArgumentParser(description="128K synthetic queue tasks for Qwen4 on Basalt")
    subs = parser.add_subparsers(dest="action", required=True)
    check = subs.add_parser("check", help="Regenerate and validate the inputs on CPU")
    run = subs.add_parser("run", help="Run the interactive benchmark on a GPU")
    for p in (check, run):
        p.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer-compat directory")
        p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
        p.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
        p.add_argument("--out", type=Path, required=p is run, help="New output directory")
    run.add_argument("--model", type=Path, required=True, help="Original NVFP4 .basalt pack")
    run.add_argument("--basalt", type=Path, required=True, help="Patched bin/basalt")
    run.add_argument("--expert-profile", type=Path, help="Defaults to data/profiles in the Basalt tree")
    run.add_argument("--gpu", type=int, help="Set CUDA_VISIBLE_DEVICES. Default uses the first visible GPU.")
    args = parser.parse_args()
    if args.action == "run":
        args.basalt = args.basalt.resolve()
        if not args.basalt.is_file():
            parser.error(f"Missing Basalt binary {args.basalt}")
        if args.expert_profile is None:
            args.expert_profile = args.basalt.parent.parent / "data/profiles/qwen4exp-40x256.prof"
        for file in (args.model, args.expert_profile):
            if not file.is_file():
                parser.error(f"Missing file {file}")
    if args.out and args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new output path.")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.policies)) != len(args.policies):
        parser.error("Specify each seed and policy at most once")
    if not all((args.tokenizer / f).is_file() for f in ["tokenizer.json", "chat_template.jinja"]):
        parser.error("Expected tokenizer.json and chat_template.jinja under --tokenizer")
    return args


def evaluate(args, directory, tok, tasks, info):
    journal, cases, head, prefix = tasks
    seed, policy = info["seed"], info["policy"]
    rows = []
    with worker(args, directory, len(prefix), info) as (stats, request):
        write_json(directory / "stats.json", stats)
        for case in cases:
            row = judge(case, asker(tok, head, request), journal)
            rows.append(row)
            write_json(directory / "episodes.json", rows)
            print(policy, row["id"], row["error_type"] or "pass", flush=True)
    expected = {r["id"]: int(r["valid"]) for r in reference("episodes", seed, policy)}
    memory, = reference("memory", seed, policy)
    if set(expected) != {r["id"] for r in rows}:
        raise ValueError("Reference episode IDs differ")
    return {
        "seed": seed, "policy": policy, "total": len(rows),
        "passed": sum(row["valid"] for row in rows),
        "reference_passed": sum(expected.values()),
        "changed": [r["id"] for r in rows if r["valid"] != expected[r["id"]]],
        "group_after_mib": stats["group_after"] / (1 << 20),
        "reference_group_after_mib": int(memory["group_after"]) / (1 << 20),
    }


def main():
    args = options()
    tok = Tokenizer(args.tokenizer)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    summary = {"runs": []}
    if args.action == "run":
        summary["binary_sha256"] = hashlib.sha256(args.basalt.read_bytes()).hexdigest()
        summary["model_bytes"] = args.model.stat().st_size
    for seed in args.seeds:
        tasks = make_tasks(tok, seed)
        offsets = tok.offsets(tasks[2], tasks[3])
        for policy in args.policies:
            ids, spec, info = build_inputs(seed, policy, tasks, offsets)
            print(f"OK {seed}/{policy} 4 hashes match, {info['cells']} cells", flush=True)
            if args.out:
                directory = args.out / f"{seed}-{policy}"
                directory.mkdir()
                (directory / "input.ids").write_bytes(ids.encode("ascii"))
                (directory / "input.replay").write_bytes(spec.encode("ascii"))
                write_json(directory / "inputs.json", info)
            if args.action == "run":
                result = evaluate(args, directory, tok, tasks, info)
                print(json.dumps(result), flush=True)
                summary["runs"].append(result)
                write_json(args.out / "summary.json", summary)
    if args.action == "run":
        summary["totals"] = {}
        for policy in args.policies:
            group = [r for r in summary["runs"] if r["policy"] == policy]
            totals = {k: sum(r[k] for r in group) for k in ("passed", "total", "reference_passed")}
            totals["changed"] = [q for r in group for q in r["changed"]]
            summary["totals"][policy] = totals
            print(policy, json.dumps(totals))
        write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
