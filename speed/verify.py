#!/usr/bin/env python3
"""Verify the saved work-order timings, or extract and summarize new bench runs."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

REFERENCE = Path(__file__).with_name("calls.csv")
SHA256 = "0f468f794b72198c59bf684f35074a98e6eaa2bb6f8e9bc082307ff617ee5f86"
POLICIES = ("full", "joined", "fields")
SEEDS = (81341027, 81341139, 92851391, 92851417)


class Call(NamedTuple):
    seed: int
    policy: str
    gpu: str
    call: int
    output_tokens: int
    decode_ms: Decimal


def require(condition, message):
    if not condition:
        raise ValueError(message)


def saved_calls():
    data = REFERENCE.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == SHA256, "calls.csv checksum mismatch")
    lines = csv.reader(data.decode("ascii").splitlines())
    require(tuple(next(lines)) == Call._fields, "unexpected CSV columns")
    for seed, policy, gpu, call, count, ms in lines:
        yield Call(int(seed), policy, gpu, int(call), int(count), Decimal(ms))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log_calls(folder, seed, policy):
    info = read_json(folder / "inputs.json")
    require((info["seed"], info["policy"]) == (seed, policy), f"wrong inputs in {folder}")
    episodes = read_json(folder / "episodes.json")
    require(len(episodes) == 16, f"incomplete episodes in {folder}")
    # The prompt budget check can stop a turn before it reaches the engine.
    expected = sum(e["steps"] - (e["error_type"] == "context_limit") for e in episodes)
    mode = "full" if policy == "full" else "record"
    gpu, calls, checked_kv = "?", 0, False
    with (folder / "engine.log").open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if line.startswith("basalt: gpus:"):
                match = re.search(r"\(nvidia-smi ([0-9]+)\)", line)
                gpu = match[1] if match else "?"
            elif line.startswith("record_kv "):
                fields = line.split()
                require(not checked_kv and fields[1:3] == [mode, "prefix"]
                        and fields[3:6] == ["131459", "cells", str(info["cells"])],
                        f"unexpected record_kv in {folder}")
                checked_kv = True
            elif line.startswith("record_answer "):
                _, run_mode, index, _, decode_ms, *ids = line.split()
                require(checked_kv and run_mode == mode and int(index) == calls,
                        f"invalid response order in {folder}")
                require(ids and all(t.isdecimal() for t in ids), f"invalid token IDs in {folder}")
                yield Call(seed, policy, gpu, calls, len(ids), Decimal(decode_ms))
                calls += 1
    require(calls == expected, f"{folder} has {calls} responses, expected {expected}")


def new_calls(roots):
    seen = set()
    for root in roots:
        summary = read_json(root / "summary.json")
        require(summary.get("totals") and summary["runs"], f"incomplete benchmark in {root}")
        for run in summary["runs"]:
            seed, policy = run["seed"], run["policy"]
            require(seed in SEEDS and policy in POLICIES, f"unknown group in {root}")
            require((seed, policy) not in seen, f"duplicate run for {seed}/{policy}")
            seen.add((seed, policy))
            yield from log_calls(root / f"{seed}-{policy}", seed, policy)


def summarize(calls):
    # The first output ID was predicted by the last prompt step.
    steps = sum(c.output_tokens - 1 for c in calls)
    ms = sum(c.decode_ms for c in calls)
    require(steps > 0 and ms > 0, "no measured decode steps")
    return dict(calls=len(calls), output_tokens=steps + len(calls), steps=steps,
                decode_ms=float(ms), ms_per_token=round(float(ms / steps), 5),
                tok_s=round(float(steps * 1000 / ms), 3))


def report(calls, saved):
    groups, policies = defaultdict(list), defaultdict(list)
    for c in calls:
        group = groups[c.seed, c.policy]
        require(c.call == len(group) and (not group or group[0].gpu == c.gpu),
                f"invalid call order or GPU in {c.seed}/{c.policy}")
        require(1 <= c.output_tokens <= 256 and c.decode_ms.is_finite() and c.decode_ms > 0,
                f"invalid token count or time in {c.seed}/{c.policy}")
        group.append(c)
        policies[c.policy].append(c)
    if saved:
        require(len(groups) == 12 and len(calls) == 615 and sum(c.output_tokens for c in calls) == 26967,
                "published workload mismatch")
    details = [dict(seed=s, policy=p, gpu=group[0].gpu, **summarize(group))
               for (s, p), group in groups.items()]
    totals = {p: summarize(policies[p]) for p in POLICIES if p in policies}
    # Only compare throughput when both policies used the same set of histories.
    if "full" in totals:
        base = totals["full"]
        for p, t in totals.items():
            if p != "full" and {c.seed for c in policies[p]} == {c.seed for c in policies["full"]}:
                ratio = t["steps"] * base["decode_ms"] / (base["steps"] * t["decode_ms"])
                t["change_percent"] = round(100 * (ratio - 1), 2)
    return dict(source="calls.csv" if saved else "engine.log", totals=totals, groups=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*", help="completed bench run output directories")
    parser.add_argument("--export", type=Path, help="write anonymized calls to a new CSV file")
    args = parser.parse_args()
    try:
        calls = list(new_calls(args.runs) if args.runs else saved_calls())
        calls.sort(key=lambda c: (c.seed, POLICIES.index(c.policy), c.call))
        summary = report(calls, not args.runs)
        if args.export:
            with args.export.open("x", encoding="ascii", newline="") as out:
                writer = csv.writer(out, lineterminator="\n")
                writer.writerow(Call._fields)
                writer.writerows(calls)
        print(json.dumps(summary, indent=2))
    except (ValueError, OSError, ArithmeticError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
