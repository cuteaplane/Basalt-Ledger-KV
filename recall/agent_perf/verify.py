#!/usr/bin/env python3
"""Recompute timing and completion statistics from the saved 128K replay calls."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
SHAPE = {"delivery": (12, 12), "booking": (48, 4), "tickets": (32, 3)}
SHA256 = {
    "calls.csv": "065fad64c030957ba6c0d10b96f68cdc978f5c48b78a4ccb8ac7d84d54eb9f18",
    "setup.csv": "f77a58f71eb5304a2d2b5d05778608329c1212e4e640fac216e6088fcc2a8117",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(data).hexdigest() == SHA256[name], f"checksum mismatch in {name}")
    return csv.DictReader(data.decode("ascii").splitlines())


def validate(suite, arm, sessions):
    count, length = SHAPE[suite]
    check(set(sessions) == set(range(1, count + 1)), f"missing case in {suite}/{arm}")
    passed = set()
    for case, calls in sessions.items():
        where = f"{suite}/{arm}/{case}"
        turn = step = 1
        committed = right = 0
        for r in calls:
            check((turn, step) == (int(r["turn"]), int(r["step"])), f"out of sequence {where}")
            # The short delivery arms restart at the system header every user turn.
            if suite == "delivery" and arm != "full" and step == 1:
                committed = 0
            check(int(r["reused"]) == committed, f"prefix reuse mismatch {where}")
            committed += int(r["added"]) + int(r["output"]) - 1  # final token not committed
            engine_ms = float(r["ttft_ms"]) + float(r["decode_ms"])
            if suite == "tickets":
                check(not r["request_ms"] and not r["lookup_ms"], f"unexpected clock {where}")
                r["ms"] = engine_ms
            else:
                check(float(r["request_ms"]) >= engine_ms, f"bad request timing {where}")
                r["ms"] = float(r["request_ms"]) + float(r["lookup_ms"] or 0)
            if r["correct"] == "":
                step += 1
            else:
                check(r["correct"] in ("0", "1"), f"bad score {where}")
                right += int(r["correct"])
                turn += 1
                step = 1
        check(step == 1 and turn <= length + 1, f"incomplete step {where}")
        check(turn == length + 1 or suite == "tickets", f"missing turn {where}")
        if right == length:
            passed.add(case)
    return passed


def report(label, sessions, passed, length):
    turns = defaultdict(float)
    elapsed = defaultdict(float)
    calls = []
    for case, rows in sessions.items():
        for r in rows:
            turns[case, int(r["turn"])] += r["ms"]
            elapsed[case] += r["ms"]
            calls.append(r)
    first = median(v for (_, t), v in turns.items() if t == 1)
    later = median(v for (_, t), v in turns.items() if t > 1)
    ttft = median(float(r["ttft_ms"]) for r in calls)
    right = sum(r["correct"] == "1" for r in calls)
    counts = [sum(int(r[k] or 0) for r in calls) for k in ("tools", "read", "added", "output")]
    reused = sum(int(r["reused"]) > 0 for r in calls)
    print(label, f"{len(passed)}/{len(sessions)}", f"{right}/{length * len(sessions)}",
          len(turns), len(calls), *counts, reused, f"{ttft:.3f}", f"{first:.3f}",
          f"{later:.3f}", f"{median(elapsed.values()):.3f}", f"{sum(elapsed.values()):.3f}")


def main():
    setup = defaultdict(list)
    for r in read("setup.csv"):
        setup[r["suite"], r["arm"]].append(r)
    runs = defaultdict(lambda: defaultdict(list))
    for r in read("calls.csv"):
        runs[r["suite"], r["arm"]][int(r["case"])].append(r)
    check(runs.keys() == setup.keys(), "missing setup")
    print("arm prefill_ms move_ms index_ms (setup medians, excluded from request timing)")
    for (suite, arm), data in setup.items():
        print(f"{suite}/{arm}", *(f"{median(float(r[k]) for r in data):.3f}" if data[0][k] else "-"
                                  for k in ("prefill_ms", "move_ms", "index_ms")))
    print("\narm sessions turns reached calls tools reads input output reused_calls "
          "ttft_ms first_ms later_ms session_ms total_ms")
    passed = {}
    for (suite, arm), sessions in runs.items():
        passed[suite, arm] = validate(suite, arm, sessions)
        report(f"{suite}/{arm}", sessions, passed[suite, arm], SHAPE[suite][1])

    both = passed["tickets", "full"] & passed["tickets", "joined"]
    for arm in ("full", "joined"):
        paired = {i: runs["tickets", arm][i] for i in sorted(both)}
        report(f"paired/{arm}", paired, both, 3)
    full, joined = runs["tickets", "full"], runs["tickets", "joined"]
    identical = sum(len(joined[i]) == len(full[i])
                    and all(r["same_input"] == r["same_output"] == "1" for r in joined[i])
                    for i in both)
    print(f"Identical ticket suffixes and outputs in {identical}/{len(both)} paired successes.")
    check(all(rows[0]["same_input"] == "1" for rows in joined.values()), "first inputs differ")
    a, b = [[float(d[i][0]["ttft_ms"]) for i in sorted(d)] for d in (full, joined)]
    print(f"First ticket TTFT: {median(a):.3f} -> {median(b):.3f} ms, "
          f"{1 - median(b) / median(a):.2%} lower, {sum(x > y for x, y in zip(a, b))}/{len(a)} faster.")


if __name__ == "__main__":
    main()
