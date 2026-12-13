#!/usr/bin/env python3
"""Rescore the two historical agent exams without prompts, models or network access."""
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
HASHES = {
    "bfcl.csv": "b1ae3c6dca09cc6f35e6292dc0d13be6253b507a48866829fceeec76b6e93ce2",
    "memory.csv": "fb071232a9e279708fd7e548f6f067c884ef5d57513723720212d908fe0a0975",
    "work_orders.csv": "220d32d4885d6512343ec6f43159273096c18de5e1acb13d3c33e5d33739f1f2",
}
ARMS = ("base", "agent_memory")
POLICIES = ("full", "line2")
SEEDS = ("81341027", "81341139")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    raw = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == HASHES[name], f"checksum mismatch in {name}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def tally(rows, column, categories):
    require(len(rows) == len({r["id"] for r in rows}) == 32, "expected 32 unique IDs")
    require(Counter(r["category"] for r in rows) == dict.fromkeys(categories, 16), "bad category count")
    require(all(r[column] in ("0", "1") for r in rows), f"invalid verdict in {column}")
    passed = [r for r in rows if r[column] == "1"]
    return {"passed": len(passed), "total": len(rows), "score": round(100 * len(passed) / len(rows), 2),
            "by_category": {c: sum(r["category"] == c for r in passed) for c in categories}}


def bfcl_scores():
    rows = read("bfcl.csv")
    scores = {}
    for model in ARMS:
        column = model + "_pass"
        result = tally(rows, column, ("multi_turn_base", "multi_turn_miss_param"))
        for r in rows:
            n = int(r["total_turns"])
            passed = int(r[model + "_passed_turns"])
            require(n >= 2 and 0 <= passed <= n and (passed == n) == bool(int(r[column])),
                    f"turn count disagrees with verdict for {r['id']}")
        scores[model] = result
    paired = Counter((r["base_pass"], r["agent_memory_pass"]) for r in rows)
    scores["agent_only"] = paired["0", "1"]
    scores["base_only"] = paired["1", "0"]
    return scores


def work_order_scores():
    rows = read("work_orders.csv")
    maps = {}
    for m in read("memory.csv"):
        k = m["seed"], m["arm"], m["policy"]
        before, after, released = (int(m[x]) for x in ("group_before", "group_after", "released_bytes"))
        require(k not in maps and before - after == released >= 0, f"bad memory record {k}")
        require(before == 1510 * 2**20 and after % 2**20 == 0, "unexpected mapping units")
        maps[k] = after // 2**20
    require(len(maps) == 8, "expected two logs per setting")
    scores = {}
    for arm in ARMS:
        for policy in POLICIES:
            column = f"{arm}_{policy}"
            result = tally(rows, column, ("single", "pair"))
            sizes = {maps[s, arm, policy] for s in SEEDS}
            require(len(sizes) == 1, f"mapping varies across logs in {column}")
            result["mapped_mib"] = sizes.pop()
            scores[column] = result
            require(all(r[column] == r["base_full"] for r in rows), "per-case results differ")

    # The first 32 synthetic tasks are also present in the 64-task release.
    with (HERE.parent / "results" / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        main = [r for r in csv.DictReader(f) if r["batch"] == "first"
                and r["arm"] == "base" and r["policy"] in POLICIES]
    reference = {(r["id"], p): (r["category"], r[f"base_{p}"]) for r in rows for p in POLICIES}
    require(len(main) == len(reference) and reference ==
            {(r["id"], r["policy"]): (r["type"], r["valid"]) for r in main},
            "task IDs or verdicts differ from the first batch in results/episodes.csv")
    return scores


if __name__ == "__main__":
    try:
        print(json.dumps({"bfcl_v3_subset_full_kv": bfcl_scores(),
                          "work_orders_first_batch": work_order_scores()}, indent=2))
    except (KeyError, OSError, ValueError, csv.Error) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        sys.exit(1)
