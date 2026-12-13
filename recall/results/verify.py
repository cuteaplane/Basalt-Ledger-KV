#!/usr/bin/env python3
"""Validate saved, anonymized score sheets with the standard library. No inference."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
SHA256 = {
    "keys.csv": "7d91be361b5df3e8dee77f3615c8fabf74ec1252be817fd62176ce6b7ce68111",
    "memory.csv": "4ded8828b73d8b4f8200cecf2fac5050dcbdb79d8e7c7b5bfe298fffaf51db09",
    "sessions.json": "64d6c785f7b5e620cbd2235c7cf11c50246b09ff48af6d327418cf1ee6beb946",
}
NATIVE = ("main_trigger", "main_route", "main_isolate")
WARM = ("warm_full", "warm_isolate")
METHODS = {
    "standard": ("replay_full", *NATIVE),
    "stress": ("replay_full", *NATIVE),
    "128k": (*WARM, *NATIVE, "replay_full"),
    "1m": (*WARM, *NATIVE, "replay_full", "replay_short"),
    "1m-b": WARM,
    "4m": NATIVE,
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def saved(name):
    data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(data).hexdigest() == SHA256[name], f"{name} checksum mismatch")
    return data.decode("ascii")


def read_keys(journals):
    groups = defaultdict(dict)
    for row in csv.DictReader(saved("keys.csv").splitlines()):
        suite, method = row["suite"], row["method"]
        key = (row["corpus"], row["id"], row["category"], int(row["quartile"]))
        group = groups[suite, method]
        check(key not in group and key[0] in journals, f"bad or duplicate row {key}")
        check(0 <= int(row["em"]) <= int(row["ok"]) <= 1, f"invalid score {key}")
        check(float(row["ms"]) > 0 and int(row["calls"]) in (1, 2), f"invalid timing {key}")
        if method == "warm_full":
            # The first branch also reuses a separator from the prefix-only request.
            prefix = journals[suite]["history_tokens"] + 67
            check(int(row["reused"]) in (prefix, prefix + 1), f"missing prefix {key}")
        elif not method.startswith("replay_"):
            check(int(row["reused"]) == 0, f"unexpected reuse {key}")
        group[key] = row
    check(set(groups) == {(s, m) for s in METHODS for m in METHODS[s]}, "unexpected groups")
    for suite, methods in METHODS.items():
        ref = groups[suite, methods[0]]
        for method in methods:
            check(ref.keys() == groups[suite, method].keys(), f"unpaired {suite} {method}")
        if suite == "stress":
            check(Counter(k[2] for k in ref) == dict.fromkeys(("old", "recent", "update", "absent"), 16),
                  "stress coverage")
        else:
            single = [k for k in ref if k[2] == "single"]
            per_quarter = 48 if suite == "standard" else 16
            check(Counter(k[3] for k in single) == dict.fromkeys(range(1, 5), per_quarter),
                  f"single-key coverage {suite}")
            four = 0 if suite == "standard" else 16
            check(len(ref) == len(single) + four and sum(k[2] == "four" for k in ref) == four,
                  f"four-key coverage {suite}")
    return groups


def report(groups, suites, methods, task):
    def include(key):
        return key[2] != "absent" if task == "present" else key[2] == task

    base = set()
    for i, method in enumerate(methods):
        rows = {k: r for s in suites for k, r in groups[s, method].items() if include(k)}
        hits = {k for k, r in rows.items() if r["ok"] == "1"}
        if i == 0:
            base = hits
        shared = str(len(hits & base)) if i else "-"
        em = sum(int(r["em"]) for r in rows.values())
        calls = sum(int(r["calls"]) for r in rows.values())
        ms = median(float(r["ms"]) for r in rows.values())
        print(f"{'+'.join(suites):9} {task:7} {method:13} {len(hits):3}/{len(rows):<3} "
              f"EM={em:3} shared={shared:>3} calls={calls:3} p50_ms={ms:.2f}")


def verify_sessions(sessions):
    journals = sessions["journals"]
    pins = json.loads((ROOT.parent / "inputs.json").read_text(encoding="utf-8"))
    for name, journal in journals.items():
        check(journal["sha256"] == journal["rebuilt_sha256"], f"reconstruction mismatch {name}")
    for name in ("128k", "1m", "1m-b", "4m"):
        check(journals[name]["sha256"] == pins[name]["journal"], f"input mismatch {name}")

    mib = 2**20
    amounts = {}
    for mode, r in sessions["replay_1m"].items():
        n = r["prefix"]
        check(r["reserve"] == 2048 and r["kv_bytes"] == ((n + 3) // 4) * 4 * 1056 * 10,
              f"unexpected KV layout {mode}")
        check(r["index_bytes"] == (n // 4 + 1) * 512 * 10, f"index layout {mode}")
        amount = r["load_bytes"]
        if r["mode"] == "elastic":
            check(r["mapped_before"] == r["mapped_after"] >= r["group_after"] > 0, "mapping")
            # The initial elastic allocation already includes 52 MiB for 4,096 cells.
            amount += r["mapped_after"] - 52 * mib
        else:
            check(r["mode"] == "flat" and r["mapped_after"] == 0, "flat allocation")
        check(round(amount / mib, 3) == r["session_mib"], f"session size {mode}")
        amounts[mode] = amount
        print(f"1m replay {mode} prefix={n} session_mib={amount / mib:.3f}")
    print(f"1m replay session_saving_pct={100 * (1 - amounts['short'] / amounts['full']):.2f}")


def verify_memory():
    groups = defaultdict(dict)
    for r in csv.DictReader(saved("memory.csv").splitlines()):
        dest = groups[r["suite"], r["method"]]
        key = r["id"]
        check(key not in dest, f"duplicate memory row {key}")
        bits = tuple(int(r[col]) for col in ("first_evidence", "code_ok", "item_ok",
                                              "reason_ok", "added_text_t3"))
        check(set(bits) <= {0, 1}, f"invalid field scores {key}")
        dest[key] = bits
    expected = {f"fresh-{i:02d}" for i in range(1, 25)}
    for (suite, method), rows in sorted(groups.items()):
        check(set(rows) == expected, f"missing cases {suite} {method}")
        evidence, code, item, reason, added = map(sum, zip(*rows.values()))
        print(f"{suite:8} {method:12} visible={evidence}/24 turns={code},{item},{reason} "
              f"total={code + item + reason}/72 added_t3={added}")
    before, after = groups["holdout", "vectorStrict"], groups["holdout", "preserve"]
    check(all(before[k][:3] == after[k][:3] for k in expected), "different first turns")
    page, fallback = groups["pressure", "pageStrict"], groups["pressure", "fallback"]
    def passed(rows):
        return {k for k, bits in rows.items() if all(bits[1:4])}

    print(f"pressure fallback gained={len(passed(fallback) - passed(page))} "
          f"lost={len(passed(page) - passed(fallback))}")


if __name__ == "__main__":
    data = json.loads(saved("sessions.json"))
    scores = read_keys(data["journals"])
    for which in [("128k",), ("1m",), ("1m-b",), ("1m", "1m-b")]:
        for task in ("single", "four"):
            report(scores, which, WARM, task)
    for task in ("single", "four"):
        report(scores, ("4m",), ("main_isolate",), task)
    report(scores, ("standard",), METHODS["standard"], "single")
    for task in ("present", "absent"):
        report(scores, ("stress",), METHODS["stress"], task)
    report(scores, ("1m",), ("replay_full", "replay_short"), "single")
    verify_sessions(data)
    verify_memory()
