#!/usr/bin/env python3
"""Recompute the published scores from local, de-identified records. Standard library only."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"
FILES = {
    "episodes.csv", "memory.csv", "tools.csv", "detail.csv", "lookup.csv",
    "small.csv", "summary.json", "index.html",
}
MIB = 1 << 20
SEEDS = {"first": ("81341027", "81341139"), "fresh": ("92851391", "92851417")}
LOOKUP_SEEDS = ("706331709", "706331841", "9362819", "9362867")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_manifest(folder):
    entries = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    seen = set()
    for entry in entries:
        expected, name = entry.split("  ", 1)
        require(name in FILES and name not in seen, f"unexpected manifest entry {name}")
        seen.add(name)
        # Allow a Windows text checkout of this LF-normalized data set.
        raw = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == expected, f"checksum mismatch in {name}")
    require(seen == FILES, "incomplete manifest")


def bit(value):
    require(value in ("0", "1"), f"expected a binary flag, got {value!r}")
    return int(value)


def delta(candidate, baseline):
    """Pair by question ID, never by CSV row order."""
    require(candidate.keys() == baseline.keys(), "unpaired question IDs")
    return [len({k for k in a if a[k] and not b[k]})
            for a, b in ((candidate, baseline), (baseline, candidate))]


def group_label(row):
    batch = row["batch"]
    require(row["seed"] in SEEDS[batch], "seed in wrong batch")
    return ("fresh_" if batch == "fresh" else "") + row["arm"] + "_" + row["policy"]


def check_agents(folder, data):
    records = defaultdict(dict)
    memory = defaultdict(dict)
    inputs = {}
    policies = {}
    for row in read_csv(folder / "memory.csv"):
        label, seed = group_label(row), row["seed"]
        require(seed not in memory[label], f"duplicate memory record {label} {seed}")
        before, after, freed = (int(row[k]) for k in ("group_before", "group_after", "released_bytes"))
        cells = int(row["cells"])
        require(0 < after <= before and before - after == freed and after % MIB == 0,
                f"invalid mapping arithmetic {label} {seed}")
        require(int(row["prefix"]) == 131459 and int(row["reserve"]) == 2048,
                f"unexpected work-order context {label} {seed}")
        require(0 < cells <= 131459 and cells % 4 == 3, f"invalid retained count {label} {seed}")
        require((cells == 131459) == (row["policy"] == "full") == (freed == 0),
                f"unexpected eviction {label} {seed}")
        fingerprints = tuple(row[k + "_sha256"] for k in ("prefix", "history", "cases", "replay"))
        require(all(re.fullmatch("[0-9a-f]{64}", v) for v in fingerprints), "invalid input hash")
        shared = (before, *fingerprints[:3])
        require(inputs.setdefault(seed, shared) == shared, f"input mismatch {label} {seed}")
        common = (after, cells, fingerprints[-1])
        require(policies.setdefault((seed, row["policy"]), common) == common,
                f"mask mismatch across weights {label} {seed}")
        memory[label][seed] = (cells, after // MIB)

    types = {}
    passes = defaultdict(dict)
    for row in read_csv(folder / "episodes.csv"):
        label, seed, q = group_label(row), row["seed"], row["id"]
        require(q not in records[label], f"duplicate episode {label} {q}")
        require(q.startswith(seed + "-"), f"wrong episode seed {q}")
        require(types.setdefault(q, row["type"]) == row["type"], f"type mismatch {q}")
        found, needed = int(row["found"]), int(row["needed"])
        require(0 <= found <= needed == {"pair": 2, "single": 1}[row["type"]], f"invalid job count {q}")
        passed = found == needed and bit(row["state_ok"]) and bit(row["receipt_ok"])
        require(passed == bit(row["valid"]) == (not row["error_type"]), f"invalid verdict {label} {q}")
        records[label][q] = row
        passes[label][q] = int(passed)

    require(records.keys() == memory.keys() == data["agents"].keys() and len(records) == 17,
            "missing experiment group")
    tools = []
    for label, expected in data["agents"].items():
        batch = "fresh" if label.startswith("fresh_") else "first"
        seeds = SEEDS[batch]
        require(set(memory[label]) == set(seeds), f"incomplete mapping {label}")
        ids = {f"{seed}-{i:02d}" for seed in seeds for i in range(1, 17)}
        require(records[label].keys() == ids, f"incomplete episodes {label}")
        rows = list(records[label].values())
        arm, policy = rows[0]["arm"], rows[0]["policy"]
        ref = "fresh_base_full" if batch == "fresh" else arm + "_full"
        score = passes[label]
        stats = dict(
            passed=sum(score.values()),
            single=sum(v for q, v in score.items() if types[q] == "single"),
            pair=sum(v for q, v in score.items() if types[q] == "pair"),
            jobs=sum(int(r["found"]) for r in rows),
            field_pairs=sum(int(r["needed"]) for r in rows),
            found=sum(r["found"] == r["needed"] for r in rows),
            paired=delta(score, passes[ref]),
            kept=[memory[label][s][0] for s in seeds],
            mib=[memory[label][s][1] for s in seeds],
            errors=dict(Counter(r["error_type"] for r in rows if r["error_type"])),
        )
        if label.endswith("aligned_fields"):
            control = ("fresh_" if batch == "fresh" else "") + "ordinary_fields"
            stats["vs_ordinary"] = delta(score, passes[control])
        require(stats == expected, f"agent aggregate mismatch {label}")
        tools.append([data["names"][arm] + (" · 新工单" if batch == "fresh" else ""),
                      data["policies"].get(policy, "连续字段加前后各一页"),
                      stats["passed"], stats["found"], stats["single"], stats["pair"], stats["jobs"],
                      mean(stats["mib"]), ref, *stats["paired"]])
    check_table(folder / "tools.csv", tools)

    merged = {k: {**passes[k], **passes["fresh_" + k]}
              for k in ("base_full", "base_joined", "base_fields", "ordinary_fields", "aligned_fields")}
    counts = {k: sum(scores.values()) for k, scores in merged.items()}
    changes = delta(merged["base_joined"], merged["base_full"])
    require(counts == dict(base_full=56, base_joined=58, base_fields=42, ordinary_fields=43,
                           aligned_fields=45) and changes == [4, 2], "work-order reference mismatch")
    fresh = [sum(passes[f"fresh_{arm}_fields"].values()) for arm in ("ordinary", "aligned")]
    require(fresh == [21, 21], "new work-order reference mismatch")
    sizes = []
    for mode in ("full", "joined", "fields"):
        sizes.append({memory[p + "base_" + mode][s][1]
                      for p in ("", "fresh_") for s in memory[p + "base_" + mode]})
    require(sizes == [{1510}, {506}, {326}], "mapped memory reference mismatch")
    return counts, changes, fresh, [next(iter(x)) for x in sizes]


def check_table(path, expected):
    records = [list(row.values()) for row in read_csv(path)]
    require(records == [[str(x) for x in row] for row in expected], f"table mismatch in {path.name}")


def check_lookup(folder, data):
    groups = defaultdict(dict)
    layout = {}
    metadata = {}
    for row in read_csv(folder / "detail.csv"):
        seed, q, policy, arm = (row[k] for k in ("日志", "题号", "策略", "权重"))
        require(seed in LOOKUP_SEEDS and q.startswith(seed + "-"), f"unexpected log {q}")
        require(policy in data["policies"] and arm in data["names"], f"unknown group {policy} {arm}")
        require(q not in groups[policy, arm], f"duplicate lookup {q} {policy} {arm}")
        quartile, first = int(row["分区"]), bit(row["标识符先出现"])
        desc = (seed, quartile, first)
        require(metadata.setdefault(q, desc) == desc, f"lookup metadata mismatch {q}")
        cells, mib, digits = (int(row[k]) for k in ("保留位数", "映射 MiB", "保留数字数"))
        require(0 <= digits <= 7, f"invalid digit coverage {q}")
        require(layout.setdefault((seed, policy), (cells, mib)) == (cells, mib),
                f"lookup mapping mismatch {seed} {policy}")
        groups[policy, arm][q] = (bit(row["严格答对"]), digits)

    counts = Counter((s, k) for s, k, _ in metadata.values())
    require(counts == {(s, k): 8 for s in LOOKUP_SEEDS for k in range(1, 5)}, "lookup coverage mismatch")
    require(sum(first for _, _, first in metadata.values()) == 77, "field order mismatch")
    table = []
    for policy, label in data["policies"].items():
        cells, sizes = zip(*(layout[s, policy] for s in LOOKUP_SEEDS))
        control = {q: x[0] for q, x in groups[policy, "ordinary"].items()}
        for arm, name in data["names"].items():
            rows = groups[policy, arm]
            require(rows.keys() == metadata.keys(), f"lookup IDs missing {policy} {arm}")
            hits = {q: x[0] for q, x in rows.items()}
            total = sum(hits.values())
            old = sum(n for q, n in hits.items() if metadata[q][0] in LOOKUP_SEEDS[:2])
            first = sum(n for q, n in hits.items() if metadata[q][2])
            middle = sum(n for q, n in hits.items() if metadata[q][1] in (2, 3))
            partial = [hit for hit, n in rows.values() if n < 7]
            lost = [hit for hit, n in rows.values() if n == 0]
            stats = dict(hit=total, old=old, new=total - old, middle=middle, first=first,
                         reverse=total - first, missing=[sum(partial), len(partial)],
                         lost=[sum(lost), len(lost)], paired=delta(hits, control),
                         kept=round(mean(cells) / 131125 * 100, 2), mib=list(sizes))
            require(stats == data["modes"][policy][arm], f"lookup aggregate mismatch {policy} {arm}")
            table.append([label, name, total, old, total - old, middle, first, total - first,
                          *stats["missing"], *stats["paired"], stats["kept"], mean(sizes)])
    check_table(folder / "lookup.csv", table)
    require(all(x["lost"] == [0, 128] for x in data["modes"]["relay"].values()), "relay mismatch")
    return sum(map(len, groups.values()))


def check_small(folder, data):
    groups = defaultdict(dict)
    for r in read_csv(folder / "small.csv"):
        key = (r["mode"], r["arm"])
        t = int(r["table"])
        require(t not in groups[key], f"duplicate small-model table {key} {t}")
        groups[key][t] = r
    require(len(groups) == 6, "unexpected small-model groups")
    for mode in ("physical_128k", "yarn_128k"):
        for i, arm in enumerate(("full_training_W4", "direct", "repeated")):
            rows = groups[mode, arm]
            require(set(rows) == set(range(1, 9)), f"incomplete small-model tables {mode} {arm}")
            hits = [sum(bit(r[f"q{j}"]) for j in range(1, 5)) for r in rows.values()]
            expected = data["small"][mode][i]
            require((sum(hits), hits.count(4), len(hits), 4 * len(hits)) ==
                    (expected["hits"], expected["em"], expected["total"], expected["queries"]),
                    f"small-model score mismatch {mode} {arm}")
            require(all(int(r["live"]) == expected["mean_live"] and
                        int(r["decoder_kv_bytes"]) == expected["decoder_kv_bytes"]
                        for r in rows.values()), f"small-model capacity mismatch {mode} {arm}")
    require([x["hits"] for x in data["small"]["yarn_128k"]] == [5, 29, 2], "YaRN mismatch")


def verify(folder):
    check_manifest(folder)
    data = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    html = (folder / "index.html").read_text(encoding="utf-8")
    require(json.loads(html.split("const D=", 1)[1].split(";\n", 1)[0]) == data,
            "HTML and JSON disagree")
    counts, changes, fresh, sizes = check_agents(folder, data)
    lookups = check_lookup(folder, data)
    check_small(folder, data)
    return dict(passed=counts, joined_changes=changes, fresh_fields=fresh, mapped_mib=sizes,
                joined_savings_percent=round((1 - sizes[1] / sizes[0]) * 100, 2),
                lookup_records=lookups, yarn_hits=[x["hits"] for x in data["small"]["yarn_128k"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="published data directory")
    args = parser.parse_args()
    try:
        report = verify(args.results)
    except (OSError, ValueError, IndexError, KeyError, TypeError, csv.Error) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
