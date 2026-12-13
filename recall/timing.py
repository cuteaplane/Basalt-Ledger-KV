"""Audit serial and four-turn request timing with the Python standard library."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent


def p50_p95(values):
    return f"{median(values):.3f}/{quantiles(values, n=100, method='inclusive')[94]:.3f}"


def groups(name):
    for i in range(16):
        keys = [i + 1 + j * 16 for j in range(4)]
        random.Random(89741 + i).shuffle(keys)
        for turn, key in enumerate(keys, 1):
            yield f"{name}-four-{i + 1:02d}", turn, f"{name}-key-{key:02d}"


def check_chat(name, arm, rows, meta):
    prefix = meta["prefix_tokens"] if arm == "full" else 68
    for row, expected in zip(rows, groups(name), strict=True):
        if (row["group"], int(row["turn"]), row["id"]) != expected:
            raise ValueError("Unexpected dialogue, turn or key")
        if expected[1] == 1:
            history = 0
        if int(row["history"]) != history:
            raise ValueError("Unexpected number of previous tokens")
        if not 0 < float(row["ttft_ms"]) <= float(row["ms"]):
            raise ValueError("Invalid first token latency")
        if arm == "isolate" and not 0 < float(row["lookup_ms"]) < float(row["ttft_ms"]):
            raise ValueError("Invalid lookup latency")
        if not 0 <= int(row["em"]) <= int(row["ok"]) <= 1:
            raise ValueError("Invalid score")
        # End clipped answers and add the four tokens that start the next user message.
        history = int(row["tokens"]) - prefix + int(row["generated"]) + (1 - int(row["eos"])) + 4


def show(rows):
    ms = [float(r["ms"]) for r in rows]
    line = f"n={len(rows)} finish_ms={p50_p95(ms)} sum_s={sum(ms) / 1000:.4f}"
    if rows[0].get("ttft_ms"):
        ttft = [float(r["ttft_ms"]) for r in rows]
        line += " ttft_ms=" + p50_p95(ttft)
        line += " after_first_ms=" + p50_p95([a - b for a, b in zip(ms, ttft, strict=True)])
        lengths = [int(r["generated"]) for r in rows]
        line += f" generated={min(lengths)}..{max(lengths)}"
        line += f" ok={sum(int(r['ok']) for r in rows)} em={sum(int(r['em']) for r in rows)}"
    if rows[0].get("lookup_ms"):
        line += " lookup_us=" + p50_p95([1000 * float(r["lookup_ms"]) for r in rows])
    print(line)


def report(mode, name, meta, data):
    for arm in ["isolate"] if name == "4m" else ["full", "isolate"]:
        rows = [r for r in data if r["arm"] == arm]
        reuse = [int(r["reused"]) for r in rows]
        if arm == "isolate":
            if any(reuse):
                raise ValueError("Unexpected KV reuse in archive mode")
            setup = meta["index_ms"]
        else:
            if min(reuse) < meta.get("prefix_tokens", 131139 if name == "128k" else 1046467):
                raise ValueError("Held prefix was not reused")
            setup = meta.get("setup_ms", meta["prefill_ms"])
        print(f"{name} {arm} {mode} reuse={min(reuse)}..{max(reuse)} setup_ms={setup:.3f}")
        if mode == "serial":
            ids = [
                f"{name}-{part}-{i + 1:02d}"
                for part, n in (("key", 64), ("four", 16))
                for i in range(n)
            ]
            if [r["id"] for r in rows] != ids:
                raise ValueError("Wrong order of serial requests")
            show(rows[:64])
            show(rows[64:])
        else:
            check_chat(name, arm, rows, meta)
            show(rows)
            for i in range(4):
                print(f"  turn={i + 1}", end=" ")
                show(rows[i::4])
            passed = sum(all(int(r["ok"]) for r in rows[i : i + 4]) for i in range(0, 64, 4))
            print(f"  all_four={passed}/16 max_tokens={max(int(r['tokens']) for r in rows)}")
        total = sum(float(r["ms"]) for r in rows)
        print(f"  requests_s={total / 1000:.4f} with_setup_s={(setup + total) / 1000:.4f}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_scores(mode, name, table, baselines):
    """Use the exact arm and item order of this run, even when totals are unchanged."""
    serial = {(r["method"], r["id"]): r for r in baselines if r["corpus"] == name}
    stem = "main_" if name == "4m" else "warm_"
    scores = []
    for row in table:
        if row["mode"] != mode or row["corpus"] != name:
            continue
        arm, key = row["arm"], row["id"]
        result = row if mode == "dialogue" else serial[stem + arm, key]
        scores.append((arm, key, int(result["ok"]), int(result["em"])))
    return scores


def compare_replay(name, rows, digest, scores):
    actual = hashlib.sha256(
        json.dumps([r["ids"] for r in rows], separators=(",", ":")).encode()
    ).hexdigest()
    grades = [(r["arm"], r["id"], r["ok"], r["em"]) for r in rows]
    print(name, "tokens_match", actual == digest, "scores_match", grades == scores)
    if grades != scores:
        for i, (observed, expected) in enumerate(zip(grades, scores), 1):
            if observed != expected:
                print(f"  request {i} expected {expected}, got {observed}")
        if len(scores) != len(grades):
            print(f"  expected {len(scores)} requests, got {len(grades)}")
    return actual == digest and grades == scores


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--dialogue", type=Path, help="Report your newly generated four-turn outputs"
    )
    group.add_argument(
        "--serial", type=Path, help="Report your newly generated independent requests"
    )
    p.add_argument(
        "--strict", action="store_true", help="Fail if generated tokens or per-item scores differ"
    )
    args = p.parse_args(argv)
    if args.strict and not (args.dialogue or args.serial):
        p.error("--strict requires --serial or --dialogue")
    startup = read_json(HERE / "startup.json")
    table = HERE / "latency.csv"
    if (
        hashlib.sha256(table.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        != startup["csv_sha256"]
    ):
        raise ValueError("Timing table differs from the published version")
    with table.open(encoding="ascii", newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != 752:
        raise ValueError("Unexpected request count")
    with (HERE / "results" / "keys.csv").open(encoding="ascii", newline="") as f:
        baselines = list(csv.DictReader(f))
    if args.dialogue or args.serial:
        mode = "dialogue" if args.dialogue else "serial"
        failed = []
        for name, reference in startup[mode].items():
            directory = (args.dialogue or args.serial) / name
            meta = read_json(directory / "summary.json")
            rows = read_json(directory / "answers.json")
            expected = reference_scores(mode, name, data, baselines)
            if not compare_replay(name, rows, reference["generation_sha256"], expected):
                failed.append(name)
            for row in rows:
                row.update(generated=len(row["ids"]), eos=int(row["ids"][-1] in (248046, 248044)))
            report(mode, name, meta, rows)
        if args.strict and failed:
            raise SystemExit("Replay mismatch in " + ", ".join(failed))
        return
    for mode in ("dialogue", "serial"):
        for name, meta in startup[mode].items():
            rows = [r for r in data if r["mode"] == mode and r["corpus"] == name]
            report(mode, name, meta, rows)
    for name in ("128k", "1m", "1m-b", "4m"):
        method = "main_isolate" if name == "4m" else "warm_isolate"
        rows = [r for r in baselines if r["corpus"] == name and r["method"] == method]
        print(
            name, "original", method, "separate_main_index_ms", startup["main_index_ms"].get(name)
        )
        for category in ("single", "four"):
            show([r for r in rows if r["category"] == category])


if __name__ == "__main__":
    main()
