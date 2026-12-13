"""Compare held-prefix KV reuse against direct key lookup on one Basalt GPU."""

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from time import perf_counter

from bench.engine import EOS
from bench.inputs import Tokenizer, sha
from .prepare import END, LOOKUP, PINS, header, short_ids, validate
from .restore import Archive

CODE = re.compile(r"(?<![A-Za-z\d])[0-9]{7}(?![A-Za-z\d])")
LIMIT = 48


def grade(reply, values):
    """Score final generated values. A single target must be the only distinct code."""
    found = CODE.findall(reply)
    if len(values) == 1:
        return set(found) == set(values), reply.strip() == values[0]
    return found == values, reply.split() == values


def command(args, length, separator):
    paired = length > 0
    profile = args.basalt.parent.parent / "data/profiles/qwen4exp-40x256.prof"
    cmd = [
        str(args.basalt),
        "--serve",
        "--model",
        str(args.model),
        "--max-context",
        str(length + 2048 if paired else 2614),
        "--spec",
        "0",
        "--greedy",
        "--eos-ids",
        ",".join(map(str, EOS)),
        "--kv",
        "int8",
        "--ple-io",
        "ram",
        "--prefill",
        "8192" if paired else "1024",
        "--adapt-swaps",
        "0",
        "--reproducible",
        "--gpu",
        "0",
        "--expert-profile",
        str(profile),
        "--conversation-cache-min-tokens",
        str(length + 2049 if paired else 4096),
        "--conversation-cache-mib",
        "0",
        "--prompt-cache",
        "6" if paired else "0",
    ]
    if paired:
        cmd.extend(["--turn-token", str(separator), "--prompt-cache-root", "0"])
    return cmd


class Service:
    """Basalt's stdin protocol. Responses end at DONE. Never expose a network listener."""

    def __init__(self, proc, log):
        self.proc = proc
        self.log = log

    def send(self, request):
        self.proc.stdin.write(request + "\n")
        self.proc.stdin.flush()

    def read(self, tag):
        ids = []
        for line in self.proc.stdout:
            if not ids and line.startswith("T "):
                self.first_at = perf_counter()
            self.log.write(line)
            self.log.flush()
            if line.startswith(("ERR", "PROMPT ERR")):
                raise RuntimeError(line.strip())
            if line.startswith("T "):
                ids.append(int(line[2:]))
            if line.startswith(tag + " "):
                return line.split(), ids
        raise RuntimeError(f"Basalt ended before {tag}. Inspect {self.log.name}")

    def generate(self, limit, prompt, length, expected_reuse, started=None):
        self.send(f"GEN {limit} {prompt}")
        done, ids = self.read("DONE")
        if int(done[1]) != len(ids) or not 0 < len(ids) <= limit or int(done[2]) != length:
            raise RuntimeError("Unexpected prompt or response length")
        reused = int(done[8])
        if reused not in expected_reuse:
            raise RuntimeError(f"Unexpected KV reuse count {reused}, expected {expected_reuse}")
        output = dict(
            ids=ids, tokens=length, reused=reused, read_ms=float(done[3]), decode_ms=float(done[4])
        )
        if started is not None:
            output["ttft_ms"] = (self.first_at - started) * 1000
        return output


@contextmanager
def service(cmd, directory):
    with (
        (directory / "engine.log").open("w", encoding="utf-8") as log,
        subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        ) as proc,
    ):
        api = Service(proc, log)
        try:
            api.read("READY")
            yield api
            api.send("QUIT")
            log.write(proc.stdout.read())
            if proc.wait():
                raise RuntimeError(f"Basalt exit status {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()


def token_csv(ids):
    return ",".join(map(str, ids))


def record(tok, row, arm, output, elapsed):
    ids = output["ids"]
    reply = tok.decode(ids[:-1] if ids[-1] in EOS else ids).strip()
    ok, em = grade(reply, [t["value"] for t in row["targets"]])
    return dict(
        id=row["id"],
        category=row["category"],
        arm=arm,
        ok=int(ok),
        em=int(em),
        ms=elapsed,
        reply=reply,
        **output,
    )


def compare(name, rows):
    """Compare predictions against the original token digest and per-question grades."""
    expected = json.loads(Path(__file__).with_name("generations.json").read_text(encoding="utf-8"))
    digest = sha(json.dumps([r["ids"] for r in rows], separators=(",", ":")))
    summary = dict(generation_sha256=digest, tokens_match=digest == expected[name])
    with (
        Path(__file__)
        .with_name("results")
        .joinpath("keys.csv")
        .open(encoding="ascii", newline="") as f
    ):
        by_method = {
            (row["method"], row["id"]): int(row["ok"])
            for row in csv.DictReader(f)
            if row["corpus"] == name
        }
    stem = "warm_" if PINS[name]["prefix"] else "main_"
    summary["changed"] = [
        f"{r['arm']}/{r['id']}" for r in rows if r["ok"] != by_method[stem + r["arm"], r["id"]]
    ]
    return summary


def benchmark(args):
    tok = Tokenizer(args.tokenizer)
    path = args.data / args.name
    cases, prefix = validate(tok, path, args.name)
    n = len(prefix) if prefix else 0
    sep = tok.encode(LOOKUP)[0]
    head = header(tok)
    dest = args.out / args.name
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    summary = dict(corpus=args.name, journal_sha256=PINS[args.name]["journal"])
    with service(command(args, n, sep), dest) as api:
        if prefix is not None:
            api.send("PROMPTI " + token_csv(prefix + [sep]))
            prompt, _ = api.read("PROMPT")
            if int(prompt[2]) != n + 1:
                raise RuntimeError("Incomplete held prefix")
            handle = prompt[1]
            # Prime the prefix once. The generated token is not part of any query.
            prime = api.generate(1, "#" + handle, n + 1, (0,))
            summary["prefill_ms"] = prime["read_ms"]
            for row in cases:
                start = perf_counter()
                suffix = tok.encode(LOOKUP + row["question"] + END)
                if suffix[0] != sep:
                    raise ValueError("Lookup boundary changed")
                out = api.generate(
                    LIMIT, f"#{handle}+" + token_csv(suffix[1:]), n + len(suffix), (n, n + 1)
                )
                rows.append(record(tok, row, "full", out, (perf_counter() - start) * 1000))
            api.send("PFREE " + handle)

        start = perf_counter()
        with Archive(path / "journal.txt", PINS[args.name]["journal"]) as archive:
            summary["index_ms"] = (perf_counter() - start) * 1000
            for row in cases:
                start = perf_counter()
                ids = short_ids(tok, head, archive, row["question"])
                out = api.generate(LIMIT, token_csv(ids), len(ids), (0,))
                rows.append(record(tok, row, "isolate", out, (perf_counter() - start) * 1000))

    for arm in ("full", "isolate"):
        for category in ("single", "four"):
            subset = [r for r in rows if r["arm"] == arm and r["category"] == category]
            if subset:
                summary[f"{arm}_{category}"] = dict(
                    ok=sum(r["ok"] for r in subset),
                    n=len(subset),
                    em=sum(r["em"] for r in subset),
                    median_ms=round(median(r["ms"] for r in subset), 3),
                )
    summary.update(compare(args.name, rows))
    for name, result in [("answers", rows), ("summary", summary)]:
        (dest / (name + ".json")).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=list(PINS))
    for flag in ["basalt", "model", "tokenizer", "data", "out"]:
        parser.add_argument("--" + flag, required=True, type=Path)
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
