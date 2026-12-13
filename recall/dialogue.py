"""Replay each four-key query as four real consecutive single-key requests."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from bench.engine import EOS
from bench.inputs import Tokenizer, sha
from .prepare import END, LOOKUP, PINS, header, short_text, validate
from .restore import Archive, IDENT
from .run import LIMIT, command, record, service, token_csv

USER = "\n<|im_start|>user\n"


def groups(cases):
    """Recover the question order using identifiers in the question text alone."""
    by_key = {}
    for row in cases:
        if row["category"] == "single":
            (key,) = IDENT.findall(row["question"].encode())
            by_key[key] = row
    for row in cases:
        if row["category"] == "four":
            keys = IDENT.findall(row["question"].encode())
            if len(keys) != 4:
                raise ValueError("Expected four keys")
            yield row["id"], [by_key[k] for k in keys]


def continue_chat(suffix, answer, user):
    """Keep earlier evidence and real replies, including mistakes and clipped replies."""
    end = [] if answer[-1] in EOS else [EOS[0]]
    return suffix + answer + end + user


def chat(api, tok, cases, handle=None, n=0, archive=None):
    arm = "full" if handle else "isolate"
    head, user, sep = header(tok), tok.encode(USER), tok.encode(LOOKUP)[0]
    rows = []
    for group, turns in groups(cases):
        history = []
        for turn, row in enumerate(turns, 1):
            start = perf_counter()
            q = row["question"]
            if handle:
                text = LOOKUP + q + END
                lookup = None
            else:
                text = short_text(archive, q)
                lookup = (perf_counter() - start) * 1000
            suffix = history + tok.encode(text)
            if handle:
                if suffix[0] != sep:
                    raise ValueError("Lookup boundary changed")
                prompt = f"#{handle}+" + token_csv(suffix[1:])
                length = n + len(suffix)
                expected = range(n, length + 1)
            else:
                prompt = token_csv(head + suffix)
                length = len(head) + len(suffix)
                expected = (0,)
            out = api.generate(LIMIT, prompt, length, expected, start)
            ms = (perf_counter() - start) * 1000
            ans = record(tok, row, arm, out, ms)
            ans.update(group=group, turn=turn, history=len(history), lookup_ms=lookup)
            rows.append(ans)
            history = continue_chat(suffix, out["ids"], user)
    return rows


def run(args):
    tok = Tokenizer(args.tokenizer)
    source = args.data / args.name
    cases, prefix = validate(tok, source, args.name)
    dest = args.out / args.name
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(corpus=args.name, journal_sha256=PINS[args.name]["journal"])
    n = len(prefix) if prefix else 0
    meta["prefix_tokens"] = n
    sep = tok.encode(LOOKUP)[0]
    rows = []
    if n:
        with service(command(args, n, sep), dest) as api:
            start = perf_counter()
            api.send("PROMPTI " + token_csv(prefix + [sep]))
            prompt, _ = api.read("PROMPT")
            if int(prompt[2]) != n + 1:
                raise RuntimeError("Incomplete held prefix")
            handle = prompt[1]
            prime = api.generate(1, "#" + handle, n + 1, (0,))
            meta["setup_ms"] = (perf_counter() - start) * 1000
            meta["prefill_ms"] = prime["read_ms"]
            rows.extend(chat(api, tok, cases, handle=handle, n=n))
            api.send("PFREE " + handle)
        (dest / "engine.log").rename(dest / "full.log")
    with service(command(args, 0, sep), dest) as api:
        start = perf_counter()
        with Archive(source / "journal.txt", meta["journal_sha256"]) as archive:
            meta["index_ms"] = (perf_counter() - start) * 1000
            rows.extend(chat(api, tok, cases, archive=archive))
    meta["generation_sha256"] = sha(json.dumps([r["ids"] for r in rows], separators=(",", ":")))
    for arm in ("full", "isolate"):
        subset = [r for r in rows if r["arm"] == arm]
        if subset:
            meta[arm] = dict(
                n=len(subset), ok=sum(r["ok"] for r in subset), em=sum(r["em"] for r in subset)
            )
    for name, result in [("answers", rows), ("summary", meta)]:
        (dest / (name + ".json")).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(meta, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=list(PINS))
    for flag in ["basalt", "model", "tokenizer", "data", "out"]:
        parser.add_argument("--" + flag, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
