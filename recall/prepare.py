"""Rebuild the long journals and compare their digests to the original experiment."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from bench.inputs import Tokenizer, sha
from bench.journal import event_rows
from .restore import Archive

PINS = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
END = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
LOOKUP = "\n\nLookup request\n"
SIZES = {"128k": 131072, "1m": 1046400, "1m-b": 1046400, "4m": 4194304}
LARGE_SYSTEM = (
    "Use the supplied agent log. For one identifier, reply only with the seven-digit code "
    "belonging to that exact identifier. For a list, return the codes in the requested order separated by spaces, with nothing else."
)


QUESTIONS = (
    "What seven-digit code was recorded for {key}?",
    "Look up {key} in the journal and give its access code.",
    "请查出标识符 {key} 对应的七位编号。",
    "In the handoff for {key}, what was the assigned numeric code?",
    "Find the code belonging to the exact key {key}.",
    "日志中 {key} 被分配了哪个七位数字？",
    "Which seven digits should I copy into the form for {key}?",
    "请按原样返回 {key} 那一项的数字代码。",
)


def rows(start_seed):
    for j in range(20):
        it = event_rows(start_seed + j)
        for i in range(8000):
            text, k, v = next(it)
            text = text.replace(f"call-{i + 1:05d}", f"call-{i + 1 + j * 8000:06d}", 1)
            if k:
                label, num, side = k.split("-")
                key = f"{label}-r{int(num[1:]) + 48 * j:03d}-{side}"
                text = text.replace(k, key)
                k = key
            yield text, k, v


def build(tok, name):
    n = SIZES[name]
    left = n
    it = rows(6761000 if name == "1m-b" else 5761000)
    buf = []
    options = []
    while left > 100:
        chunk = [next(it) for i in range(256)]
        for (s, k, v), ids in zip(chunk, tok.batch([x[0] for x in chunk]), strict=True):
            if left <= 100:
                break
            if k:
                options.append(dict(key=k, value=v, offset=n - left, line=len(buf)))
            buf.append(s)
            left -= len(ids)
    footer = "audit tail\n"
    footer = "audit tail" + " ok" * (left - len(tok.encode(footer))) + "\n"
    assert len(tok.encode(footer)) == left
    journal = "".join(buf) + footer
    assert len(tok.encode(journal)) == n
    assert len({o["key"] for o in options}) == len(options)
    selected = [
        min(options, key=lambda r: abs(r["offset"] - n * (i + 0.5) / 64)) for i in range(64)
    ]
    assert len(set(r["value"] for r in selected)) == 64
    cases = []
    for i, r in enumerate(selected):
        cases.append(
            dict(
                id=f"{name}-key-{i + 1:02d}",
                category="single",
                question=QUESTIONS[(3 * i + 5) % 8].format(key=r["key"]),
                targets=[r],
            )
        )
    for i in range(16):
        parts = [selected[i + 16 * j] for j in range(4)]
        random.Random(89741 + i).shuffle(parts)
        q = "Return the four codes in this order: " + ", ".join(r["key"] for r in parts) + "."
        cases.append(
            dict(id=f"{name}-four-{i + 1:02d}", category="four", question=q, targets=parts)
        )
    return journal, dict(
        name=name,
        length=n,
        system=LARGE_SYSTEM,
        rows=cases,
        keys=len(options),
        sha=hashlib.sha256(journal.encode()).hexdigest(),
    )


def digest(ids):
    return sha(" ".join(map(str, ids)))


def header(tok):
    rendered = tok.render(
        [
            dict(role="system", content=LARGE_SYSTEM),
            dict(role="user", content="Tool journal follows.\n!JOURNAL!\nLookup request\nprobe"),
        ],
        None,
    )
    head, tail = rendered.split("!JOURNAL!")
    if tail != "\nLookup request\nprobe" + END:
        raise ValueError("Template mismatch")
    return tok.encode(head)


def short_text(archive, question):
    evidence = archive.evidence(question)
    text = (
        LOOKUP
        + question
        + "\n\nLatest matching records in request order:\n"
        + evidence
        + "\n\nAnswer only:"
        + END
    )
    return text


def short_ids(tok, head, archive, question):
    return head + tok.encode(short_text(archive, question))


def validate(tok, path, name):
    """Return verified cases and the exact held prefix (None beyond the native context)."""
    pins = PINS[name]
    cases = (path / "cases.json").read_bytes()
    if hashlib.sha256(cases).hexdigest() != pins["cases"]:
        raise ValueError(f"{name}: question file differs from reference")
    rows = json.loads(cases)["rows"]
    head = header(tok)
    with Archive(path / "journal.txt", pins["journal"]) as archive:
        archive.verify()
        prefix = None
        if pins["prefix"]:
            prefix = head + tok.encode(archive.data[:].decode().rstrip("\n"))
            if digest(prefix) != pins["prefix"]:
                raise ValueError(f"{name}: full token prefix mismatch")
        hashes = [digest(short_ids(tok, head, archive, r["question"])) for r in rows]
        if sha("\n".join(hashes) + "\n") != pins["short_prompts"]:
            raise ValueError(f"{name}: short prompt mismatch")
    return rows, prefix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", choices=tuple(SIZES), nargs="+", default=list(SIZES))
    args = p.parse_args()
    tok = Tokenizer(args.tokenizer)
    for name in args.sets:
        path = args.out / name
        path.mkdir(parents=True, exist_ok=False)
        journal, cases = build(tok, name)
        (path / "journal.txt").write_bytes(journal.encode())
        (path / "cases.json").write_bytes(
            (json.dumps(cases, ensure_ascii=False, indent=1) + "\n").encode()
        )
        validate(tok, path, name)
        print(
            f"OK {name}  tokens={SIZES[name]}  keys={cases['keys']}  sha256={cases['sha']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
