"""Interactive Basalt replay and parsing of this fixture's string-valued tools."""

import json
import os
import re
import subprocess
from contextlib import contextmanager

from .tasks import TOOLS

RESERVE = 2048
LIMIT = 256
EOS = (248046, 248044)


def parse(text, request):
    parts = re.split(r"<tool_call>(.*?)</tool_call>", text, flags=re.S)
    plain = "".join(parts[::2]).strip()
    if any(t in plain for t in ("<tool_call", "</tool_call>", "<function=", "<parameter=")):
        raise ValueError("invalid tool markup")
    calls = []
    for i, block in enumerate(parts[1::2]):
        match = re.fullmatch(r"\s*<function=([^<>\s]+)>(.*?)</function>\s*", block, re.S)
        if not match:
            raise ValueError("invalid function markup")
        name, body = match.groups()
        args = {}
        while body.strip():
            param = re.match(r"\s*<parameter=([^<>\s]+)>(.*?)</parameter>", body, re.S)
            if not param:
                raise ValueError("invalid parameter markup")
            key, value = param.groups()
            if key in args:
                raise ValueError("duplicate key")
            args[key] = value.removeprefix("\n").removesuffix("\n")
            body = body[param.end():]
        calls.append(dict(type="function", id=f"c{request}_{i}", function=dict(name=name, arguments=args)))
    return dict(role="assistant", content=plain, tool_calls=calls)


def asker(tok, head, request):
    """Start a new branch for each task. Keep exact model-generated token IDs between turns."""
    previous = None

    def ask(messages):
        nonlocal previous
        prompt = tok.render(messages, TOOLS)
        if not prompt.startswith(head):
            raise ValueError("Chat template changed the shared prefix")
        if previous is None:
            suffix = tok.encode(prompt[len(head):])
        else:
            boundary = "<|im_start|>assistant\n"
            turns = prompt.rsplit(boundary, 2)
            if len(turns) != 3 or "<|im_end|>" not in turns[1]:
                raise ValueError("Missing assistant boundary")
            appended = turns[1].split("<|im_end|>", 1)[1] + boundary + turns[2]
            suffix = previous + tok.encode(appended)
        if len(suffix) + LIMIT > RESERVE:
            return None, "context_limit"
        index, ids = request(suffix)
        previous = suffix + ids
        done = ids[-1] in EOS
        try:
            msg = parse(tok.decode(ids[:-1] if done else ids), index)
        except ValueError as err:
            return None, str(err)
        return msg, None if done else "truncated"

    return ask


def write_json(file, obj):
    file.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def command(args, directory, prefix_len):
    return [
        str(args.basalt), "--model", str(args.model),
        "--tokens-file", str(directory / "input.ids"),
        "--record-replay", str(directory / "input.replay"),
        "--max-context", str(prefix_len + RESERVE), "--max-new", str(LIMIT),
        "--spec", "0", "--greedy", "--eos-ids", ",".join(map(str, EOS)),
        "--kv", "int8", "--ple-io", "ram", "--prefill", "8192",
        "--adapt-swaps", "0", "--reproducible", "--gpu", "0",
        "--expert-profile", str(args.expert_profile), "--record-stdin", "--record-trace",
    ]


@contextmanager
def worker(args, directory, prefix_len, info):
    mode = "full" if info["policy"] == "full" else "record"
    cmd = command(args, directory, prefix_len)
    if args.gpu is None:
        env = os.environ.copy()
    else:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    engine_log = directory / "engine.log"
    with engine_log.open("w", encoding="utf-8") as log, subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        bufsize=1, text=True, encoding="utf-8", errors="replace", env=env,
    ) as proc:
        calls = 0

        def read(tag):
            start = f"{tag} {mode} "
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith(start):
                    return line.split()
            raise RuntimeError(f"Basalt stopped before {tag}. See {engine_log}")

        def request(suffix):
            nonlocal calls
            proc.stdin.write(f"{len(suffix)} " + " ".join(map(str, suffix)) + "\n")
            proc.stdin.flush()
            fields = read("record_answer")
            if int(fields[2]) != calls or len(fields) <= 5:
                raise RuntimeError("Invalid or out-of-order engine response")
            calls += 1
            return calls, list(map(int, fields[5:]))

        try:
            values = read("record_kv")[2:]
            stats = {
                k: float(v) if k.endswith("_ms") else int(v)
                for k, v in zip(values[::2], values[1::2], strict=True)
            }
            if (stats["prefix"], stats["cells"], stats["reserve"]) != (prefix_len, info["cells"], RESERVE):
                raise RuntimeError(f"Unexpected retention or reserve. See {engine_log}")
            if stats["group_before"] - stats["group_after"] != stats["released_bytes"]:
                raise RuntimeError("Inconsistent KV mapping accounting")
            yield stats, request
            proc.stdin.write("0\n")
            proc.stdin.flush()
            log.write(proc.stdout.read())
            if proc.wait() != 0:
                raise RuntimeError(f"Basalt exited with {proc.returncode}. See {engine_log}")
        finally:
            if proc.poll() is None:
                proc.kill()
