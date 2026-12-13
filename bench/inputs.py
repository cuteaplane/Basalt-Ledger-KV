"""Local text-only chat rendering and history-only retention rules."""

import csv
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

from .journal import LENGTH

RESULTS = Path(__file__).resolve().parents[1] / "results"
POLICIES = ("full", "joined", "fields")
FIELD = re.compile(r"[a-z]+-r[0-9]{2}-[a-z]+|(?<!\d)\d{7}(?!\d)")
GROUP = 4
WINDOW = 32


def reference(table, seed, policy):
    with (RESULTS / (table + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [
            r for r in csv.DictReader(f)
            if (r["arm"], r["seed"], r["policy"]) == ("base", str(seed), policy)
        ]


class Tokenizer:
    """Use only the compatibility tokenizer and template, with no remote model code."""

    def __init__(self, directory):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer as Backend

        self.backend = Backend.from_file(str(directory / "tokenizer.json"))
        self.backend.no_padding()
        self.backend.no_truncation()
        template = (directory / "chat_template.jinja").read_text(encoding="utf-8")
        # The generation tags only delimit the assistant loss mask in Transformers.
        template = template.replace("{%- generation -%}", "{%- if true -%}")
        template = template.replace("{%- endgeneration -%}", "{%- endif -%}")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False)
        self.template = env.from_string(template)

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def batch(self, texts):
        return [s.ids for s in self.backend.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids):
        return self.backend.decode(ids, skip_special_tokens=False)

    def offsets(self, text, ids):
        encoded = self.backend.encode(text, add_special_tokens=False)
        if encoded.ids != ids:
            raise ValueError("Text and token IDs do not round-trip")
        return encoded.offsets

    def render(self, messages, tools):
        return self.template.render(
            messages=messages, tools=tools, add_generation_prompt=True, reasoning_effort="off",
        )


def page_ranges(text, offsets, policy, header_size):
    """Return increasing four-token page IDs, excluding the automatic partial tail."""
    if policy not in ("joined", "fields"):
        raise ValueError(f"Unknown compact policy {policy!r}")
    starts, ends = zip(*offsets)
    n = len(offsets)
    pages = set(range((header_size + GROUP - 1) // GROUP))
    pages.update(range(max(0, n - WINDOW) // GROUP, n // GROUP))
    pos = 0
    for line in text.splitlines(keepends=True):
        matches = list(FIELD.finditer(line))
        if policy == "joined":
            # The envelope spans both fields, connecting text and one page per side.
            spans = [(matches[0].start(), matches[-1].end(), 1)] if len(matches) >= 2 else []
        else:
            spans = [(m.start(), m.end(), 0) for m in matches]
        for left, right, pad in spans:
            lo = bisect_right(ends, pos + left)
            hi = bisect_left(starts, pos + right)
            pages.update(range(lo // GROUP - pad, (hi + GROUP - 1) // GROUP + pad))
        pos += len(line)
    return sorted(p for p in pages if 0 <= p < n // GROUP)


def replay(prefix, pages):
    """The interactive format uses one dummy request. None selects no eviction."""
    selected = pages or []
    return (
        f"Q4REC1 {len(prefix)} {int(pages is not None)} {len(selected)} 1 0 0 1\n"
        + " ".join(map(str, selected)) + "\n1\n1 1\n"
    )


def sha(data):
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def build_inputs(seed, policy, tasks, offsets):
    journal, cases, head, prefix = tasks
    header_size = len(prefix) - (LENGTH - 1)
    pages = None if policy == "full" else page_ranges(head, offsets, policy, header_size)
    ids = " ".join(map(str, prefix)) + "\n"
    spec = replay(prefix, pages)
    kept = len(prefix) if pages is None else GROUP * len(pages) + len(prefix) % GROUP
    hashes = {
        "history_sha256": sha(journal),
        "cases_sha256": sha(json.dumps(cases, ensure_ascii=False, indent=2) + "\n"),
        "prefix_sha256": sha(ids),
        "replay_sha256": sha(spec),
    }
    row, = reference("memory", seed, policy)
    for key, value in {**hashes, "prefix": len(prefix), "cells": kept}.items():
        if str(value) != row[key]:
            raise ValueError(
                f"{seed}/{policy}: mismatch {key}, expected {row[key]}, got {value}. "
                "Check the tokenizer-compat revision and Python version."
            )
    return ids, spec, {"seed": seed, "policy": policy, "cells": kept, **hashes}
