"""Recreate the four 131,072-token journals deterministically from seeds."""

import random

LENGTH = 131_072
QUERIES_PER_QUARTILE = 8


def inventory(rng):
    """Neighboring keys share components. Assign codes independently after permutation."""
    names = ("amber", "cinder", "willow", "cedar", "ash", "linen", "moss", "silt")
    keys = [f"{name}-r{rack:02d}-{port}" for name in names for rack in range(48)
            for port in ("north", "south", "east", "west", "upper", "lower", "inner", "outer")]
    rng.shuffle(keys)
    return iter(keys)


def event_rows(seed):
    rng = random.Random(seed)
    keys = inventory(rng)
    files = ("cache", "report", "queue", "route", "loader", "batch", "metric", "sync")
    operations = (
        "read_file path=src/{name}/policy.py lines={start}..{end} | stdout: policy settings and defaults read",
        "run_tests suite=tests/test_{name}.py | stdout: {count} checks passed, retry budget unchanged",
        "edit_file path=config/{name}.toml | stdout: applied patch for retry delay and checked formatting",
        "grep pattern=request_id path=logs/{name}.log | stdout: {count} matching entries in this interval",
        "git_status workspace={name} | stdout: two tracked paths inspected, build products ignored",
        "list_files path=artifacts/{name} | stdout: summary.json events.log index.txt; {count} entries",
    )
    layouts = (
        "read_file handoff.txt | stdout: identifier {key} has access code {value}",
        "run_tool audit-lookup | stdout: {value} assigned to {key} in the handoff register",
        "read_file approvals.csv | stdout: access_code,identifier => {value},{key}",
        "inspect manifest | stdout: ref={key}  code={value}  state=recorded",
        "scan notes | stdout: 交接记录标识符 {key} 对应的七位代码为 {value}",
    )
    row = 0
    while True:
        key = value = None
        if row % 3 == 1:
            key = next(keys)
            value = str(rng.randint(1_000_000, 9_999_999))
            event = rng.choice(layouts).format(key=key, value=value)
        else:
            start = rng.randint(1, 200)
            event = rng.choice(operations).format(name=rng.choice(files), start=start,
                                                  end=start + 15, count=rng.randint(4, 72))
        yield f"call-{row + 1:05d} {event}\n", key, value
        row += 1


def build_journal(tokenizer, seed):
    """Place questions at prespecified token depths via metadata recorded during generation."""
    def encode(s):
        return tokenizer.encode(s)

    text, candidates = [], []
    tokens = chars = 0
    events = event_rows(seed)
    while tokens < LENGTH - 100:
        group = [next(events) for _ in range(128)]
        segments = tokenizer.batch([line for line, _, _ in group])
        for (line, key, value), ids in zip(group, segments, strict=True):
            if tokens >= LENGTH - 100:
                break
            if key is not None:
                candidates.append(dict(key=key, value=value, token_offset=tokens, char_offset=chars))
            text.append(line)
            tokens += len(ids)
            chars += len(line)
    gap = LENGTH - tokens
    # The audit trailer consumes <100 tokens. Check the actual byte stream after tokenization.
    filler = None
    for n in range(gap + 1):
        tail = "audit tail" + " ok" * n + "\n"
        if len(encode(tail)) == gap:
            filler = tail
            break
    if filler is None:
        raise ValueError(f"Cannot fill {gap} remaining tokens")
    text.append(filler)
    journal = "".join(text)
    if len(encode(journal)) != LENGTH:
        raise ValueError("Tokenizer merged across event boundaries unexpectedly")

    rows = []
    k = QUERIES_PER_QUARTILE
    for rank in range(k):
        for quartile in range(4):
            center = (quartile + (rank + 0.5) / k) * LENGTH / 4
            item = min(candidates, key=lambda x:abs(x["token_offset"] - center))
            if item["token_offset"] * 4 // LENGTH != quartile:
                raise ValueError("Sample assigned to wrong quartile")
            rows.append(item)
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Sampled a key twice")
    return journal, rows
