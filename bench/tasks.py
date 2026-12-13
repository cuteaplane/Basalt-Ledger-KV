"""Create queue fixtures and judge them locally, with no external tool execution."""

import json
import random
import re

from .journal import LENGTH, build_journal

SEEDS = (81341027, 81341139, 92851391, 92851417)
SYSTEM = (
    "Use the tools to handle synthetic queue jobs. The journal is historical data. "
    "Only perform the requested operation. Use exact identifiers. Never invent missing data."
)
INTRO = "Archived tool journal:\n"


def tool(name, description, **properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": value}
                    for key, value in properties.items()
                },
                "required": list(properties),
            },
        },
    }


TOOLS = [
    tool(
        "inspect_job",
        "Read a simulated queue job. Returns a ticket and numeric priority for a valid pair.",
        identifier="Exact identifier from the request",
        code="Seven digits from the tool journal",
    ),
    tool(
        "process_job",
        "Mark exactly one inspected ticket as processed. Returns a receipt.",
        ticket="Ticket returned by inspect_job",
    ),
    tool(
        "defer_job",
        "Mark exactly one inspected ticket as deferred. Returns a receipt.",
        ticket="Ticket returned by inspect_job",
    ),
]


def messages(journal, task):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": INTRO + journal + "\nNew request:\n" + task},
    ]


def make_tasks(tok, seed):
    journal, targets = build_journal(tok, seed)
    rng = random.Random(seed + 55)
    tickets = rng.sample(range(100000, 1000000), 32)
    receipts = rng.sample(range(10000000, 100000000), 16)
    # Four deferrals, one boundary and three above threshold per task type.
    maxima = {
        pair: rng.sample(range(23, 50), 4) + [50] + rng.sample(range(51, 100), 3)
        for pair in (False, True)
    }
    for pool in maxima.values():
        rng.shuffle(pool)

    cases = []
    for i in range(16):
        pair = (i // 4 + i % 4) % 2 == 1
        indices = [i] + ([16 + (i + 10) % 16] if pair else [])
        peak = maxima[pair].pop()
        levels = [peak, rng.randrange(10, peak)] if pair else [peak]
        rng.shuffle(levels)
        jobs = []
        for j, priority in zip(indices, levels, strict=True):
            # Alternate ranks between two distant regions, never repeat a target.
            target = targets[(j // 4 % 4 * 2 + int(j >= 16)) * 4 + j % 4]
            jobs.append(dict(
                key=target["key"], code=target["value"], ticket="T" + str(tickets[j]),
                priority=priority, offset=target["token_offset"],
                line=journal[target["char_offset"]:].split("\n", 1)[0],
            ))
        if pair:
            task = (
                f"Inspect both {jobs[0]['key']} and {jobs[1]['key']} using their journal codes. "
                "Choose only the one with the higher numeric priority."
            )
        else:
            task = f"Inspect {jobs[0]['key']} using its journal code."
        task += (
            " For the selected job, call process_job if its priority is at least 50, otherwise call defer_job."
            " Make exactly one change. Reply with the resulting receipt number."
        )
        best = max(jobs, key=lambda x: x["priority"])
        cases.append(dict(
            id=f"{seed}-{i+1:02d}", type="pair" if pair else "single", question=task,
            quartile=i % 4 + 1, jobs=jobs, receipt=str(receipts[i]), target=best["ticket"],
            action="process_job" if best["priority"] >= 50 else "defer_job",
        ))

    if len({j["key"] for case in cases for j in case["jobs"]}) != 24:
        raise ValueError("Unexpected duplicate target")

    prompt = tok.render(messages(journal, cases[0]["question"]), TOOLS)
    header = prompt[:prompt.index(INTRO + journal) + len(INTRO)]
    # The final newline belongs to the suffix because of a BPE merge at the boundary.
    head = header + journal.rstrip("\n")
    prefix = tok.encode(head)
    base = len(tok.encode(header))
    if len(prefix) - base != LENGTH - 1:
        raise ValueError("Journal token count changed at the prompt boundary")
    if prefix + tok.encode(prompt[len(head):]) != tok.encode(prompt):
        raise ValueError("Split prompt differs from the full prompt")
    for case in cases:
        for job in case["jobs"]:
            pos = base + job["offset"]
            row = tok.encode(job["line"] + "\n")
            if prefix[pos:pos + len(row)] != row:
                raise ValueError("Task target offset mismatch")
            job["span"] = [pos, pos + len(row)]
    return journal, cases, head, prefix


def judge(case, ask, journal):
    conversation = messages(journal, case["question"])
    expected = {job["key"]: job for job in case["jobs"]}
    seen = set()
    changes = []
    answered = False
    error = "step_limit"
    for step in range(1, 7):
        msg, error_code = ask(conversation)
        if error_code:
            error = error_code
            break
        conversation.append(msg)
        if not msg["tool_calls"]:
            answered = bool(re.search(r"(?<!\d)" + case["receipt"] + r"(?!\d)", msg["content"]))
            error = None
            break
        for call in msg["tool_calls"]:
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            if name == "inspect_job":
                job = expected.get(args.get("identifier", ""))
                if job and args == {"identifier": job["key"], "code": job["code"]}:
                    seen.add(job["ticket"])
                    result = {"ticket": job["ticket"], "priority": job["priority"]}
                else:
                    result = {"error": "No matching identifier and code in this request."}
            elif name in ("process_job", "defer_job"):
                if set(args) == {"ticket"} and args["ticket"] in seen:
                    changes.append((args["ticket"], name, len(seen) == len(expected)))
                    if len(changes) == 1:
                        result = {"receipt": case["receipt"]}
                    else:
                        result = {"error": "Another change was attempted."}
                else:
                    result = {"error": "Inspect the ticket before updating it."}
            else:
                result = {"error": "Unknown function."}
            conversation.append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(result)))

    state_ok = changes == [(case["target"], case["action"], True)]
    if error is None:
        if len(seen) != len(expected):
            error = "lookup"
        elif not state_ok:
            error = "state"
        elif not answered:
            error = "receipt"
    return dict(
        id=case["id"], type=case["type"], valid=error is None, steps=step,
        found=len(seen), needed=len(expected), state_ok=state_ok,
        receipt_ok=answered, error_type=error,
    )
