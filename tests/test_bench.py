"""Standard-library unit tests. No accelerator, model or tokenizer required."""

import unittest

from bench.engine import parse
from bench.inputs import POLICIES, page_ranges, reference, replay
from bench.tasks import SEEDS, judge


def call(name, **arguments):
    return {"id": "test", "function": {"name": name, "arguments": arguments}}


def play(case, *turns):
    script = iter(turns)

    def ask(messages):
        turn = next(script)
        content = turn if isinstance(turn, str) else ""
        calls = [] if isinstance(turn, str) else turn
        return {"role": "assistant", "content": content, "tool_calls": calls}, None

    return judge(case, ask, "synthetic journal")


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.case = {
            "id": "case", "type": "pair", "question": "inspect both",
            "target": "T1", "action": "process_job", "receipt": "12345678",
            "jobs": [
                {"key": "a", "code": "1111111", "ticket": "T1", "priority": 50},
                {"key": "b", "code": "2222222", "ticket": "T2", "priority": 49},
            ],
        }
        self.inspect = [
            call("inspect_job", identifier=j["key"], code=j["code"])
            for j in self.case["jobs"]
        ]
        self.commit = [call("process_job", ticket="T1")]

    def test_pair_success(self):
        result = play(self.case, self.inspect, self.commit, "receipt 12345678")
        self.assertTrue(result["valid"])
        self.assertEqual(result["found"], 2)

    def test_guessing_the_receipt_is_not_enough(self):
        result = play(self.case, "12345678")
        self.assertFalse(result["valid"])
        self.assertEqual(result["error_type"], "lookup")

    def test_inspect_before_update(self):
        result = play(self.case, self.inspect[:1], self.commit, self.inspect[1:], "12345678")
        self.assertEqual(result["error_type"], "state")

    def test_repeated_or_wrong_update(self):
        for updates in (self.commit * 2, [call("defer_job", ticket="T1")]):
            result = play(self.case, self.inspect, updates, "12345678")
            self.assertEqual(result["error_type"], "state")

    def test_delimited_receipt(self):
        self.assertEqual(play(self.case, self.inspect, self.commit, "123456789")["error_type"], "receipt")

    def test_parser(self):
        arg = "<parameter=ticket>\nT1\n</parameter>"
        markup = "<tool_call><function=process_job>{}</function></tool_call>"
        result = parse(markup.format(arg), 2)
        self.assertEqual(result["tool_calls"][0]["function"], self.commit[0]["function"])
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            parse(markup.format(arg * 2), 2)
        with self.assertRaisesRegex(ValueError, "invalid tool markup"):
            parse("<tool_call>", 2)


class InputTest(unittest.TestCase):
    def test_joining_keeps_connecting_words_and_both_neighbor_pages(self):
        # One character per simulated token. The fields begin at 8 and end at 38.
        text = " " * 8 + "ash-r04-west" + " " * 11 + "1234567" + "\n" + "x" * 64
        offsets = [(i, i + 1) for i in range(len(text))]
        fields = set(page_ranges(text, offsets, "fields", 4))
        joined = set(page_ranges(text, offsets, "joined", 4))
        self.assertEqual({p for p in fields if p <= 11}, {0, 2, 3, 4, 7, 8, 9})
        self.assertEqual({p for p in joined if p <= 11}, set(range(11)))
        self.assertLess(fields, joined)
        self.assertEqual(max(joined), len(text) // 4 - 1)

    def test_replay_omits_tail(self):
        self.assertEqual(replay(range(11), [1]), "Q4REC1 11 1 1 1 0 0 1\n1\n1\n1 1\n")
        self.assertEqual(replay(range(11), None), "Q4REC1 11 0 0 1 0 0 1\n\n1\n1 1\n")

    def test_matched_ids_and_policy_order(self):
        for seed in SEEDS:
            ids = []
            for policy in POLICIES:
                episodes = reference("episodes", seed, policy)
                self.assertEqual(len(episodes), 16)
                ids.append({r["id"] for r in episodes})
                self.assertEqual(len(reference("memory", seed, policy)), 1)
            self.assertEqual(len(ids[0]), 16)
            self.assertEqual(ids[0], ids[1])
            self.assertEqual(ids[1], ids[2])
