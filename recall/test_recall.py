"""CPU checks for the archive, scoring and cache-reuse guards."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from unittest.mock import patch

from . import timing
from .dialogue import continue_chat, groups
from .prepare import short_ids
from .restore import Archive
from .run import Service, grade


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "journal.txt"
        self.original = (
            "全角  abc-012-old = 2316001\r\n\nabc-012-other = 2345678\n改号 abc-012-old = 1555777  "
        ).encode()
        self.path.write_bytes(self.original)
        self.digest = hashlib.sha256(self.original).hexdigest()

    def test_round_trip_with_empty_lines_and_no_final_newline(self):
        with Archive(self.path, self.digest) as arc:
            arc.verify()
            self.assertEqual(b"".join(arc.select()), self.original)
            self.assertEqual(b"".join(arc.select(line=2)), b"\n")
            with self.assertRaises(ValueError):
                list(arc.select(line=0))

    def test_versions_and_unknown(self):
        with Archive(self.path) as arc:
            versions = list(arc.select(key="abc-012-old"))
            self.assertEqual(versions, self.original.splitlines(keepends=True)[::3])
            for version, index in [("first", 0), ("last", -1)]:
                self.assertEqual(
                    list(arc.select("abc-012-old", version=version)), [versions[index]]
                )
            with self.assertRaises(ValueError):
                arc.evidence("abc-012-ol")

    def test_modified_journal_fails_closed(self):
        self.path.write_bytes(self.original + b"\n")
        with self.assertRaises(ValueError):
            Archive(self.path, self.digest)

    def test_prompt_includes_latest_source_lines_in_requested_order(self):
        with Archive(self.path) as arc:
            # An identity encoder gives the exact short prompt as text.
            question = "abc-012-old、abc-012-other"
            prompt = short_ids(SimpleNamespace(encode=str), "header", arc, question)
            self.assertIn("改号 abc-012-old = 1555777  \nabc-012-other = 2345678", prompt)
            self.assertNotIn("2316001", prompt)


class BenchmarkTests(unittest.TestCase):
    def test_one_distinct_code(self):
        gold = ["1234567"]
        self.assertEqual(grade("1234567\n", gold), (True, True))
        self.assertEqual(grade("code: 1234567 1234567", gold), (True, False))
        for reply in ("", "x1234567", "01234567", "1234567, 9999999"):
            self.assertEqual(grade(reply, gold), (False, False))

    def test_four_codes_must_be_in_order(self):
        gold = ["1111111", "2222222", "3333333", "4444444"]
        self.assertEqual(grade(", ".join(gold), gold), (True, False))
        self.assertEqual(grade(" ".join(reversed(gold)), gold), (False, False))

    def test_unexpected_reuse_rejected(self):
        proc = SimpleNamespace(
            stdin=io.StringIO(),
            stdout=io.StringIO("REUSED 3\nT 42\nDONE 1 12 2.3 4.5 stop 0 0 3\n"),
        )
        with self.assertRaisesRegex(RuntimeError, "Unexpected KV reuse"):
            Service(proc, io.StringIO()).generate(48, "#1", 12, (0,))


class DialogueTests(unittest.TestCase):
    def test_group_question_order_without_targets(self):
        rows = [{"id": i, "category": "single", "question": f"item-00-{i}?"} for i in range(4)]
        rows.append(
            dict(id=7, category="four", question="item-00-1, item-00-3, item-00-0, item-00-2")
        )
        self.assertEqual([r["id"] for r in next(groups(rows))[1]], [1, 3, 0, 2])

    def test_history_carries_generation_and_closes_clipped_reply(self):
        suffix, actual, user = [271, 81], [11, 12], [198, 248045, 846, 198]
        expected = suffix + actual + [248046] + user
        self.assertEqual(continue_chat(suffix, actual, user), expected)
        self.assertEqual(continue_chat(suffix, actual + [248046], user), expected)


class ReplayTests(unittest.TestCase):
    def replay(self, mode, strict, change=None):
        # All 4M answers matched exactly. Stand in for private token IDs with zeros.
        with (timing.HERE / "latency.csv").open(encoding="ascii", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["mode"] == mode and r["corpus"] == "4m"]
        for row in rows:
            row.update(ids=[0] * (int(row["generated"]) - 1) + [248046], ok=1, em=1)
        digest = hashlib.sha256(
            json.dumps([r["ids"] for r in rows], separators=(",", ":")).encode()
        ).hexdigest()
        startup = timing.read_json(timing.HERE / "startup.json")
        startup[mode] = {"4m": {"generation_sha256": digest}}
        if change == "token":
            rows[0]["ids"][0] = 99
        elif change:
            rows[0][change] = 0
        argv = ["--" + mode, "test-output"] + (["--strict"] if strict else [])
        with (
            patch.object(timing, "read_json", side_effect=[startup, {"index_ms": 1}, rows]),
            redirect_stdout(io.StringIO()) as printed,
        ):
            timing.main(argv)
        return printed.getvalue()

    def test_matching_runs_and_report_only(self):
        for mode in ("serial", "dialogue"):
            self.assertIn("tokens_match True scores_match True", self.replay(mode, True))
            self.assertIn("tokens_match False", self.replay(mode, False, "token"))

    def test_strict_rejects_token_or_score_changes(self):
        for mode in ("serial", "dialogue"):
            for change in ("token", "em"):
                with self.subTest(mode=mode, change=change):
                    with self.assertRaisesRegex(SystemExit, "Replay mismatch"):
                        self.replay(mode, True, change)

    def test_strict_requires_a_replay_directory(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            timing.main(["--strict"])
        self.assertEqual(exc.exception.code, 2)
