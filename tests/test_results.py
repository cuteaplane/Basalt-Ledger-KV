"""Regression checks for the published, CPU-only evidence bundle."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_results.py"


class ResultTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "results"
        shutil.copytree(ROOT / "results", self.folder)

    def run_check(self):
        # Also test outside the checkout, with Python assertions disabled.
        return subprocess.run(
            [sys.executable, "-I", "-O", str(SCRIPT), "--results", str(self.folder)],
            cwd=self.folder.parent, text=True, capture_output=True, check=False,
        )

    def change(self, name, transform):
        path = self.folder / name
        with path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.reader(source))
        transform(rows)
        with path.open("w", encoding="utf-8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(rows)
        # Refresh just the changed hash so semantic checks have to catch the defect.
        manifest = self.folder / "SHA256SUMS"
        lines = manifest.read_text(encoding="ascii").splitlines()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text("".join(
            (digest + "  " + name if s.endswith("  " + name) else s) + "\n" for s in lines
        ), encoding="ascii")

    def test_reference(self):
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["mapped_mib"], [1510, 506, 326])
        self.assertEqual(report["joined_changes"], [4, 2])
        self.assertEqual(report["lookup_records"], 7040)
        self.assertEqual(report["fresh_fields"], [21, 21])
        self.assertEqual(report["yarn_hits"], [5, 29, 2])

    def test_checksum(self):
        with (self.folder / "summary.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        proc = self.run_check()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("checksum mismatch", proc.stderr)

    def test_duplicate_id(self):
        self.change("episodes.csv", lambda rows: rows.append(rows[1]))
        self.assertIn("duplicate episode", self.run_check().stderr)

    def test_invalid_mapping(self):
        def change_mapping(rows):
            rows[1][rows[0].index("released_bytes")] = "1"

        self.change("memory.csv", change_mapping)
        self.assertIn("invalid mapping", self.run_check().stderr)

    def test_invalid_verdict(self):
        def change_verdict(rows):
            rows[1][rows[0].index("valid")] = "0"

        self.change("episodes.csv", change_verdict)
        self.assertIn("invalid verdict", self.run_check().stderr)

    def test_pairing_by_id(self):
        def reverse_records(rows):
            rows[1:] = rows[:0:-1]

        self.change("episodes.csv", reverse_records)
        proc = self.run_check()
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_missing_lookup(self):
        self.change("detail.csv", lambda rows: rows.pop())
        self.assertIn("lookup IDs missing", self.run_check().stderr)

    def test_small_table(self):
        def flip_answer(rows):
            rows[1][3] = str(1 - int(rows[1][3]))

        self.change("small.csv", flip_answer)
        self.assertIn("small-model score mismatch", self.run_check().stderr)


if __name__ == "__main__":
    unittest.main()
