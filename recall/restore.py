"""Index an immutable journal by compound IDs and recover original bytes."""

import argparse
import hashlib
import mmap
import re
import sys
from pathlib import Path

IDENT = re.compile(
    rb"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+){2,}(?![A-Za-z0-9_-])"
)


class Archive:
    """A byte range per line and a posting list per key. No value extraction."""

    def __init__(self, path, expected=None):
        with Path(path).open("rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.sha = hashlib.sha256(self.data).hexdigest()
        if expected is not None and self.sha != expected:
            self.data.close()
            raise ValueError("Journal SHA-256 mismatch")
        self.lines = []
        self.hits = {}
        for i, raw in enumerate(iter(self.data.readline, b"")):
            end = self.data.tell()
            self.lines.append((end - len(raw), end))
            for key in set(IDENT.findall(raw)):
                self.hits.setdefault(key, []).append(i)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.data.close()

    def get(self, i):
        if not 0 <= i < len(self.lines):
            raise ValueError("Line number out of range")
        start, end = self.lines[i]
        return self.data[start:end]

    def select(self, key=None, line=None, version="all"):
        if key is not None:
            indices = self.hits.get(key.encode())
            if not indices:
                raise ValueError("Unknown key")
            if version == "first":
                indices = indices[:1]
            elif version == "last":
                indices = indices[-1:]
        elif line is not None:
            indices = [line - 1]
        else:
            indices = range(len(self.lines))
        for i in indices:
            yield self.get(i)

    def evidence(self, question):
        """For assignment events, the last matching line is authoritative."""
        keys = IDENT.findall(question.encode())
        if not keys or any(k not in self.hits for k in keys):
            raise ValueError("Benchmark question must reference known compound IDs")
        return "\n".join(self.get(self.hits[k][-1]).decode().rstrip("\r\n") for k in keys)

    def verify(self):
        check = hashlib.sha256()
        for chunk in self.select():
            check.update(chunk)
        if check.hexdigest() != self.sha:
            raise ValueError("Reconstructed journal differs from the input")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--key")
    g.add_argument("--line", type=int, help="line number starting at 1")
    g.add_argument("--verify", action="store_true")
    p.add_argument("--version", choices=("all", "first", "last"), default="all")
    p.add_argument("--sha256", help="expected input SHA-256")
    args = p.parse_args()
    if args.version != "all" and not args.key:
        p.error("--version requires --key")
    try:
        with Archive(args.path, args.sha256) as archive:
            if args.verify:
                archive.verify()
                print(f"{archive.sha}  lines={len(archive.lines)}  keys={len(archive.hits)}")
            else:
                for chunk in archive.select(args.key, args.line, args.version):
                    sys.stdout.buffer.write(chunk)
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
