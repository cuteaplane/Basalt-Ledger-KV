"""Check local inputs against the pinned experiment, without network access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

MANIFEST = Path(__file__).resolve().parents[1] / "artifacts.json"


def check(path, digest, size=None):
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path.name}, expected {size} bytes")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {sha.hexdigest()}")
    return sha.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True, help="tokenizer-compat directory")
    p.add_argument("--model", type=Path, help="original NVFP4 .basalt file")
    args = p.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    try:
        result = {name: check(args.tokenizer / name, digest)
                  for name, digest in manifest["tokenizer"]["sha256"].items()}
        if args.model is not None:
            model = manifest["model"]
            result[model["file"]] = check(args.model, model["sha256"], model["bytes"])
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
