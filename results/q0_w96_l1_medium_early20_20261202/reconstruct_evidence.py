"""Verify and reconstruct the published evidence archive without overwriting files."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
            size += len(chunk)
    return size, sha.hexdigest()


def verify(path, record):
    actual = digest(path)
    expected = (record["bytes"], record["sha256"])
    if actual != expected:
        raise ValueError(f"Integrity mismatch: {path.name}; expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Destination; defaults to the archive beside this script")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    manifest = json.loads((base / "EVIDENCE_PARTS.json").read_text(encoding="utf-8-sig"))
    output = args.output or base / manifest["archive"]
    # The published manifest uses basenames; reject paths outside its directory.
    names = [manifest["archive"]] + [part["name"] for part in manifest["parts"]]
    if any(Path(name).name != name or name in (".", "..") or "/" in name or "\\" in name for name in names):
        raise ValueError("Manifest filenames must be simple basenames")
    if len(names) != len(set(names)):
        raise ValueError("Manifest filenames must be unique")
    for part in manifest["parts"]:
        verify(base / part["name"], part)
        print(f"Verified {part['name']}")
    if output.exists():
        verify(output, manifest)
        print(f"Already verified: {output}")
        return
    created = False
    complete = False
    try:
        # Exclusive creation refuses overwrite, including a concurrent creator.
        with output.open("xb") as destination:
            created = True
            sha = hashlib.sha256()
            size = 0
            for part in manifest["parts"]:
                with (base / part["name"]).open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        destination.write(chunk)
                        sha.update(chunk)
                        size += len(chunk)
            if (size, sha.hexdigest()) != (manifest["bytes"], manifest["sha256"]):
                raise ValueError("Reconstructed archive does not match the manifest")
        complete = True
    finally:
        if created and not complete:
            output.unlink(missing_ok=True)
    print(f"Reconstructed and verified: {output}")
    print(f"SHA-256: {manifest['sha256']}")


if __name__ == "__main__":
    main()
