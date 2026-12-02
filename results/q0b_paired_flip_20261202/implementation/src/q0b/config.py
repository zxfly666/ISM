"""Load the one supported protocol and collect the executable source identity."""

from pathlib import Path

from q0.common import canonical_hash, read_json, sha256


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent
FIXED_CONFIG = PACKAGE_ROOT / "configs" / "q0b.json"


def load_config(path=FIXED_CONFIG):
    expected = read_json(FIXED_CONFIG)
    candidate = read_json(path)
    if canonical_hash(candidate) != canonical_hash(expected):
        raise ValueError("Q0-B requires the unchanged fixed configuration")
    return candidate


def source_manifest():
    paths = sorted(
        [*PACKAGE_ROOT.joinpath("src").rglob("*.py"),
         *PACKAGE_ROOT.joinpath("scripts").glob("*.py"),
         *PACKAGE_ROOT.joinpath("configs").glob("*.json")]
    )
    files = {p.relative_to(PACKAGE_ROOT).as_posix(): sha256(p) for p in paths}
    return {"files": files, "aggregate_sha256": canonical_hash(files)}
