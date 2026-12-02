"""Load the freeze file and fingerprint every executable experiment source file."""

from pathlib import Path

from q0.common import canonical_hash, read_json, sha256


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent


def load_config():
    config = read_json(PACKAGE_ROOT / "configs/q0c.json")
    arms = {
        "R64": {"steps": 64, "symmetric": False},
        "R256": {"steps": 256, "symmetric": False},
        "S64": {"steps": 64, "symmetric": True},
        "S256": {"steps": 256, "symmetric": True},
    }
    inner = config["sampling"]
    if (config["arms"] != arms or config["parent_update"] != 15000 or config["training_updates"] != 0
            or inner["common_candidates"] != [128, 64]
            or inner["reference_split"] != "test" or inner["width"] != 96
            or inner["rope_scale"] != 1 or inner["temperature"] != 1 or inner["batch_size"] != 1
            or inner["schedule"] != "cosine" or inner["precision"] != "bf16"
            or config["statistics"]["reference_split"] != "test" or config["statistics"]["posthoc_source"] != "R64"
            or config["statistics"]["paired_bootstrap_repeats"] != 2000):
        raise ValueError("Frozen Q0-C protocol differs from the four-arm approval")
    return config


def source_manifest():
    paths = sorted([
        *PACKAGE_ROOT.joinpath("src").rglob("*.py"),
        *PACKAGE_ROOT.joinpath("scripts").glob("*.py"),
        *PACKAGE_ROOT.joinpath("configs").glob("*.json"),
    ])
    files = {p.relative_to(PACKAGE_ROOT).as_posix(): sha256(p) for p in paths}
    # Q0-B contributes its already verified read-only source loader.
    dependencies = ("q0b/src/q0b/source.py", "q0_w96_l1_medium_early20/scripts/supervise.py")
    external = {name: sha256(REPO_ROOT / name) for name in dependencies}
    return {"files": files, "dependency_files": external,
            "aggregate_sha256": canonical_hash({"files": files, "dependency_files": external})}
