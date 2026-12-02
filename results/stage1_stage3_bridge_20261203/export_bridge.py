"""Export, verify and stage Bridge evidence without changing the run or Git.

Remote: export --run RUN --repo REPO --output NEW_DIR [--test-xml XML]
Download TRANSFER_MANIFEST.json and every basename in its delivery_files map.
Local: verify --package DOWNLOAD_DIR
Local: finalize --package DOWNLOAD_DIR --output NEW_PUBLICATION_DIR
Local: unpack --package DOWNLOAD_OR_PUBLICATION_DIR --output NEW_EVIDENCE_DIR

This is a structural and byte-integrity check, not a new scientific analysis.
The separate completed-run audit is included when present. Q0-A L512 parents
are deliberately outside this package; the run's fixed test banks are included.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile


PART_SIZE = 32 * 1024 * 1024
SCHEMA = "bridge-export-v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def record(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def write_json(path, value):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def safe_name(name, *, basename=False):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or str(path) != name or "\\" in name or ":" in name
            or any(part in (".", "..") for part in path.parts)
            or (basename and len(path.parts) != 1)):
        raise ValueError(f"Unsafe relative filename: {name!r}")
    return path


def inside(root, name):
    safe_name(name)
    path = Path(root) / name
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path escapes root: {name}")
    if path.is_symlink():
        raise ValueError(f"Symlink is not an evidence file: {name}")
    return path


def check_record(path, expected):
    actual = record(path)
    if actual != {key: expected[key] for key in ("bytes", "sha256")}:
        raise ValueError(f"File bytes/hash differ: {path}")
    return actual


def validate_completed_run(run):
    """Bind the existing runner/evaluation declarations; do not rerun models."""
    state = read(run / "status.json")
    if not (state.get("state") == "complete" and state.get("complete") is True
            and state.get("update") == 50000 and state.get("samples") == 768):
        raise ValueError("Export requires completed C-only 50k / 768-sample Bridge status")
    final = read(run / "training/final_identity.json")
    if (final.get("update") != 50000 or final.get("reported_weight_rule") != "final_50000"
            or final.get("microbatches_by_width") != {str(w): 20000 for w in (32, 48, 64, 80, 96)}):
        raise ValueError("Final identity must declare final50k and 20k microbatches per width")
    checkpoint = inside(run, final["checkpoint"])
    if record(checkpoint)["sha256"] != final["sha256"]:
        raise ValueError("Final checkpoint bytes differ from training/final_identity.json")
    shared = None
    width_checks = {}
    for width in (64, 96, 128):
        generation = run / f"evaluation/generation/C/W{width}"
        summary = read(generation / "summary.json")
        ident = read(generation / "identity.json")
        result = read(run / f"evaluation/results_W{width}.json")
        reference = run / f"evaluation/references/W{width}"
        reference_meta = read(reference / "manifest.json")
        seeds = summary["generation_seeds"]
        if (len(seeds) != 256 or len(set(seeds)) != 256
                or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds)):
            raise ValueError(f"Invalid generation seed list W{width}")
        if shared is None:
            shared = seeds
        if seeds != shared or ident.get("generation_seeds") != seeds or result.get("generation_seeds") != seeds:
            raise ValueError(f"Common generation seed identity differs W{width}")
        if (not summary.get("complete") or summary.get("sample_count") != 256
                or summary.get("reference_count") != 2048 or summary.get("reference_split") != "test"
                or summary["checkpoint"]["checkpoint_sha256"] != final["sha256"]
                or ident.get("checkpoint_sha256") != final["sha256"]):
            raise ValueError(f"Incomplete or different generation checkpoint W{width}")
        frozen = dict(steps=64, schedule="cosine", temperature=1.0, rope_scale=1.0,
                      symmetrization=False, update=50000, arm="C", width=width)
        if any(ident.get(key) != value for key, value in frozen.items()):
            raise ValueError(f"Generation protocol differs W{width}")
        if (not result.get("complete") or result.get("reference_split") != "test"
                or result.get("sample_count_per_arm") != 256 or result.get("reference_count") != 2048
                or result.get("arm_order") != ["C"] or result.get("comparison_available") is not False):
            raise ValueError(f"Unexpected final statistical scope W{width}")
        bootstrap = read(run / f"evaluation/bootstrap/W{width}/identity.json")
        if bootstrap.get("repeats") != 2000 or bootstrap.get("preflight") is not False:
            raise ValueError(f"Incomplete formal bootstrap declaration W{width}")
        if reference_meta.get("n") != 2048 or reference_meta.get("reference_split") != "test":
            raise ValueError(f"Reference bank must declare 2048 independent-test parents W{width}")
        if record(reference / "bank.npz")["sha256"] != reference_meta["bank_sha256"]:
            raise ValueError(f"Reference bank hash differs W{width}")
        actual = {path.name for path in generation.glob("sample_*.npz")}
        if actual != {f"sample_{i:04d}.npz" for i in range(256)}:
            raise ValueError(f"Expected exactly sample_0000..0255 W{width}")
        if not (generation / "single_response/predictions.npz").is_file():
            raise ValueError(f"Missing persisted single-response predictions W{width}")
        width_checks[str(width)] = dict(generated=256, reference=2048, bootstrap=2000)
    required = ("REPORT_ZH.md", "configs/effective_config.json", "configs/protocol.json",
        "configs/budget_lock.json", "manifests/source.json", "manifests/code.json",
        "manifests/historical_catalog.json", "manifests/runtime_budget.json",
        "training/training_history.json", "training/training_history.csv",
        "evaluation/baseline_checks.json")
    for name in required:
        if not (run / name).is_file():
            raise ValueError(f"Required Bridge artifact missing: {name}")
    audit_path = run / "audit_completed.json"
    if audit_path.exists() and read(audit_path).get("passed") is not True:
        raise ValueError("Existing completed-run audit did not pass")
    return dict(schema="bridge-export-structural-check-v1", passed=True,
        scope="Persisted completion declarations, protocol/counts and bound checkpoint/reference hashes; "
              "does not independently recompute scientific metrics or checkpoint tensors",
        scientific_audit_included=audit_path.exists(), widths=width_checks,
        checkpoint_sha256=final["sha256"], training_updates=50000,
        historical_B_comparison_available=False)


def source_snapshot(run, repo, output):
    frozen = read(run / "manifests/code.json")
    requested = {f"bridge/{name}": digest for name, digest in frozen["bridge"].items()}
    requested.update(frozen["upstream"])
    files = {}
    for name, digest in requested.items():
        path = inside(repo, name)
        rec = record(path)
        if rec["sha256"] != digest:
            raise ValueError(f"Runtime source differs from frozen manifest: {name}")
        files[name] = path
    # Tests/docs/environment are supplemental review material, distinguished from
    # the exact runtime hashes above. Never scan the repository indiscriminately.
    extras = [repo / name for name in ("pyproject.toml", "uv.lock", "requirements-stage0.txt", "bridge/README.md")]
    # q0b.source authenticates original Q0-A tests/scripts/configs as well as
    # imported modules, so an import-only dependency snapshot is insufficient.
    for package in ("q0_w96_l1_medium_early20", "q0b", "q0c", "bridge"):
        for folder in ("src", "scripts", "tests", "tools"):
            extras.extend((repo / package / folder).rglob("*.py"))
        extras.extend((repo / package / "configs").glob("*.json"))
        extras.extend((repo / package).glob("README*.md"))
    for path in extras:
        if path.is_file():
            name = path.relative_to(repo).as_posix()
            files[name] = inside(repo, name)
    manifest = dict(schema="bridge-source-export-v1", frozen_runtime_manifest_sha256=record(run / "manifests/code.json")["sha256"],
        files={name: {**record(path), "role": "frozen_runtime" if name in requested else "supplemental"}
               for name, path in sorted(files.items())})
    write_json(output / "SOURCE_MANIFEST.json", manifest)
    with tarfile.open(output / "bridge_frozen_code.tar.gz", "x:gz", compresslevel=4) as archive:
        for name, path in sorted(files.items()):
            archive.add(path, arcname=name, recursive=False)
        archive.add(output / "SOURCE_MANIFEST.json", arcname="SOURCE_MANIFEST.json", recursive=False)
    return manifest


def review_member(name, final_checkpoint):
    path = PurePosixPath(name)
    if len(path.parts) == 1:
        return True
    if path.parts[0] in ("configs", "manifests", "figures", "logs", "supervisor"):
        return True
    if name == final_checkpoint:
        return True
    if path.parts[0] == "training":
        return len(path.parts) == 2 and path.suffix in (".json", ".csv", ".jsonl")
    if path.parts[0] == "preflight":
        return path.suffix in (".json", ".csv") and "references" not in path.parts and "samples" not in path.parts
    if path.parts[0] == "evaluation":
        return (len(path.parts) == 2 and path.suffix == ".json") or path.name in (
            "summary.json", "identity.json", "manifest.json")
    return False


def split_archive(path):
    parts, digest, size = [], hashlib.sha256(), 0
    with path.open("rb") as source:
        while block := source.read(PART_SIZE):
            dest = path.with_name(f"{path.name}.part{len(parts)+1:02d}")
            with dest.open("xb") as stream:
                stream.write(block)
            parts.append(dict(name=dest.name, bytes=len(block), sha256=hashlib.sha256(block).hexdigest()))
            digest.update(block)
            size += len(block)
    return dict(archive=path.name, bytes=size, sha256=digest.hexdigest(), parts=parts)


def export(run, repo, output, test_xml=None):
    run, repo, output = (Path(path).resolve() for path in (run, repo, output))
    if output.is_relative_to(run):
        raise ValueError("Export directory must be outside the immutable run")
    validation = validate_completed_run(run)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "EXPORT_VALIDATION.json", validation)
    source_snapshot(run, repo, output)
    files = {}
    omitted = []
    for path in sorted(run.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink inside the result directory: {path}")
        if path.is_file():
            name = path.relative_to(run).as_posix()
            safe_name(name)
            if path.name.endswith(".tmp") or ".tmp." in path.name:
                omitted.append(dict(path=name, reason="Incomplete temporary file"))
            else:
                files[name] = path
    for name in ("SOURCE_MANIFEST.json", "bridge_frozen_code.tar.gz", "EXPORT_VALIDATION.json"):
        if name in files:
            raise ValueError(f"Reserved export filename already in run: {name}")
        files[name] = output / name
    exporter = Path(__file__).resolve()
    if "export_bridge.py" in files or "bridge_pytest.xml" in files:
        raise ValueError("Reserved exporter/test filename already exists in the run")
    files["export_bridge.py"] = exporter
    if test_xml is not None:
        files["bridge_pytest.xml"] = Path(test_xml).resolve()
    for suffix in (".process.json", ".exit.json", ".supervisor.log", ".console.log"):
        path = run.with_name(run.name + suffix)
        if path.is_file():
            files[f"supervisor/{path.name}"] = path
    records = {name: record(path) for name, path in sorted(files.items())}
    manifest = dict(schema=SCHEMA, source_run=str(run), files=records, omitted=omitted,
        validation=validation, scope="Complete new Bridge run, final/intermediate model weights, generated samples, "
        "fixed test-reference banks, training/diagnostic/bootstrap evidence and frozen source. "
        "Original Q0-A L512 train/val/test parent fields remain separately stored and are not exported.")
    write_json(output / "EXPORT_MANIFEST.json", manifest)
    checkpoint = read(run / "training/final_identity.json")["checkpoint"]
    for archive_name, review_only in (("run_evidence.tar.gz", False), ("review_files.tar.gz", True)):
        with tarfile.open(output / archive_name, "x:gz", compresslevel=4) as archive:
            for name, path in sorted(files.items()):
                if not review_only or review_member(name, checkpoint):
                    # Refuse an in-flight log or artifact change after manifest creation.
                    check_record(path, records[name])
                    archive.add(path, arcname=name, recursive=False)
            archive.add(output / "EXPORT_MANIFEST.json", arcname="EXPORT_MANIFEST.json", recursive=False)
    write_json(output / "EVIDENCE_PARTS.json", split_archive(output / "run_evidence.tar.gz"))
    shutil.copyfile(exporter, output / "export_bridge.py")
    delivery = {path.name: record(path) for path in sorted(output.iterdir())
                if path.is_file() and path.name != "run_evidence.tar.gz"}
    write_json(output / "TRANSFER_MANIFEST.json", dict(schema="bridge-transfer-v1", delivery_files=delivery,
        excluded_remote_work_files=["run_evidence.tar.gz"],
        instruction="SFTP TRANSFER_MANIFEST.json plus every delivery_files basename; the whole archive is represented by its parts."))
    # Verify the serialized archive, not just files read before tar creation.
    verified = verify(output)
    return {**verified, "output": str(output), "delivery_files": len(delivery) + 1}


class PartsReader(io.RawIOBase):
    """Read ordered archive parts as a single stream without a second large file."""
    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def read(self, size=-1):
        chunks = []
        remaining = size
        while remaining != 0:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.current = path.open("rb")
            block = self.current.read(remaining)
            if block:
                chunks.append(block)
                if size >= 0:
                    remaining -= len(block)
            else:
                self.current.close()
                self.current = None
        return b"".join(chunks)

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def verify_tar(stream, expected, *, require_all, destination=None):
    seen = set()
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for item in archive:
            name = item.name
            safe_name(name)
            if not item.isfile() or name in seen or name not in expected:
                raise ValueError(f"Unexpected, duplicate or nonregular tar member: {name}")
            target_record = expected[name]
            if item.size != target_record["bytes"]:
                raise ValueError(f"Tar member length differs: {name}")
            digest, size = hashlib.sha256(), 0
            dest = None
            try:
                if destination is not None:
                    path = inside(destination, name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    dest = path.open("xb")
                with archive.extractfile(item) as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                        size += len(block)
                        if dest is not None:
                            dest.write(block)
            finally:
                if dest is not None:
                    dest.close()
            if dict(bytes=size, sha256=digest.hexdigest()) != target_record:
                raise ValueError(f"Tar member bytes/hash differ: {name}")
            seen.add(name)
    if require_all and seen != set(expected):
        raise ValueError(f"Archive is missing {len(set(expected) - seen)} declared members")
    return seen


def verify(package):
    package = Path(package).resolve()
    publication_files = 0
    if (package / "PUBLICATION_MANIFEST.json").is_file():
        publication = read(package / "PUBLICATION_MANIFEST.json")
        if publication.get("schema") != "bridge-publication-v1":
            raise ValueError("Unexpected Bridge publication schema")
        for name, expected in publication["files"].items():
            check_record(inside(package, name), expected)
            publication_files += 1
    transfer = read(package / "TRANSFER_MANIFEST.json")
    for name, expected in transfer["delivery_files"].items():
        safe_name(name, basename=True)
        check_record(inside(package, name), expected)
    manifest = read(package / "EXPORT_MANIFEST.json")
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unexpected Bridge export schema")
    parts = read(package / "EVIDENCE_PARTS.json")
    names = [item["name"] for item in parts["parts"]]
    safe_name(parts["archive"], basename=True)
    if not names or len(set(names)) != len(names) or parts["archive"] in names:
        raise ValueError("Archive parts must be nonempty and uniquely named")
    digest, size = hashlib.sha256(), 0
    for item in parts["parts"]:
        safe_name(item["name"], basename=True)
        path = inside(package, item["name"])
        check_record(path, item)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
    if (size, digest.hexdigest()) != (parts["bytes"], parts["sha256"]):
        raise ValueError("Whole archive bytes/hash differ from ordered parts")
    expected = {**manifest["files"], "EXPORT_MANIFEST.json": record(package / "EXPORT_MANIFEST.json")}
    with PartsReader([package / name for name in names]) as stream:
        members = verify_tar(stream, expected, require_all=True)
    with (package / "review_files.tar.gz").open("rb") as stream:
        reviewed = verify_tar(stream, expected, require_all=False)
    source = read(package / "SOURCE_MANIFEST.json")
    source_expected = {name: {key: value[key] for key in ("bytes", "sha256")}
                       for name, value in source["files"].items()}
    source_expected["SOURCE_MANIFEST.json"] = record(package / "SOURCE_MANIFEST.json")
    with (package / "bridge_frozen_code.tar.gz").open("rb") as stream:
        source_members = verify_tar(stream, source_expected, require_all=True)
    return dict(passed=True, archive_sha256=parts["sha256"], archive_bytes=parts["bytes"],
        complete_members=len(members), review_members=len(reviewed), source_members=len(source_members),
        publication_files_verified=publication_files)


def finalize(package, output):
    package, output = Path(package).resolve(), Path(output).resolve()
    verified = verify(package)
    output.mkdir(parents=True, exist_ok=False)
    manifest = read(package / "EXPORT_MANIFEST.json")
    expected = {**manifest["files"], "EXPORT_MANIFEST.json": record(package / "EXPORT_MANIFEST.json")}
    with (package / "review_files.tar.gz").open("rb") as stream:
        verify_tar(stream, expected, require_all=False, destination=output)
    transfer = read(package / "TRANSFER_MANIFEST.json")
    for name in ["TRANSFER_MANIFEST.json", *transfer["delivery_files"]]:
        dest = output / name
        if dest.exists():
            check_record(dest, record(package / name))
        else:
            shutil.copyfile(package / name, dest)
    with (output / ".gitattributes").open("x", encoding="utf8", newline="\n") as stream:
        stream.write("# Preserve every published evidence byte.\n* -text whitespace=cr-at-eol\n")
    parts = read(output / "EVIDENCE_PARTS.json")
    links = " / ".join(f"[{i:02d}]({item['name']})" for i, item in enumerate(parts["parts"], 1))
    intro = ("# Stage 1–3 Bridge：C 候选基线\n\n"
        "C 完成 50,000 次更新，并以最终权重在 W64、W96、W128 各生成 256 张。"
        "历史 A/B/D 权重尚未取得；本发布不包含 B/C 单因素因果对照。\n\n"
        "- [中文报告](REPORT_ZH.md) · [最终权重身份](training/final_identity.json)\n"
        "- [运行来源](manifests/source.json) · [配置](configs/effective_config.json)\n"
        "- [代码归档](bridge_frozen_code.tar.gz) · [源码清单](SOURCE_MANIFEST.json)\n"
        f"- 完整证据分卷：{links}\n\n"
        "完整归档含本次模型、768 个生成构型、三个固定 test MC bank、训练与诊断记录、"
        "重抽样索引和冻结源码。原始 Q0-A L512 父场未重复公开，须另行取得才能逐字节复用训练输入。\n\n"
        "浏览层保留服务器报告原字节；EXPORT_MANIFEST.json 绑定原始证据，"
        "PUBLICATION_MANIFEST.json 绑定发布文件。导出核验不替代科学审计。\n\n"
        "```bash\npython export_bridge.py verify --package .\n"
        "python export_bridge.py unpack --package . --output ../bridge_evidence\n```\n"
        "第二条命令将已校验的全部证据解包至新目录，拒绝覆盖现有目录。\n")
    with (output / "README.md").open("x", encoding="utf8", newline="\n") as stream:
        stream.write(intro)
    verified_links = 0
    for document in (output / "README.md", output / "REPORT_ZH.md"):
        for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            relative = link.split("#", 1)[0]
            if not (document.parent / relative).is_file():
                raise ValueError(f"Broken publication link in {document.name}: {link}")
            verified_links += 1
    records = {path.relative_to(output).as_posix(): record(path)
               for path in sorted(output.rglob("*")) if path.is_file()}
    if any(item["bytes"] >= 50 * 1024 * 1024 for item in records.values()):
        raise ValueError("A browser-publication file exceeds the 50MiB split protocol")
    write_json(output / "PUBLICATION_MANIFEST.json", dict(schema="bridge-publication-v1", files=records,
        export_manifest_sha256=record(package / "EXPORT_MANIFEST.json")["sha256"],
        archive_verification=verified, report="REPORT_ZH.md", report_changed=False,
        historical_B_comparison_available=False, verified_relative_links=verified_links))
    return dict(output=str(output), publication_files=len(records) + 1, **verified)


def unpack(package, output):
    package, output = Path(package).resolve(), Path(output).resolve()
    verified = verify(package)
    output.mkdir(parents=True, exist_ok=False)
    manifest = read(package / "EXPORT_MANIFEST.json")
    expected = {**manifest["files"], "EXPORT_MANIFEST.json": record(package / "EXPORT_MANIFEST.json")}
    parts = read(package / "EVIDENCE_PARTS.json")
    with PartsReader([package / item["name"] for item in parts["parts"]]) as stream:
        verify_tar(stream, expected, require_all=True, destination=output)
    return dict(output=str(output), **verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export")
    for name in ("run", "repo", "output"):
        export_parser.add_argument("--" + name, type=Path, required=True)
    export_parser.add_argument("--test-xml", type=Path)
    for command in ("verify", "finalize", "unpack"):
        child = commands.add_parser(command)
        child.add_argument("--package", type=Path, required=True)
        if command in ("finalize", "unpack"):
            child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        result = export(args.run, args.repo, args.output, args.test_xml)
    elif args.command == "verify":
        result = verify(args.package)
    elif args.command == "finalize":
        result = finalize(args.package, args.output)
    else:
        result = unpack(args.package, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
