"""Evaluate the original Bridge legacy-validation best checkpoint in an isolated run."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

import torch


def execute(args):
    for subdir in ("src", "q0_w96_l1_medium_early20/src", "q0b/src", "bridge/src"):
        sys.path.insert(0, str(args.repo / subdir))

    from bridge import evaluation
    from critical_ising.masked_transformer import MaskedSpinTransformer, MaskedTransformerConfig
    from q0 import evaluation as q0_evaluation
    from q0.common import atomic_json, canonical_hash, read_json, sha256
    from q0b.source import _state_hash

    original, output = args.final_run, args.output
    if output == original or output.is_relative_to(original) or original.is_relative_to(output):
        raise ValueError("The supplementary output must be separate from the formal final run")
    completed = read_json(original / "status.json")
    if completed.get("state") != "complete" or completed.get("samples") != 768:
        raise ValueError("Need the completed, published 50k run")

    exported = read_json(args.export_manifest)["files"]

    def bound(relative):
        path = original / relative
        expected = exported[relative]
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Original file differs from the published evidence: {relative}")
        return path

    checkpoint_path = bound("training/checkpoint_best.pt")
    history = read_json(bound("training/training_history.json"))
    evaluated = [row for row in history if row.get("val_loss") is not None]
    best = min(evaluated, key=lambda row: (row["val_loss"], row["update"]))
    final = read_json(bound("training/final_identity.json"))
    summary = read_json(bound("training/training_summary.json"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    step = best["update"]
    if (step != 45500 or checkpoint["update"] != step or final["best_validation_update"] != step
            or summary["best_update"] != step
            or checkpoint["val_loss"] != best["val_loss"] or summary["best_val_loss"] != best["val_loss"]
            or checkpoint["model_config"] != final["model_config"]
            or checkpoint["model_config"]["rope_coordinate_scale"] != 0.3
            or checkpoint["model_config"]["rope_base"] != 10000
            or checkpoint["loss_objective"] != "nelbo" or checkpoint["mask_conditioning"] != "sampled_t"):
        raise ValueError("Best checkpoint does not match the original legacy-validation selection")
    original_seed_manifest = bound("evaluation/manifests/generation_seeds.json")
    seeds = read_json(original_seed_manifest)["generation_seeds"]
    for w in (64, 96, 128):
        generation = read_json(bound(f"evaluation/generation/C/W{w}/identity.json"))
        if (generation["generation_seeds"] != seeds or generation["checkpoint_sha256"] != final["sha256"]
                or generation["rope_scale"] != 1.0 or generation["symmetrization"] is not False
                or generation["steps"] != 64 or generation["schedule"] != "cosine"
                or generation["temperature"] != 1.0):
            raise ValueError(f"Cannot pair the W{w} generation identities")

    code = read_json(bound("manifests/code.json"))
    original_files = {f"bridge/{key}": value for key, value in code["bridge"].items()}
    original_files.update(code["upstream"])
    for name, expected in original_files.items():
        if sha256(args.repo / name) != expected:
            raise ValueError(f"Frozen evaluation source changed: {name}")
    if code["aggregate_sha256"] != canonical_hash({"bridge": code["bridge"], "upstream": code["upstream"]}):
        raise ValueError("Invalid original source manifest digest")

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The original generation path requires BF16-capable CUDA")
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    model = MaskedSpinTransformer(MaskedTransformerConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().requires_grad_(False)
    model_hash = _state_hash(checkpoint["model_state"])
    identity = dict(checkpoint_sha256=sha256(checkpoint_path), model_sha256=model_hash,
                    update=step, arm="C", model_config=checkpoint["model_config"],
                    checkpoint_selection="minimum original legacy validation loss (lambda=0.3)",
                    legacy_validation_rope_scale=0.3, legacy_validation_loss=best["val_loss"],
                    final_update=50000, final_legacy_validation_loss=summary["val_loss"],
                    paired_final_checkpoint_sha256=final["sha256"],
                    origin_code_sha256=code["aggregate_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "best_checkpoint_identity.json", identity, exclusive=True)
    shutil.copyfile(checkpoint_path, output / "checkpoint_best.pt")
    start = time.time()
    deadline = start + 2400
    out_eval = output / "evaluation"
    for w in (64, 96, 128):
        prefix = f"evaluation/references/W{w}/"
        for relative in sorted(n for n in exported if n.startswith(prefix)):
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bound(relative), destination)

    def best_identity(candidate, candidate_path, arm):
        if (arm != "C" or Path(candidate_path) != checkpoint_path
                or q0_evaluation._model_hash(candidate) != model_hash):
            raise ValueError("Validated best checkpoint differs from the evaluation model")
        return identity

    def progress(event):
        kind, done = event["event"], event.get("completed", 0)
        if kind == "bridge_generation" and (done == 1 or done % 64 == 0):
            print(f"BEST_GENERATION W{event['width']} {done}/256", flush=True)
        if kind == "bridge_bootstrap" and done == 2000:
            print(f"BEST_BOOTSTRAP W{event['width']} {done}/2000", flush=True)

    print(f"BEST_VERIFIED {step} {identity['checkpoint_sha256']} {best['val_loss']:.9f}", flush=True)
    with patch.object(evaluation, "_checkpoint_identity", best_identity):
        sampled = evaluation.run_final_evaluation(model, q0a_run=args.source_run,
            output_dir=out_eval, checkpoint_path=checkpoint_path, arm="C", device=device,
            deadline=deadline, generation_seeds=seeds, progress=progress)
    if not sampled["complete"]:
        raise RuntimeError(f"Best-checkpoint generation did not complete: {sampled}")
    del model
    torch.cuda.empty_cache()
    result = evaluation.finalize_comparison(out_eval, arms=("C",), deadline=deadline, progress=progress)
    if not result["complete"]:
        raise RuntimeError(f"Best-checkpoint statistics did not complete: {result}")
    atomic_json(output / "status.json",
                dict(state="complete", complete=True, update=step, samples=768,
                     elapsed_seconds=time.time() - start), exclusive=True)
    print("BEST_EVALUATION_COMPLETE", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "final-run", "source-run", "export-manifest", "output"):
        p.add_argument(f"--{key}", required=True, type=lambda path: Path(path).resolve())
    execute(p.parse_args())


if __name__ == "__main__":
    main()
