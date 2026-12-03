"""Run the train-side Lencioni comparison with local weights and stage checkpoints."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime

from common import sha256
from gpu_smoke import workspace_environment


PROJECT = Path(__file__).resolve().parent


def build_steps(args):
    root = args.workspace
    data = root / "JREP/lencioni_regions/data"
    region = data / "server_prepared/manifest.csv"
    faces = data / "server_fullface/fullface_manifest.jsonl"
    images = root / "datasets/lencioni_mendeley"
    models = root / "models"
    dino = models / "dino"
    checkpoint = models / "dino_vitbase8_pretrain.pth"
    qwen = models / "Qwen3-VL-4B-Instruct"
    dino_args = ["--dino-repo", dino]
    face_args = ["--manifest", faces, "--images-root", images]
    predictions = [args.out / name / "predictions.jsonl" for name in ("fullface_A", "fullface_B")]
    steps = [
        ("dino_train", "extract_dino.py",
         ["--manifest", region, "--images-root", images, "--split", "train", *dino_args,
          "--checkpoint", checkpoint, "--batch-size", args.batch_size], "features.npz"),
        ("svm", "train_svm.py",
         ["--manifest", region, "--features", args.out / "dino_train/features.npz"], "classifiers.pkl"),
    ]
    for model in ("A", "B"):
        model_args = (["--training-manifest", region, "--classifiers", args.out / "svm/classifiers.pkl",
                       *dino_args, "--dino-checkpoint", checkpoint] if model == "A" else [])
        steps.append((f"fullface_{model}", "ground_fullface.py",
                      [*face_args, "--model", model, "--model-path", qwen, "--split", "train",
                       "--limit-images", args.images, *model_args], "predictions.jsonl"))
    steps.extend([
        ("comparison", "evaluate_fullface.py",
         ["--manifest", faces, "--predictions", *predictions], "comparison.json"),
        ("review", "render_fullface.py",
         [*face_args, "--predictions", *predictions], "report.html"),
    ])
    inputs = [region, faces, dino / "hubconf.py", dino / "vision_transformer.py", dino / "utils.py",
              checkpoint, qwen / "config.json", qwen / "model.safetensors.index.json"]
    return steps, inputs, images, qwen


def command(script, options, out):
    return [sys.executable, "-B", "-u", str(PROJECT / script), *map(str, options), "--out", str(out)]


def run_steps(args, steps, inputs, qwen):
    code = {p.name: sha256(p) for p in sorted(PROJECT.glob("*.py"))}
    shards = sorted(qwen.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No local Qwen weight shards: {qwen}")
    # The immutable manifests and source are hashed. File stamps guard against changing
    # model files between stages without rereading multi-GB weights on each restart.
    plan = {
        "commands": [command(script, options, args.out / name) for name, script, options, _ in steps],
        "code_sha256": code,
        "input_sha256": {str(p): sha256(p) for p in inputs if p.suffix != ".pth"},
        "model_files": {str(p): [p.stat().st_size, p.stat().st_mtime_ns]
                        for p in [*shards, *qwen.glob("*.json"), *(p for p in inputs if p.suffix == ".pth")]},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_file = args.out / "plan.json"
        if plan_file.exists():
            if json.loads(plan_file.read_text()) != plan:
                raise ValueError("Inputs, code, or options changed. Choose a new --out directory.")
        else:
            if any(p.name != ".lock" for p in args.out.iterdir()):
                raise ValueError("Choose an empty --out directory or a run created by this script.")
            draft = args.out / ".plan.tmp"
            draft.write_text(json.dumps(plan, indent=2) + "\n")
            draft.replace(plan_file)
        for name, script, options, artifact in steps:
            final = args.out / name
            if final.exists():
                if not (final / artifact).is_file():
                    raise ValueError(f"Missing output in committed stage: {final / artifact}")
                print(f"Already completed: {name}", flush=True)
                continue

            # Keep failed attempts for inspection. Publish a phase only after it exits
            # successfully and produces its expected output.
            attempt = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=args.out))
            partial = attempt / "output"
            print(f"{datetime.now().isoformat(timespec='seconds')}  Starting {name}", flush=True)
            try:
                subprocess.run(command(script, options, partial), cwd=PROJECT, check=True,
                               timeout=args.stage_timeout_minutes * 60)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(f"{name} stopped. Partial output: {attempt}. Rerun the same command to retry.") from exc
            if not (partial / artifact).is_file():
                raise RuntimeError(f"{name} did not produce {artifact}: {attempt}")
            partial.rename(final)
            attempt.rmdir()
            print(f"Completed: {name}", flush=True)
    print(f"Done. Results: {args.out / 'comparison/comparison.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--images", type=int, default=16, help="Number of train full faces for both A and B")
    parser.add_argument("--batch-size", type=int, default=8, help="DINO batch size")
    parser.add_argument("--stage-timeout-minutes", type=int, default=120)
    parser.add_argument("--plan", action="store_true", help="Print commands without loading models or writing files")
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    args.out = args.out.resolve()
    if not args.workspace.is_relative_to("/workspace") or not args.out.is_relative_to(args.workspace / "JREP/lencioni_regions/runs"):
        parser.error("--out must be below /workspace/JREP/lencioni_regions/runs")
    if args.out == args.workspace / "JREP/lencioni_regions/runs":
        parser.error("--out must be a dedicated run directory")
    if min(args.images, args.batch_size, args.stage_timeout_minutes) < 1:
        parser.error("--images, --batch-size and --stage-timeout-minutes must be positive")
    steps, inputs, images, qwen = build_steps(args)
    if args.plan:
        for name, script, options, _ in steps:
            print(shlex.join(command(script, options, args.out / name)))
        return
    for path in [*inputs, images, qwen]:
        if not path.exists():
            parser.error(f"Missing server input: {path}")
    workspace_environment(args.workspace)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    run_steps(args, steps, inputs, qwen)


if __name__ == "__main__":
    main()
