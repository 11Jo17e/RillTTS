"""Run trajectory warm-start, rollout warm-start and four-step DMD."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import yaml


def verify_checkpoint(path):
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Missing or invalid checkpoint: {path}")


def launch(stage, output, common, **options):
    argv = [sys.executable, "-u", "-m", f"rill_tts_onnx.training.{stage}", *common,
            "--output", str(output)]
    for name, value in options.items():
        if value is not None:
            argv.extend(("--" + name.replace("_", "-"), str(value)))
    print(f"Starting {stage} in {output}", flush=True)
    package_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (package_root, env.get("PYTHONPATH"))))
    subprocess.run(argv, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "teacher", "manifest", "latent-stats", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume-dmd", type=Path)
    parser.add_argument("--dmd-steps", type=int, help="Absolute final DMD step")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    trajectory = dict(config["trajectory"])
    init_step = trajectory.pop("rollout_init_step")
    rollout = config["rollout"]
    distill = dict(config["dmd"])
    if not 1 <= init_step <= trajectory["steps"]:
        parser.error("rollout_init_step must be within the trajectory stage")
    if args.dmd_steps is not None:
        distill["steps"] = args.dmd_steps

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pipeline_lock = (out / '.pipeline.lock').open('a')
    fcntl.flock(pipeline_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    teacher = args.teacher.resolve(strict=True)
    manifest = args.manifest.resolve(strict=True)
    stats = args.latent_stats.resolve(strict=True)
    common = ["--teacher", str(teacher), "--manifest", str(manifest), "--latent-stats", str(stats),
              "--device", args.device, "--workers", str(config["workers"])]
    run = dict(teacher=str(teacher), manifest=str(manifest), latent_stats=str(stats),
               trajectory=config["trajectory"], rollout=rollout,
               dmd={k: v for k, v in distill.items() if k != "steps"})
    stamp = out / "pipeline.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != run:
            parser.error("Output directory belongs to another distillation configuration")
    else:
        with stamp.open("x") as file:
            json.dump(run, file, indent=2)
    warm_dir = out / "warm"
    init = warm_dir / f"warm_{init_step:06d}.pt"
    trajectory_final = warm_dir / f"warm_{trajectory['steps']:06d}.pt"
    rollout_dir = out / "rollout"
    warm = rollout_dir / f"warm_{rollout['steps']:06d}.pt"
    if args.resume_dmd is None:
        if not (trajectory_final.is_file() and init.is_file()):
            launch("warmstart", warm_dir, common, save_step=init_step, **trajectory)
        verify_checkpoint(trajectory_final)
        verify_checkpoint(init)
        if not warm.is_file():
            launch("rollout", rollout_dir, common, init=init, **rollout)
    else:
        verify_checkpoint(args.resume_dmd)
    verify_checkpoint(warm)
    dmd_dir = out / "dmd"
    target = dmd_dir / f"dmd_{distill['steps']:06d}.pt"
    if not target.is_file():
        launch("dmd", dmd_dir, common, warm=warm, resume=args.resume_dmd, **distill)
    verify_checkpoint(target)
    print(target)
    pipeline_lock.close()


if __name__ == "__main__":
    main()
