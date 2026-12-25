"""Write a compact EMA-only checkpoint for inference or use as a DMD teacher."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from rill_tts_onnx.torch_model.checkpoint import load_ema_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    state = load_ema_checkpoint(args.checkpoint)
    source_config = state["config"]
    config = {key: source_config[key] for key in ("model", "training") if key in source_config}
    config["resources"] = {
        key: source_config["resources"][key] for key in ("sample_rate", "latent_hz")
    }
    payload = {key: state[key] for key in ("ema", "ema_text", "vocab_sha256", "step")}
    payload["config"] = config
    if "distillation" in state:
        payload["distillation"] = state["distillation"]
    with NamedTemporaryFile(dir=args.output.parent, prefix=".rill-tts-weights-") as temp:
        torch.save(payload, temp)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
