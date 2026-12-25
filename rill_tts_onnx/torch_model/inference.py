"""PyTorch Hanzi generator and text encoder with the exported RedAE codec."""
import argparse
import math

import torch

from .checkpoint import FlowCheckpoint
from .streaming import stream_latents
from ..redae import HOP, SAMPLE_RATE, RedAE, read_mono
from ..runtime import _estimate_seconds
from ..tokenizer import normalize_commas


class TorchTTS:
    sample_rate = SAMPLE_RATE

    def __init__(self, checkpoint, codec_dir, *, device="cpu", threads=4, steps=None):
        if threads < 1:
            raise ValueError("threads must be positive")
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(threads)
        self.checkpoint = FlowCheckpoint(checkpoint, device=self.device)
        self.guided = self.checkpoint.distillation is None
        self.steps = steps if steps is not None else (8 if self.guided else 4)
        if self.steps < 1 or (not self.guided and self.steps != 4):
            raise ValueError("The distilled checkpoint requires four sampling steps")
        self.codec = RedAE(codec_dir, threads=threads)

    @torch.inference_mode()
    def stream(self, reference_audio, reference_text, text, *, seconds=None, seed=1234):
        """Yield mono 24 kHz float32 PCM emitted from each new latent block."""
        if not reference_text.strip() or not text.strip():
            raise ValueError("Reference and target transcripts must be nonempty")
        wave = read_mono(reference_audio)
        prefix = (len(wave) + HOP - 1) // HOP
        max_frames = self.checkpoint.config["model"]["latent_seq_len"]
        available = (max_frames - prefix) * HOP / SAMPLE_RATE
        if seconds is None:
            seconds = min(available, _estimate_seconds(len(wave) / SAMPLE_RATE, reference_text, text))
        if not math.isfinite(seconds) or not 0 < seconds <= available:
            raise ValueError("Reference and target exceed the model duration budget")
        samples = round(seconds * SAMPLE_RATE)
        if samples < 1:
            raise ValueError("Target duration must contain at least one sample")
        frames = (samples + HOP - 1) // HOP
        reference = torch.from_numpy(self.codec.encode(wave)).to(self.device)
        transcript = reference_text.strip() + " " + normalize_commas(text.strip())
        features, lengths = self.checkpoint.text_encoder.encode([transcript])
        for block in stream_latents(self.checkpoint.model, reference, features, lengths, frames,
                                    steps=self.steps, guided=self.guided, seed=seed):
            count = min(samples, block.shape[1] * HOP)
            yield self.codec.decode(block.cpu().numpy(), count)
            samples -= count


def main():
    from ..cli import write_stream

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--codec-dir", required=True)
    parser.add_argument("--reference-audio", required=True)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    try:
        model = TorchTTS(args.checkpoint, args.codec_dir, device=args.device, threads=args.threads, steps=args.steps)
        blocks = model.stream(args.reference_audio, args.reference_text, args.text, seconds=args.seconds,
                              seed=args.seed)
        write_stream(blocks, args.output, model.sample_rate, f"torch-{model.steps}step")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"rill-tts-torch: {error}\n")


if __name__ == "__main__":
    main()
