"""RedAE audio I/O through the exported codec graphs."""
from math import gcd
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

SAMPLE_RATE, HOP, ALIGNMENT, DIM = 24000, 960, 3840, 64


def read_mono(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError(f"Expected nonempty, finite reference audio: {path}")
    wave = wave.mean(axis=1, dtype=np.float32)
    if rate != SAMPLE_RATE:
        factor = gcd(rate, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // factor, rate // factor)
    return wave


class RedAE:
    def __init__(self, codec_dir, *, threads=4, decoder=True):
        if threads < 1:
            raise ValueError("threads must be positive")
        codec_dir = Path(codec_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(codec_dir / "redae_encoder.onnx"), options, providers=providers)
        self.decoder = (ort.InferenceSession(str(codec_dir / "redae_decoder.onnx"), options, providers=providers)
                        if decoder else None)

    def encode(self, wave):
        frames = (len(wave) + HOP - 1) // HOP
        aligned = np.pad(wave, (0, -len(wave) % ALIGNMENT))
        latent, = self.encoder.run(None, {"wave": aligned[None]})
        latent = latent[:, :frames]
        if latent.shape != (1, frames, DIM) or not np.isfinite(latent).all():
            raise ValueError("RedAE returned invalid reference latents")
        return latent

    def decode(self, latent, samples):
        audio, = self.decoder.run(None, {"latent": latent})
        audio = audio.reshape(-1)
        if audio.size < samples:
            audio = np.pad(audio, (0, samples - audio.size))
        return audio[:samples]
