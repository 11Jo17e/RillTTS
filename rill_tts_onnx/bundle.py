"""Model bundle schema and checksum verification."""
import hashlib
import json
from pathlib import Path

GRAPHS = ("redae_encoder", "redae_decoder", "text_encoder", "condition",
          "cache_refresh", "sampling_conditions", "flow_precomputed", "cache_append")
FILES = (*(name + ".onnx" for name in GRAPHS), "vocab.txt")
STREAM_GRAPHS = GRAPHS[:6] + ("modulations", "flow_step", "flow_commit")
STREAM_FILES = tuple(f"{name}.onnx" for name in STREAM_GRAPHS) + ("rotations.npy", "vocab.txt")
PRESETS = {
    "base8": dict(steps=8, branches=3, text_cfg=5.0, speech_cfg=2.0),
    "dmd4": dict(steps=4, branches=1, text_cfg=1.0, speech_cfg=0.0),
}
FORMAT = dict(schema_version=1, tokenizer="hanzi-v1", sample_rate=24000,
              hop_length=960, codec_alignment=3840, latent_dim=64,
              max_context_frames=768, max_tokens=640, first_chunk=8, later_chunk=32)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_bundle(directory, *, verify=False):
    path = Path(directory)
    config = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    preset = config.get("preset")
    if preset not in PRESETS:
        raise ValueError(f"Unknown model preset: {preset}")
    version=config.get("schema_version")
    if version not in (1,2):
        raise ValueError("Unknown bundle schema")
    files=STREAM_FILES if version==2 else FILES
    for name, value in {**FORMAT, **PRESETS[preset],"schema_version":version}.items():
        if config.get(name) != value:
            raise ValueError(f"Bundle manifest field {name} must be {value!r}")
    for name in files:
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    if sha256(path / "vocab.txt") != config.get("vocab_sha256"):
        raise ValueError("Vocabulary does not match the bundle manifest")
    if verify:
        checksums = json.loads((path / "checksums.json").read_text(encoding="utf-8"))
        for name in (*files, "manifest.json"):
            if sha256(path / name) != checksums.get(name):
                raise ValueError(f"Checksum mismatch: {name}")
    return config
