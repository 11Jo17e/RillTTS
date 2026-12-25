"""Encode audio or build indices for existing raw RedAE latent shards."""
import argparse
import fcntl
import json
import struct
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..bundle import sha256
from ..redae import RedAE, read_mono
from .data import DIM, HOP, SAMPLE_RATE, load_stats

INDEX_SUFFIXES = (".offsets.bin", ".shards.bin", ".frames.bin")
META_SUFFIX = ".meta.json"


def prepare(manifest, stats_path, bucket_width, max_frames):
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    codec_id = stats["codec_id"]
    load_stats(stats_path, codec_id)
    with manifest.open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outputs = [manifest.with_name(manifest.name + suffix) for suffix in (*INDEX_SUFFIXES, META_SUFFIX)]
        if any(path.exists() for path in outputs):
            raise FileExistsError("Manifest already has training sidecars")
        current = None
        seen = set()
        row_count = 0
        with TemporaryDirectory(prefix=".latent-index-", dir=manifest.parent) as tmp:
            paths = [Path(tmp) / path.name for path in outputs]
            with ExitStack() as stack:
                offsets, shards, frames = [stack.enter_context(path.open("wb")) for path in paths[:3]]
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    shard = (manifest.parent / row["latent_shard"]).resolve(strict=True)
                    if shard != current:
                        if shard in seen or len(seen) >= 65536:
                            raise ValueError("Keep each latent shard contiguous and use at most 65,536 shards")
                        current, shard_id = shard, len(seen)
                        seen.add(shard)
                        array = np.load(shard, mmap_mode="r", allow_pickle=False)
                        if array.ndim != 2 or array.shape[1] != DIM or array.dtype != np.float16:
                            raise ValueError(f"Expected a [frames, {DIM}] float16 shard: {shard}")
                        shard_length = len(array)
                        del array
                    count = int(row["latent_frames"])
                    start = int(row["latent_offset"])
                    samples = int(row["latent_audio_samples"])
                    if not (2 <= count <= max_frames and start >= 0 and start + count <= shard_length):
                        raise ValueError(f"Invalid latent slice on row {row_count + 1}")
                    if samples <= 0 or (samples + HOP - 1) // HOP != count:
                        raise ValueError(f"Frame count disagrees with sample count on row {row_count + 1}")
                    if not isinstance(row["caption"], str) or not row["caption"].strip():
                        raise ValueError(f"Expected a nonempty transcript on row {row_count + 1}")
                    offsets.write(struct.pack("<Q", offset))
                    shards.write(struct.pack("<H", shard_id))
                    frames.write(struct.pack("<H", count))
                    row_count += 1
            if not row_count:
                raise ValueError("Manifest is empty")
            metadata = dict(codec_id=codec_id, latent_format="raw_fireredaudio_float16",
                            sample_rate=SAMPLE_RATE, hop_length=HOP, frame_bucket_width=bucket_width)
            paths[-1].write_text(json.dumps(metadata, indent=2) + "\n")
            for source, target in zip(paths, outputs):
                source.rename(target)
    print(f"Indexed {row_count} utterances across {len(seen)} shards")


def encode_dataset(args):
    stats = json.loads(args.latent_stats.read_text(encoding="utf-8"))
    _, mean, std = load_stats(args.latent_stats, stats["codec_id"])
    mean, std = mean.numpy(), std.numpy()
    encoder_hash = stats.get("onnx_encoder_sha256")
    if encoder_hash and sha256(args.codec_dir / "redae_encoder.onnx") != encoder_hash:
        raise ValueError("The RedAE encoder does not match the normalization statistics")
    codec = RedAE(args.codec_dir, threads=args.threads, decoder=False)
    input_manifest = args.manifest.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".encode-data-", dir=output.parent) as temp:
        staging = Path(temp) / "data"
        staging.mkdir()
        manifest = staging / "train.jsonl"
        shard = np.empty((args.shard_frames, DIM), dtype=np.float16)
        shard_id = offset = count = 0
        with input_manifest.open(encoding="utf-8") as source, manifest.open("w", encoding="utf-8") as target:
            for index, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                transcript = row["text"].strip()
                if not transcript:
                    raise ValueError(f"Empty transcript on line {index}")
                path = input_manifest.parent / row["audio"]
                wave = read_mono(path)
                frames = (len(wave) + HOP - 1) // HOP
                if not 2 <= frames <= args.max_frames:
                    raise ValueError(f"{path}: expected 2 to {args.max_frames} latent frames, got {frames}")
                if offset + frames > args.shard_frames:
                    np.save(staging / f"latents_{shard_id:05d}.npy", shard[:offset])
                    shard_id += 1
                    offset = 0
                normalized = codec.encode(wave)[0]
                shard[offset:offset + frames] = (normalized * std + mean).astype(np.float16)
                if not np.isfinite(shard[offset:offset + frames]).all():
                    raise ValueError(f"{path}: raw latent outside float16 range")
                record = dict(latent_shard=f"latents_{shard_id:05d}.npy", latent_offset=offset,
                              latent_frames=frames, latent_audio_samples=len(wave), caption=transcript)
                if "utt" in row:
                    record["utt"] = row["utt"]
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
                offset += frames
                count += 1
                if count % 100 == 0:
                    print(f"Encoded {count} utterances", flush=True)
        if offset:
            np.save(staging / f"latents_{shard_id:05d}.npy", shard[:offset])
        prepare(manifest, args.latent_stats, args.bucket_width, args.max_frames)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        staging.rename(output)
    print(output / "train.jsonl")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    encode = subcommands.add_parser("encode", help="Create latent shards from a waveform manifest")
    index = subcommands.add_parser("index", help="Index an existing latent manifest")
    for command in (encode, index):
        command.add_argument("--manifest", required=True, type=Path)
        command.add_argument("--latent-stats", required=True, type=Path)
        command.add_argument("--max-frames", type=int, default=768)
        command.add_argument("--bucket-width", type=int, default=25)
    encode.add_argument("--codec-dir", required=True, type=Path)
    encode.add_argument("--output", required=True, type=Path)
    encode.add_argument("--threads", type=int, default=4)
    encode.add_argument("--shard-frames", type=int, default=65536)
    args = parser.parse_args(argv)
    max_frames = min(getattr(args, "shard_frames", 65535), 65535)
    if args.bucket_width < 1 or not 2 <= args.max_frames <= max_frames:
        parser.error(f"Expected a positive bucket width and max frames in [2, {max_frames}]")
    if args.action == "encode":
        encode_dataset(args)
    else:
        prepare(args.manifest, args.latent_stats, args.bucket_width, args.max_frames)


def index_main():
    main(["index", *sys.argv[1:]])


def encode_main():
    main(["encode", *sys.argv[1:]])


if __name__ == "__main__":
    main()
