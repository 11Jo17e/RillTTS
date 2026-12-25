# Training data

The trainers consume precomputed raw RedAE latents, their transcripts, and matching per-channel normalization statistics. Both the base and DMD recipes use the same data format. The audio corpus and pretrained RedAE graphs are supplied separately.

## Start from waveform files

Use a UTF-8 JSONL manifest with one waveform and transcript per line. Paths may be absolute or relative to the manifest. An optional utterance ID is carried over into the latent manifest. See [example rows](../examples/audio_manifest.jsonl).

```bash
python -m pip install '.[training]'
python prepare_data.py encode --manifest ./audio/train.jsonl \
  --codec-dir ./models/hanzi-base8 \
  --latent-stats configs/redae_latent_stats.json \
  --output ./data/train
```

The command reads each clip as mono at 24 kHz, runs the exported RedAE encoder and writes raw FP16 latent shards. The graph emits normalized latents, so the command uses the supplied means and standard deviations to recover the raw values before saving. The bundled statistics are for the RedAE graphs used by both Rill TTS presets. The command checks the encoder hash against those statistics. Use matching statistics when supplying your own encoder.

Run the command again on a separate manifest if you want a validation split. Both splits use the same normalization statistics. The default limit is 768 latent frames per clip at 25 Hz. Supply clips within the expected frame budget before encoding.

## Start from precomputed shards

Each shard is a NumPy `.npy` array with shape `[total_frames, 64]` and dtype `float16`. A manifest row identifies one contiguous slice:

```json
{"latent_shard":"latents_00000.npy","latent_offset":0,"latent_frames":100,"latent_audio_samples":96000,"caption":"你好，欢迎使用语音合成。"}
```

Keep rows for each shard contiguous in the manifest. Offsets and lengths are in latent frames. `latent_audio_samples` is the unpadded audio length at 24 kHz. Each latent frame represents 960 samples. The caption is the transcript. The Hanzi frontend applies its training normalization.

```bash
python prepare_data.py index --manifest ./data/train/train.jsonl \
  --latent-stats configs/redae_latent_stats.json
```

The indexer checks shard locations, shapes and sample counts and emits the sidecars used by training. The folder can be copied if the shard paths are relative. It contains the JSONL manifest, `.npy` shards, and the following files:

| Sidecar | Purpose |
| --- | --- |
| `train.jsonl.meta.json` | Codec identity, layout and frame-bucket width |
| `train.jsonl.offsets.bin` | Little-endian uint64 byte offsets into the JSONL |
| `train.jsonl.shards.bin` | Little-endian uint16 shard IDs |
| `train.jsonl.frames.bin` | Little-endian uint16 latent lengths |

Pass the manifest and the same stats file to both [training commands](training.md).
