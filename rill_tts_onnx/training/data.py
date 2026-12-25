"""RedAE latent dataset, normalization and length-bucketed sampling."""
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

SAMPLE_RATE, HOP, DIM = 24000, 960, 64


def load_stats(path, codec_id):
    stats = json.loads(Path(path).read_text(encoding="utf-8"))
    if stats["codec_id"] != codec_id:
        raise ValueError("Latents and statistics use different codec identities")
    mean, std = torch.tensor(stats["mean"], dtype=torch.float32), torch.tensor(stats["std"], dtype=torch.float32)
    if mean.shape != (DIM,) or std.shape != (DIM,):
        raise ValueError("Expected 64 per-channel means and standard deviations")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 1e-6).any():
        raise ValueError("Invalid or degenerate latent statistics")
    return stats, mean, std


def plain_transcript(caption):
    for prefix, suffix in (('A person says, "', '"'), ('一人说：“', '”')):
        if caption.startswith(prefix) and caption.endswith(suffix):
            return caption[len(prefix):-len(suffix)].strip()
    return caption.strip()


def sidecar(manifest, suffix):
    return Path(str(manifest) + suffix)


def build_offsets(manifest):
    offsets = []
    position = 0
    with Path(manifest).open('rb') as stream:
        for line in stream:
            if line.strip():
                offsets.append(position)
            position += len(line)
    target = sidecar(manifest, '.offsets.npy')
    with Path(str(target) + '.tmp').open('wb') as output:
        np.save(output, np.asarray(offsets, dtype=np.uint64))
    Path(str(target) + '.tmp').replace(target)
    return target


class TranscriptDataset(Dataset):
    def __init__(self, manifest, stats_path, max_open_shards=16):
        self.manifest = Path(manifest).resolve()
        metadata_path = sidecar(self.manifest, '.meta.json')
        self.metadata = json.loads(metadata_path.read_text())
        stats_obj, mean, std = load_stats(stats_path, self.metadata['codec_id'])
        if self.metadata.get('latent_format') != 'raw_fireredaudio_float16':
            raise ValueError('manifest does not declare raw FireRedAudio float16 latents')
        if self.metadata.get('sample_rate') != SAMPLE_RATE or self.metadata.get('hop_length') != HOP:
            raise ValueError('latent sample rate or hop length mismatch')
        self.mean = mean.numpy()
        self.std = std.numpy()
        self.stats_path = str(Path(stats_path).resolve())
        offsets_bin = sidecar(self.manifest, '.offsets.bin')
        if offsets_bin.is_file():
            self.offsets = np.memmap(offsets_bin, dtype=np.uint64, mode='r')
        else:
            offsets_path = sidecar(self.manifest, '.offsets.npy')
            if not offsets_path.is_file():
                offsets_path = build_offsets(self.manifest)
            self.offsets = np.load(offsets_path, mmap_mode='r')
        shard_ids_bin = sidecar(self.manifest, '.shards.bin')
        shard_ids_path = sidecar(self.manifest, '.shards.npy')
        self.shard_ids = (np.memmap(shard_ids_bin, dtype=np.uint16, mode='r') if shard_ids_bin.is_file()
                          else np.load(shard_ids_path, mmap_mode='r') if shard_ids_path.is_file()
                          else np.zeros(len(self.offsets), dtype=np.uint16))
        frame_ids_bin = sidecar(self.manifest, '.frames.bin')
        self.frame_lengths = (np.memmap(frame_ids_bin, dtype=np.uint16, mode='r')
                              if frame_ids_bin.is_file() else None)
        if len(self.shard_ids) != len(self.offsets) or len(self.offsets) == 0:
            raise ValueError('manifest offsets and shard ids have inconsistent lengths')
        if self.frame_lengths is not None and len(self.frame_lengths) != len(self.offsets):
            raise ValueError('manifest frame lengths have an inconsistent length')
        self.max_open_shards = max_open_shards
        self._stream = None
        self._shards = OrderedDict()

    def __len__(self):
        return len(self.offsets)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_stream'] = None
        state['_shards'] = OrderedDict()
        return state

    def _array(self, path):
        path = str(path)
        if path in self._shards:
            self._shards.move_to_end(path)
            return self._shards[path]
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.ndim != 2 or array.shape[1] != DIM or array.dtype != np.float16:
            raise ValueError(f'invalid RedAE latent shard: {path}')
        self._shards[path] = array
        if len(self._shards) > self.max_open_shards:
            _, old = self._shards.popitem(last=False)
            old._mmap.close()
        return array

    def __getitem__(self, index):
        if self._stream is None:
            self._stream = self.manifest.open('rb')
        self._stream.seek(int(self.offsets[index]))
        item = json.loads(self._stream.readline())
        frames = int(item['latent_frames'])
        if self.frame_lengths is not None and frames != int(self.frame_lengths[index]):
            raise ValueError('manifest frame-length sidecar disagrees with row')
        offset = int(item['latent_offset'])
        if frames < 1 or offset < 0:
            raise ValueError('invalid latent offset or frame count')
        array = self._array(self.manifest.parent / item['latent_shard'])
        if offset + frames > len(array):
            raise ValueError(f'latent slice outside shard: {item["latent_shard"]}')
        raw = np.asarray(array[offset:offset + frames], dtype=np.float32)
        latent = np.ascontiguousarray((raw - self.mean) / self.std)
        samples = int(item['latent_audio_samples'])
        if not 0 < samples <= frames * HOP or frames != (samples + HOP - 1) // HOP:
            raise ValueError('latent frame count does not match audio sample count')
        return {'latent': torch.from_numpy(latent), 'caption': plain_transcript(item['caption']),
                'duration': samples / SAMPLE_RATE}


def collate_latents(items):
    lengths = torch.tensor([len(item['latent']) for item in items], dtype=torch.long)
    latent = torch.zeros(len(items), int(lengths.max()), DIM)
    for index, item in enumerate(items):
        latent[index, :lengths[index]] = item['latent']
    return {'latent': latent, 'lengths': lengths,
            'duration': torch.tensor([item['duration'] for item in items]),
            'captions': [item['caption'] for item in items]}


class ShardBatchSampler(Sampler):
    """Batch by frame length, carrying each shard's remainder into the same bucket."""
    def __init__(self, shard_ids, rank, world_size, batch_size, seed, epoch, start_batch=0,
                 frame_lengths=None, bucket_width=25, text_tokens=128,
                 min_batch_size=16, reference_frames=250,
                 frame_budget=32000):
        ids = np.asarray(shard_ids)
        if np.any(ids[1:] < ids[:-1]):
            raise ValueError('manifest must be sorted by latent shard id')
        frames = np.asarray(frame_lengths) if frame_lengths is not None else None
        if frames is not None and len(frames) != len(ids):
            raise ValueError('shard ids and frame lengths differ in size')
        boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        if frames is not None:
            buckets = (frames.astype(np.uint32) - 1) // bucket_width
            boundaries = np.union1d(boundaries, np.flatnonzero(buckets[1:] != buckets[:-1]) + 1)
        boundaries = np.concatenate(([0], boundaries, [len(ids)]))
        self.groups = []
        bucket_totals = {}
        bucket_batches = {}
        for first, last in zip(boundaries[:-1], boundaries[1:]):
            local_batch = batch_size
            bucket_id = int(buckets[first]) if frames is not None else 0
            if frames is not None:
                longest = (bucket_id + 1) * bucket_width
                by_frames = frame_budget // max(longest, 1)
                by_attention = int(batch_size * ((reference_frames + text_tokens) /
                                                 (longest + text_tokens)) ** 2)
                budget = min(batch_size, by_frames, by_attention)
                local_batch = max(min_batch_size, (budget // 8) * 8)
            self.groups.append((first, last, local_batch, bucket_id))
            bucket_totals[bucket_id] = bucket_totals.get(bucket_id, 0) + last - first
            bucket_batches[bucket_id] = local_batch
        self.rank, self.world_size = rank, world_size
        self.batch_size, self.start_batch = batch_size, start_batch
        self.seed, self.epoch = seed, epoch
        self.count = sum(total // (world_size * bucket_batches[bucket_id])
                         for bucket_id, total in bucket_totals.items())

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        emitted = 0
        pending = {}
        for group in rng.permutation(len(self.groups)):
            first, last, local_batch, bucket_id = self.groups[group]
            batch_width = self.world_size * local_batch
            order = rng.permutation(np.arange(first, last))
            if bucket_id in pending:
                order = np.concatenate((pending.pop(bucket_id), order))
            usable = (len(order) // batch_width) * batch_width
            for start in range(0, usable, batch_width):
                if emitted >= self.start_batch:
                    block = order[start:start + batch_width]
                    yield block[self.rank::self.world_size].tolist()
                emitted += 1
            if usable < len(order):
                pending[bucket_id] = order[usable:]

    def __len__(self):
        return self.count - self.start_batch
