"""Speech CFG from step zero for compact models."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from ..torch_model.text_encoder import TextEncoder, VOCAB_PATH
from .data import ShardBatchSampler, TranscriptDataset, collate_latents
from ..torch_model.dfot_audio import create_model
from .objective import (
    TASK_VERSION, drop_reference_prefix, make_speech_generator, make_task_generator,
    mixed_flow_batch, mixed_loss,
)

PARENT_TASK = {'version': TASK_VERSION, 'a_fraction': 0.5,
               'prefix_frames': [75, 125], 'long_prefix_frames': [126, 175],
                'long_reference_probability': 1 / 3, 'minimum_target_frames': 32,
               'boundary_prob': 0.15, 'loss_weight': [0.5, 0.5]}
TASK = {'version': 'tiny_f5_raw_transcript_masked_grn_long_ref_v2', 'start_step': 0,
        'parent_task': PARENT_TASK, 'reference_drop_prob': 0.3,
        'drop_scope': 'A clean prefix only', 'null_reference': 'zero normalized latent',
        'text_dropout': 'unchanged independent 0.2'}

def rng_state(device):
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
            'numpy': np.random.get_state(), 'python': random.getstate()}


def set_rng_state(state, device):
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def learning_rate(step, train):
    peak, warmup = train['lr'], train['lr_warmup_steps']
    if step <= warmup:
        return peak * step / max(warmup, 1)
    ratio = min(1.0, (step - warmup) / max(train['steps'] - warmup, 1))
    return train['min_lr'] + (peak - train['min_lr']) * 0.5 * (1 + math.cos(math.pi * ratio))


def manifest_id(path, stats_path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    for file in (Path(str(path) + '.meta.json'), Path(str(path) + '.offsets.bin'),
                 Path(str(path) + '.frames.bin'),
                 Path(stats_path)):
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()


def make_loader(data, config, rank, world, epoch, batch_index):
    train = config['training']
    worker_generator = torch.Generator()
    worker_generator.manual_seed(train['seed'] + rank + 1009 * epoch)
    sampler = ShardBatchSampler(data.shard_ids, rank, world, train['batch_size'],
                                train['seed'], epoch, batch_index,
                                frame_lengths=data.frame_lengths,
                                bucket_width=data.metadata['frame_bucket_width'],
                                text_tokens=config['model']['text_seq_len'],
                                min_batch_size=train['min_batch_size'],
                                frame_budget=train['frame_budget_per_gpu'])
    return iter(DataLoader(data, batch_sampler=sampler, collate_fn=collate_latents,
                           num_workers=train['num_workers'], pin_memory=True,
                           generator=worker_generator))


@torch.inference_mode()
def validate_tasks(model, encoder, path, config, device, latent_stats):
    """Fixed systematic coverage across the sorted validation manifest."""
    data = TranscriptDataset(path, latent_stats)
    indices = np.linspace(0, len(data) - 1, 256, dtype=np.int64).tolist()
    loader = DataLoader(Subset(data, indices), batch_size=8,
                        collate_fn=collate_latents, num_workers=2)
    model.eval()
    sums = {'original': 0.0, 'a': 0.0, 'a_no_ref': 0.0}
    counts = {'original': 0, 'a': 0, 'a_no_ref': 0}
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(2026)
        torch.cuda.manual_seed(2026)
        generator = make_task_generator(device, 2026, 0)
        speech_generator = make_speech_generator(device, 2026, 0)
        for batch in loader:
            text, text_len = encoder.encode(batch['captions'])
            duration = batch['duration'].to(device)
            for name, fraction in (('original', 0.0), ('a', 1.0)):
                zt, t, target, ids, original_mask, a_mask, _ = mixed_flow_batch(
                    batch, config, device, generator, fraction)
                prediction = model(zt, text, t, text_len, ids, duration=duration)
                mask = original_mask if name == 'original' else a_mask
                sums[name] += ((prediction.float() - target.float()).square()
                               * mask[..., None]).sum().item()
                counts[name] += int(mask.sum()) * target.shape[-1]
                if name == 'a':
                    drop_reference_prefix(zt, t, a_mask, speech_generator, 1.0)
                    no_ref_prediction = model(zt, text, t, text_len, ids, duration=duration)
                    sums['a_no_ref'] += ((no_ref_prediction.float() - target.float()).square()
                                         * a_mask[..., None]).sum().item()
                    counts['a_no_ref'] += int(a_mask.sum()) * target.shape[-1]
    model.train()
    return {'val_original_mse': sums['original'] / counts['original'],
            'val_clean_prefix_mse': sums['a'] / counts['a'],
            'val_no_ref_mse': sums['a_no_ref'] / counts['a_no_ref'],
            'val_items': len(indices), 'val_index_policy': 'linspace_256'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--train-manifest', type=Path, required=True)
    p.add_argument('--latent-stats', type=Path, required=True)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--val-manifest', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--max-steps', type=int, help='capacity check; saves no checkpoint')
    p.add_argument('--stop-step', type=int, default=10000000,
                   help='large upper bound; training can be stopped at a saved checkpoint')
    args = p.parse_args()
    rank, local_rank, world = (int(os.environ[key]) for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    cuda = args.device == 'cuda'
    if cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank) if cuda else torch.device('cpu')
    dist.init_process_group('nccl' if cuda else 'gloo')
    latent_stats = args.latent_stats
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train = config['training']
    if train.get('grad_accum_steps', 1) != 1:
        raise ValueError('direct large batches require grad_accum_steps=1')
    random.seed(train['seed'] + rank)
    np.random.seed(train['seed'] + rank)
    torch.manual_seed(train['seed'] + rank)
    if cuda:
        torch.cuda.manual_seed(train['seed'] + rank)
        torch.backends.cuda.matmul.allow_tf32 = True
    data = TranscriptDataset(args.train_manifest, latent_stats)
    if data.frame_lengths is None:
        raise ValueError('frame-length sidecar is required for length-bucketed training')
    batches_per_epoch = len(ShardBatchSampler(
        data.shard_ids, rank, world, train['batch_size'], train['seed'], 0,
        frame_lengths=data.frame_lengths,
        bucket_width=data.metadata['frame_bucket_width'],
        text_tokens=config['model']['text_seq_len'],
        min_batch_size=train['min_batch_size'],
        frame_budget=train['frame_budget_per_gpu']))
    if batches_per_epoch < 1:
        raise ValueError('manifest is smaller than one global batch')
    data_id = manifest_id(args.train_manifest, latent_stats)
    encoder = TextEncoder(width=config['model']['text_encoder_dim_for_gen'],
                          max_length=config['model']['text_seq_len']).to(device)
    device_ids = [local_rank] if cuda else None
    model = DDP(create_model(config).to(device), device_ids=device_ids)
    distributed_encoder = DDP(encoder, device_ids=device_ids) if world > 1 else encoder
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(encoder.parameters()), lr=train['lr'],
                                  weight_decay=train.get('weight_decay', 0.01), fused=cuda)
    task_generator = make_task_generator(device, train['seed'], rank)
    speech_generator = make_speech_generator(device, train['seed'], rank)
    ema = ({key: value.detach().clone() for key, value in model.module.state_dict().items()}
           if rank == 0 else None)
    ema_text = ({key: value.detach().clone() for key, value in encoder.state_dict().items()}
                if rank == 0 else None)
    vocab_id = hashlib.sha256(VOCAB_PATH.read_bytes()).hexdigest()
    step0, epoch, batch_index = 0, 0, 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        if checkpoint['manifest_id'] != data_id or checkpoint['config'] != config:
            raise ValueError('checkpoint manifest or configuration changed')
        if checkpoint.get('speech_cfg_task') != TASK:
            raise ValueError('Compact Speech CFG task configuration changed on resume')
        if checkpoint.get('vocab_sha256') != vocab_id:
            raise ValueError('text vocabulary changed')
        model.module.load_state_dict(checkpoint['model'])
        encoder.load_state_dict(checkpoint['text_encoder'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        step0, epoch, batch_index = (checkpoint[key] for key in ('step', 'epoch', 'batch_index'))
        set_rng_state(checkpoint['rng_states'][rank], device)
        task_generator.set_state(checkpoint['a_rng_states'][rank])
        speech_generator.set_state(checkpoint['speech_rng_states'][rank])
        if rank == 0:
            ema = {key: value.to(device) for key, value in checkpoint['ema'].items()}
            ema_text = {key: value.to(device) for key, value in checkpoint['ema_text'].items()}
        del checkpoint
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        output_lock = (args.output / '.train.lock').open('a')
        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dist.barrier()
    if rank == 0:
        print(json.dumps({'speech_cfg_task': TASK, 'items': len(data),
                          'max_global_batch': world * train['batch_size'],
                          'max_batch_per_gpu': train['batch_size'], 'grad_accum': 1,
                          'steps_per_epoch': batches_per_epoch, 'start_step': step0}), flush=True)
    stream = make_loader(data, config, rank, world, epoch, batch_index)
    stop = min(train['steps'], args.max_steps or args.stop_step)
    if stop <= step0:
        raise ValueError('stop step must exceed checkpoint step')
    for step in range(step0 + 1, stop + 1):
        started = time.monotonic()
        if batch_index == batches_per_epoch:
            epoch, batch_index = epoch + 1, 0
            stream = make_loader(data, config, rank, world, epoch, batch_index)
        batch = next(stream)
        batch_index += 1
        text, text_lens = distributed_encoder(batch['captions'])
        text, text_lens = text.clone(), text_lens.clone()
        drop = torch.rand(len(text), device=device) < train['null_condition_prob']
        text[drop] = 0
        text_lens[drop] = 1
        duration = batch['duration'].to(device, non_blocking=True).clone()
        duration[torch.rand(len(duration), device=device) < train['null_duration_prob']] = 0
        zt, t, target, ids, original_mask, a_mask, task_stats = mixed_flow_batch(
            batch, config, device, task_generator, PARENT_TASK['a_fraction'],
            long_reference_probability=PARENT_TASK['long_reference_probability'])
        speech_stats = drop_reference_prefix(
            zt, t, a_mask, speech_generator, TASK['reference_drop_prob'])
        optimizer.zero_grad(set_to_none=True)
        with (torch.autocast(device.type, dtype=torch.bfloat16) if train['precision'] == 'bf16'
              else nullcontext()):
            prediction = model(zt, text, t, text_lens, ids, duration=duration)
            loss, task_losses = mixed_loss(prediction, target, original_mask, a_mask)
        if not torch.isfinite(loss):
            raise RuntimeError(f'nonfinite loss at step {step}, rank {rank}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(encoder.parameters()), train.get('grad_clip', 1.0))
        if not torch.isfinite(norm):
            raise RuntimeError(f'nonfinite gradient at step {step}, rank {rank}')
        lr = learning_rate(step, train)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.step()
        if rank == 0:
            with torch.no_grad():
                for key, value in model.module.state_dict().items():
                    if value.is_floating_point():
                        ema[key].lerp_(value, 1 - train['ema_beta'])
                    else:
                        ema[key].copy_(value)
            with torch.no_grad():
                for key, value in encoder.state_dict().items():
                    if value.is_floating_point():
                        ema_text[key].lerp_(value, 1 - train['ema_beta'])
                    else:
                        ema_text[key].copy_(value)
            if step % train['log_every'] == 0 or args.max_steps:
                print(json.dumps({'step': step, 'batch_per_gpu': len(batch['captions']),
                                  'max_frames': int(batch['lengths'].max()),
                                  'padded_frames_per_gpu': len(batch['captions']) * int(batch['lengths'].max()),
                                  'loss_rank0': loss.item(), 'task_losses': task_losses,
                                  'task_stats': task_stats, 'speech_stats': speech_stats,
                                  'grad_norm': norm.item(),
                                  'lr': lr, 'seconds_per_step': round(time.monotonic() - started, 3),
                                  'epoch': epoch, 'peak_reserved_gb': round(torch.cuda.max_memory_reserved()/2**30, 3) if cuda else 0}), flush=True)
        should_save = step in (1000, 5000, 10000) or step % train['save_every'] == 0 or step == stop
        if not args.max_steps and should_save:
            states = [None] * world
            dist.all_gather_object(states, rng_state(device))
            a_states = [None] * world
            dist.all_gather_object(a_states, task_generator.get_state())
            speech_states = [None] * world
            dist.all_gather_object(speech_states, speech_generator.get_state())
            if rank == 0:
                checkpoint = {'model': model.module.state_dict(), 'ema': ema,
                              'text_encoder': encoder.state_dict(), 'ema_text': ema_text,
                              'vocab_sha256': vocab_id,
                              'optimizer': optimizer.state_dict(), 'config': config,
                              'manifest_id': data_id, 'step': step, 'epoch': epoch,
                              'batch_index': batch_index, 'rng_states': states,
                              'a_rng_states': a_states,
                              'speech_rng_states': speech_states,
                              'speech_cfg_task': TASK}
                target_path = args.output / f'step_{step:06d}.pt'
                temporary = Path(str(target_path) + '.tmp')
                with temporary.open('wb') as checkpoint_stream:
                    torch.save(checkpoint, checkpoint_stream)
                    checkpoint_stream.flush()
                    os.fsync(checkpoint_stream.fileno())
                if temporary.stat().st_size == 0:
                    raise OSError(f'empty checkpoint: {temporary}')
                os.replace(temporary, target_path)
                link = args.output / 'last.pt'
                next_link = args.output / 'last.pt.tmp'
                next_link.unlink(missing_ok=True)
                next_link.symlink_to(target_path.name)
                os.replace(next_link, link)
                print(json.dumps({'step': step, 'checkpoint': str(target_path)}), flush=True)
                if args.val_manifest:
                    print(json.dumps({'step': step, **validate_tasks(
                        model.module, encoder, args.val_manifest, config, device, latent_stats)}), flush=True)
            dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        output_lock.close()


if __name__ == '__main__':
    main()
