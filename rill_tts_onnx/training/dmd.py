"""Conditional distribution matching distillation for the four-step student."""
import argparse
import json
import os
from pathlib import Path

import torch

from ..torch_model.dfot_audio import create_model
from .distill_data import (
    add_common_arguments, batch_context, teacher_and_encoder, teacher_step, training_batches,
)


def rollout(model, z, mask, text, lens, ids, duration, backprop_steps=4):
    active = mask.unsqueeze(-1)
    track_grad = torch.is_grad_enabled()
    for k in range(4):
        with torch.set_grad_enabled(track_grad and k >= 4 - backprop_steps):
            flow = model(z, text, torch.where(mask, k / 4, 1.), lens, ids, duration=duration)
            z = z + flow.masked_fill(~active, 0) / 4
    return z


@torch.no_grad()
def generate_history(student, z, ref, mask, text, lens, ids, duration, step):
    probability = min(0.5, step / 1000)
    blocks = 1 if step <= 250 else 2 if step <= 500 else 3
    current_id = ids.masked_fill(~mask, 0).amax(1, keepdim=True)
    selected = torch.rand((z.shape[0], 1), device=z.device) < probability
    for offset in range(blocks, 0, -1):
        previous = selected & (ids == current_id - offset) & ~ref
        if previous.any():
            with_noise = torch.where(previous.unsqueeze(-1), torch.randn_like(z), z)
            z = rollout(student, with_noise, previous, text, lens, ids, duration)
    return z


def sampled_noisy(z, mask, clean):
    t = torch.rand((z.shape[0], 1), device=z.device) * .90 + .05
    t3 = t.unsqueeze(-1)
    noise = torch.randn_like(clean)
    noised = torch.where(mask.unsqueeze(-1), (1 - t3) * noise + t3 * clean, z)
    return noised, torch.where(mask, t, 1.), t3, clean - noise


def load_model(config, state, trainable, device):
    model = create_model(config).to(device)
    model.load_state_dict(state)
    return model.train(trainable).requires_grad_(trainable)


def save(output, student, ema, fake, optim, fake_optim, base, step, backprop_steps, fake_updates):
    path = output / f'dmd_{step:06d}.pt'
    tmp = path.with_suffix('.pt.tmp')
    torch.save({'model': student.state_dict(), 'ema': ema, 'ema_text': base['ema_text'],
                'vocab_sha256': base['vocab_sha256'], 'config': base['config'],
                'fake_score': fake.state_dict(), 'optimizer': optim.state_dict(),
                'fake_optimizer': fake_optim.state_dict(), 'step': step, 'backprop_steps': backprop_steps,
                'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state() if next(student.parameters()).is_cuda else None,
                'fake_updates_per_step': fake_updates,
                'distillation': 'conditional_dmd_800k_4step_fc8_no_cfg'}, tmp)
    os.replace(tmp, path)



def batch_parts(mask, lengths, cap, budget):
    ends = (mask * torch.arange(1, mask.shape[1] + 1, device=mask.device)).amax(1).tolist()
    text_lengths = lengths.tolist()
    order = list(range(len(ends)))
    if budget is not None:
        order.sort(key=lambda index: ends[index] + text_lengths[index], reverse=True)
    group = []
    max_audio = max_text = 0
    for index in order:
        audio = max(max_audio, ends[index])
        text = max(max_text, text_lengths[index])
        padded = ((audio + text + 127) // 128) * 128
        exceeds_budget = budget is not None and (len(group) + 1) * padded ** 2 > budget
        if group and (len(group) == cap or exceeds_budget):
            yield group, max_audio, max_text
            group = []
            audio, text = ends[index], text_lengths[index]
        group.append(index)
        max_audio, max_text = audio, text
    if group:
        yield group, max_audio, max_text


def main():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--fake-updates', type=int, default=5)
    parser.add_argument('--warm', required=True, type=Path)
    parser.add_argument('--student-lr', default=2e-6, type=float)
    parser.add_argument("--fake-lr", default=1e-5, type=float)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--microbatch', type=int)
    parser.add_argument('--attention-budget', type=int)
    parser.add_argument('--backprop-steps', type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    if args.fake_updates < 1:
        parser.error('--fake-updates must be positive')
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    microbatch = args.batch_size if args.microbatch is None else args.microbatch
    if not 1 <= microbatch <= args.batch_size:
        parser.error('--microbatch must be between 1 and batch size')
    if args.attention_budget is not None and args.attention_budget < 1:
        parser.error('--attention-budget must be positive')
    if not (args.student_lr > 0 and args.fake_lr > 0):
        parser.error('Student and fake learning rates must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(3214)
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    base, teacher, encoder = teacher_and_encoder(args.teacher, device)
    warm = torch.load(args.warm, map_location='cpu', weights_only=False, mmap=True)
    config = base['config']
    if warm['distillation'] not in (
            'trajectory_25to4_fc8_no_cfg', 'trajectory_25to4_fc8_rollout_no_cfg') or Path(warm['teacher']).resolve() != args.teacher.resolve():
        raise ValueError('Expected hot-start checkpoint derived from the supplied teacher')
    if config != warm['config']:
        raise ValueError('Teacher and student configuration differs')
    student = load_model(config, warm['ema'], True, device)
    fake = load_model(config, base['ema'], True, device)
    mc = config['model']
    optim = torch.optim.AdamW(student.parameters(), lr=args.student_lr, fused=cuda)
    fake_optim = torch.optim.AdamW(fake.parameters(), lr=args.fake_lr, fused=cuda)
    ema = {name: p.detach().clone() for name, p in student.state_dict().items()}
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False, mmap=True)
        if state['config'] != config or state['distillation'] != 'conditional_dmd_800k_4step_fc8_no_cfg':
            raise ValueError('Incompatible DMD checkpoint')
        if state.get('backprop_steps', 4) != args.backprop_steps:
            raise ValueError('Resume backprop length differs')
        if state.get('fake_updates_per_step', 5) != args.fake_updates:
            raise ValueError('Resume fake updates per student step differs')
        student.load_state_dict(state['model'])
        fake.load_state_dict(state['fake_score'])
        optim.load_state_dict(state['optimizer'])
        fake_optim.load_state_dict(state['fake_optimizer'])
        for group in optim.param_groups:
            group['lr'] = args.student_lr
        for group in fake_optim.param_groups:
            group['lr'] = args.fake_lr
        ema = {name: value.to(device) for name, value in state['ema'].items()}
        start = state['step']
        if 'cpu_rng' in state and 'cuda_rng' in state:
            torch.set_rng_state(state['cpu_rng'])
            if cuda and state['cuda_rng'] is not None:
                torch.cuda.set_rng_state(state['cuda_rng'])
        else:
            torch.manual_seed(3214 + start)
        del state
    if args.steps <= start:
        parser.error('--steps must exceed the loaded checkpoint step')
    loader = training_batches(args, mc, device, seed=3214, start=args.fake_updates * start, fixed_batch=True)
    print(json.dumps({'teacher': str(args.teacher), 'warm': str(args.warm),
                      'fake_per_student': args.fake_updates, 'backprop_steps': args.backprop_steps, 'steps': args.steps, 'batch_size': args.batch_size, 'student_lr': args.student_lr, 'start': start, 'microbatch': microbatch,
                      'start_batch': args.fake_updates * start, 'attention_budget': args.attention_budget}), flush=True)
    for step in range(start + 1, args.steps + 1):
        for _ in range(args.fake_updates):
            batch = next(loader)
            context = batch_context(batch, mc['chunk_size'], device)
            target_frames = int(context[2].sum())
            fake_optim.zero_grad(set_to_none=True)
            fake_loss = 0.
            inputs = []
            with torch.no_grad():
                features, lengths = encoder.encode(batch['captions'])
            parts = batch_parts(context[2], lengths, microbatch, args.attention_budget)
            for indices, audio_width, text_width in parts:
                part = torch.tensor(indices, device=device)
                z, ref, mask, ids = (tensor[part, :audio_width] for tensor in context[:4])
                duration = context[4][part]
                text, lens = features[part, :text_width], lengths[part]
                weight = int(mask.sum()) / target_frames
                with torch.no_grad():
                    z = generate_history(student, z, ref, mask, text, lens, ids, duration, step)
                    clean = rollout(student, z, mask, text, lens, ids, duration)
                    noisy, times, _, target = sampled_noisy(z, mask, clean)
                inputs.append((z, ref, mask, ids, duration, text, lens, weight))
                prediction = fake(noisy, text, times, lens, ids, duration=duration)
                chunk_loss = (prediction[mask] - target[mask]).square().mean() * weight
                chunk_loss.backward()
                fake_loss += chunk_loss.detach()
            torch.nn.utils.clip_grad_norm_(fake.parameters(), 1.0, error_if_nonfinite=True)
            fake_optim.step()

        optim.zero_grad(set_to_none=True)
        loss = 0.
        for z, ref, mask, ids, duration, text, lens, weight in inputs:
            clean = rollout(student, z, mask, text, lens, ids, duration, args.backprop_steps)
            with torch.no_grad():
                noisy, times, t, _ = sampled_noisy(z, mask, clean.detach())
                fake_flow = fake(noisy, text, times, lens, ids, duration=duration)
                text3 = torch.cat((text, torch.zeros_like(text), text))
                lens3 = torch.cat((lens, torch.ones_like(lens), lens))
                teacher_flow = teacher_step(teacher, noisy, text3, lens3, times,
                                              ids, duration, ref, mask)
                teacher_clean = noisy + (1 - t) * teacher_flow
                fake_clean = noisy + (1 - t) * fake_flow
                active = mask.unsqueeze(-1)
                denom = ((clean.detach() - teacher_clean).abs().masked_fill(~active, 0)
                         .mean(-1).sum(1) / mask.sum(1)).clamp_min(1e-4)
                grad = (fake_clean - teacher_clean) / denom[:, None, None]
                surrogate_target = clean.detach() - grad
            chunk_loss = .5 * (clean[mask] - surrogate_target[mask]).square().mean() * weight
            chunk_loss.backward()
            loss += chunk_loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            for name, value in student.state_dict().items():
                if value.is_floating_point():
                    ema[name].lerp_(value, .01)
                else:
                    ema[name].copy_(value)
        if step == start + 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps({'step': step, 'fake_updates': args.fake_updates * step,
                              'fake_loss': fake_loss.item(), 'dmd_loss': loss.item(),
                              'grad_norm': norm.item(), 'batch': context[0].shape[0], 'microbatches': [x[0].shape[0] for x in inputs],
                              'target_frames': target_frames,
                              'peak_gib': round(torch.cuda.max_memory_reserved()/2**30, 2) if cuda else 0}),
                  flush=True)
        if step in (10, 100, 250, 500, 1000, 2000) or step == args.steps:
            save(args.output, student, ema, fake, optim, fake_optim, base, step, args.backprop_steps, args.fake_updates)


if __name__ == '__main__':
    main()
