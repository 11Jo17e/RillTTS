"""FP32 fixed-step chunk-causal flow for RillTTS."""
import torch
import torch.nn.functional as F
from .streaming import CachedChunkFlow


class FastFlow(CachedChunkFlow):
    def prepare(self, total, steps):
        # A whole chunk is attended jointly. No future chunk enters the slice.
        m = self.model
        self.blocks = [b.latent_block for b in m.joint_blocks] + list(m.fused_blocks)
        self.njoint = len(m.joint_blocks)
        self.nt = self.conditions.text_f.shape[1]
        self.kv = []
        for i, b in enumerate(self.blocks):
            pair = self.attn_context.pop(b.attn)
            buf = []
            joint = i < self.njoint
            if joint:
                text = self.attn_context.pop(m.joint_blocks[i].text_block.attn)
            offset = self.nt if joint else 0
            for j, h in enumerate(pair):
                mem = h.new_empty((*h.shape[:2], total + offset, h.size(-1)))
                if joint:
                    mem[:, :, :offset].copy_(text[j])
                mem[:, :, offset : offset + self.prefix_len].copy_(h)
                buf.append(mem)
            self.kv.append((offset, *buf))
        dev = self.text_len.device
        self.text_ok = (
            torch.arange(self.nt, device=dev)[None, :] < self.text_len[:, None]
        )
        self.mask = F.pad(self.text_ok, (0, total), value=True)[:, None, None, :]
        g = m.global_cond_mlp(self.conditions.text_f_c).unsqueeze(1)
        batch = g.size(0)
        ts = (
            torch.arange(steps + 1, device=dev, dtype=g.dtype).expand(batch, -1) / steps
        )
        c = m.t_embed(ts) + g
        dur = m._duration_c(self.duration, batch, dev, g.dtype)
        if dur is not None:
            c = c + dur
        act = F.silu(c)
        self.mods = [
            b.adaLN_modulation[1](act).transpose(0, 1).contiguous().chunk(6, -1)
            for b in self.blocks
        ]
        self.last = m.final_layer.adaLN_modulation(g).chunk(2, -1)
        self.steps = steps
        self.rot = self._rotations(0, total, dev)
        for layer in self.convs:
            assert layer.groups == 1 and layer.stride == (1,) and layer.dilation == (1,)
        self.flat = {l: l.weight.flatten(1) for l in self.convs}

    def windows(self, l, x, save):
        n = l.total_padding
        h = self.conv_context[l]
        if h.size(1) < n:
            h = F.pad(h, (0, 0, n - h.size(1), 0))
        y = torch.cat((h, x), 1)
        if save:
            self.conv_context[l] = y[:, -n:].clone()
        return y.unfold(1, n + 1, 1).flatten(2)

    def conv(self, l, x, save):
        return F.linear(self.windows(l, x, save), self.flat[l], l.bias)

    def mlp(self, f, x, save):
        # w1 and w3 always have the same input and causal receptive field.
        w = self.windows(f.w1, x, save)
        h = F.silu(F.linear(w, self.flat[f.w1])) * F.linear(w, self.flat[f.w3])
        return self.conv(f.w2, h, save)

    def advance(self, current, step):
        save = step == self.steps
        start = self.prefix_len
        end = start + current.size(1)
        rot = self.rot[:, start:end]
        inp = self.model.audio_input_proj
        x = self.mlp(inp[2], inp[1](self.conv(inp[0], current, save)), save)
        for b, mods, (off, k, v) in zip(self.blocks, self.mods, self.kv):
            shift, scale, gate, fs, fc, fg = (m[step].unsqueeze(1) for m in mods)
            q, nk, nv = b.attn.pre_attention(b.norm1(x) * (1 + scale) + shift, rot)
            j = off + end
            k[:, :, off + start : j].copy_(nk)
            v[:, :, off + start : j].copy_(nv)
            att = F.scaled_dot_product_attention(
                q.contiguous(),
                k[:, :, :j],
                v[:, :, :j],
                attn_mask=self.mask[:, :, :, :j] if off else None,
            )
            x = x + self.conv(b.linear1, att.transpose(1, 2).reshape_as(x), save) * gate
            x = x + self.mlp(b.ffn, b.norm2(x) * (1 + fc) + fs, save) * fg
        last = self.model.final_layer
        shift, scale = self.last
        h = last.norm(x) * (1 + scale) + shift
        if save:
            self.windows(last.conv, h, True)
            self.prefix_len = end
        else:
            return self.conv(last.conv, h, False)
