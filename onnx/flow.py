"""Dynamic convolution windows and fused interleaved RoPE for ONNX Runtime."""
import torch
from torch import nn
import torch.nn.functional as F
from rill_tts_onnx.torch_model.rotary_embeddings import apply_rope

class Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rot):
        return apply_rope(x,rot)

    @staticmethod
    def symbolic(g,x,rot):
        def const(val):
            return g.op("Constant",value_t=torch.tensor(val,dtype=torch.long))
        table=g.op("Reshape",rot,const([-1,16,4]))
        cos=g.op("Gather",table,const(0),axis_i=2)
        sin=g.op("Gather",table,const(2),axis_i=2)
        # The table has already been sliced to this chunk's absolute positions.
        return g.op("com.microsoft::RotaryEmbedding",x,const([0]),cos,sin,
                    num_heads_i=12,interleaved_i=1,rotary_embedding_dim_i=32).setType(x.type())

class _Base(nn.Module):
    def __init__(self, ff):
        super().__init__()
        self.ff = ff
        self.model = ff.model
        self.blocks = list(ff.blocks)
        self.njoint = int(ff.njoint)
        self.convs = list(ff.convs)
        self.cidx = {id(c): i for i, c in enumerate(self.convs)}
        self.flat = [c.weight.detach().flatten(1) for c in self.convs]
        self.bias = [None if c.bias is None else c.bias.detach() for c in self.convs]

    def _parse(self, args):
        it = iter(args)
        x = next(it); rot = next(it); mask = next(it)
        nb = len(self.blocks)
        mods = [[next(it) for _ in range(6)] for _ in range(nb)]
        kv = [(next(it), next(it)) for _ in range(nb)]
        ctx = [next(it) for _ in range(len(self.convs))]
        lshift = next(it); lscale = next(it)
        return x, rot, mask, mods, kv, ctx, lshift, lscale

    def _forward_core(self, x, rot, mask, mods, kv, ctx, lshift, lscale, want_save):
        saved = {}

        def win(ci, xx):
            n = self.convs[ci].total_padding
            y = torch.cat((ctx[ci], xx), 1)
            if want_save:
                saved[ci] = y[:, -n:] if n else y[:, :0]
            if n == 0:
                return y
            length = xx.shape[1]
            parts = [y[:, j:j + length] for j in range(n + 1)]
            return torch.stack(parts, dim=-1).flatten(2)

        def conv(ci, xx):
            return F.linear(win(ci, xx), self.flat[ci], self.bias[ci])

        def mlp(f, xx):
            w = win(self.cidx[id(f.w1)], xx)
            h = F.silu(F.linear(w, self.flat[self.cidx[id(f.w1)]])) * \
                F.linear(w, self.flat[self.cidx[id(f.w3)]])
            return conv(self.cidx[id(f.w2)], h)

        inp = self.model.audio_input_proj
        x = conv(self.cidx[id(inp[0])], x)
        x = inp[1](x)
        x = mlp(inp[2], x)
        nk_list = []
        nv_list = []
        for bi, b in enumerate(self.blocks):
            shift, scale, gate, fs, fc, fg = mods[bi]
            q, nk, nv = b.attn.pre_attention(b.norm1(x) * (1 + scale) + shift, rot)
            kh, vh = kv[bi]
            nk_list.append(nk)
            nv_list.append(nv)
            kk = torch.cat((kh, nk), 2)
            vv = torch.cat((vh, nv), 2)
            att = F.scaled_dot_product_attention(q,kk,vv,attn_mask=mask if bi < self.njoint else None)
            a2 = att.transpose(1, 2).reshape_as(x)
            x = x + conv(self.cidx[id(b.linear1)], a2) * gate
            x = x + mlp(b.ffn, b.norm2(x) * (1 + fc) + fs) * fg
        last = self.model.final_layer
        h = last.norm(x) * (1 + lscale) + lshift
        if want_save:
            win(self.cidx[id(last.conv)], h)          # save the final conv context
            newctx = []
            for i in range(len(self.convs)):
                if i in saved:
                    newctx.append(saved[i])
                else:
                    newctx.append(ctx[i])
            return nk_list, nv_list, newctx
        return conv(self.cidx[id(last.conv)], h)


class FlowStep(_Base):
    def forward(self, *args):
        a = self._parse(args)
        return self._forward_core(*a, want_save=False)


class FlowCommit(_Base):
    def forward(self, *args):
        a = self._parse(args)
        nk, nv, newctx = self._forward_core(*a, want_save=True)
        return tuple(nk) + tuple(nv) + tuple(newctx)
