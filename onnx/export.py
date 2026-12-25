from pathlib import Path
import os
import sys

import numpy as np
import onnxruntime as ort
import torch

from rill_tts_onnx.torch_model.streaming import CachedChunkFlow
from rill_tts_onnx.torch_model.checkpoint import FlowCheckpoint
from rill_tts_onnx.torch_model.dfot_audio import PreprocessedConditions
from rill_tts_onnx.torch_model.transformer_layers import build_dense_chunk_mask

HERE = Path(sys.argv[2]).resolve()
from unittest.mock import patch

class Graph(torch.nn.Module):
    def __init__(self, module, fn):
        super().__init__()
        self.module = module
        self.fn = fn

    def forward(self, *args):
        return self.fn(self.module, *args)

def text_forward(model, tokens, lengths, blank):
    mask = (torch.arange(tokens.shape[1])[None, :] < lengths[:, None]).unsqueeze(-1)
    x = (model.embedding(tokens) + model.freqs_cis[:tokens.shape[1]][None]) * mask
    for block in model.blocks:
        x = block(x, mask) * mask
    return x.masked_fill(blank[:, None, None], 0)

def project(model, text, lengths):
    c = model.preprocess_conditions(text, lengths)
    return c.text_f, c.text_f_c

def build_cache(model, text_f, text_c, lengths, duration):
    conditions = PreprocessedConditions(text_f=text_f, text_f_c=text_c, text_lens=lengths)
    with patch.object(model, "preprocess_conditions", return_value=conditions):
        cache = CachedChunkFlow(model, text_f, lengths, duration)
    return cache, cache.attns + cache.text_attns, [c for c in cache.convs if c.total_padding]

def refresh(model, prefix, ids, text_f, text_c, lengths, duration):
    cache, attn, conv = build_cache(model, text_f, text_c, lengths, duration)
    cache.refresh(prefix, ids)
    return tuple(t for mod in attn for t in cache.attn_context[mod]) + tuple(cache.conv_context[m] for m in conv)

def export(name, module, fn, args, inputs, outputs, axes):
    path = HERE / (name + ".onnx")
    if not os.environ.get('ONNX_REUSE'):
        torch.onnx.export(Graph(module, fn).eval(), args, str(path), input_names=inputs,
                      output_names=outputs, opset_version=17, dynamic_axes=axes, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    print("exported", name, flush=True)
    def run(*args):
        data = {key: value.detach().numpy() if isinstance(value, torch.Tensor) else value
                for key, value in zip(inputs, args)}
        return session.run(None, {i.name: data[i.name] for i in session.get_inputs()})
    return run

def main():
    torch.set_num_threads(4)
    checkpoint = Path(sys.argv[1]).resolve()
    branches = int(sys.argv[3])
    model = FlowCheckpoint(checkpoint)
    g = model.model
    tokens = torch.arange(20, dtype=torch.long)[None] + 3
    lengths_text = torch.tensor([tokens.shape[1]])
    blank = torch.tensor([False])
    text_model = model.text_encoder
    run_text = export("text_encoder", text_model, text_forward, (tokens, lengths_text, blank),
                      ["tokens", "lengths", "blank"], ["text"], {"tokens": {1: "tokens_n"}, "text": {1: "tokens_n"}})
    for width in (1, 31, 640):
        tokens = torch.full((1, width), 3, dtype=torch.long)
        lengths_text = torch.tensor([width])
        expected = text_forward(text_model, tokens, lengths_text, blank).numpy()
        np.testing.assert_allclose(run_text(tokens, lengths_text, blank)[0], expected, rtol=5e-4, atol=5e-4)
    text = torch.randn(branches,32, model.config["model"]["text_encoder_dim_for_gen"])
    lengths = torch.tensor([25,1,25] if branches==3 else [25])
    dur = torch.full((branches,), 4.)
    prefix = torch.randn(branches,32,g.latent_dim)
    current = torch.randn(branches,8,g.latent_dim)
    ids = torch.cat((torch.ones(branches,32), torch.full((branches,8),2)),1).long()
    times = torch.full((branches,8), .25)
    proj=export("condition",g,project,(text,lengths),["text","lengths"],["text_f","text_c"],
                {"text":{1:"tokens_n"},"text_f":{1:"tokens_n"}})
    tf,tc=project(g,text,lengths)
    _, attn, conv = build_cache(g,tf,tc,lengths,dur)
    names = [f"kv_{i}_{kind}" for i in range(len(attn)) for kind in ("key","value")] + [f"conv_{i}" for i in range(len(conv))]
    axes = {k:{2:"history" if i<len(attn)-len(g.joint_blocks) else "tokens_n"} for i in range(len(attn)) for k in names[2*i:2*i+2]}
    refresh_ort=export("cache_refresh",g,refresh,(prefix,ids,tf,tc,lengths,dur),
        ["prefix","ids","text_f","text_c","lengths","duration"], names,
        {"prefix":{1:"history"},"ids":{1:"total"},"text_f":{1:"tokens_n"},**axes})
    tf_o,tc_o=proj(text,lengths)
    for actual,expected in zip(refresh_ort(prefix,ids,tf_o,tc_o,lengths,dur),refresh(g,prefix,ids,tf,tc,lengths,dur),strict=True):
        np.testing.assert_allclose(actual,expected.numpy(),rtol=1e-4,atol=2e-4)

if __name__ == "__main__":
    with torch.no_grad():
        main()
