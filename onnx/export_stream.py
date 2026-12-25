"""Export the dynamic step and clean-history commit graphs for schema 2."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from export import export, FlowCheckpoint
from flow import FlowStep, FlowCommit, Rotary
from rill_tts_onnx.torch_model import transformer_layers
from rill_tts_onnx.torch_model.fast_flow import FastFlow

def embeddings(model,text_c,duration,step_times):
    return (model.global_cond_mlp(text_c),model.t_embed(step_times),
            model._duration_c(duration,text_c.shape[0],text_c.device,text_c.dtype))

def modulation(model,global_c,step_c,duration_c):
    g=global_c.unsqueeze(1)
    c=step_c+g+duration_c
    blocks=[b.latent_block for b in model.joint_blocks]+list(model.fused_blocks)
    return tuple(b.adaLN_modulation(c) for b in blocks)+(model.final_layer.adaLN_modulation(g),)

def inputs(ff,width):
    start=ff.prefix_len
    end=start+width
    args=[torch.randn(ff.text_len.size(0),width,ff.model.latent_dim),
          ff.rot[:,start:end],ff.mask[:,:,:,:ff.nt+end]]
    args.extend(x[0].unsqueeze(1) for layer in ff.mods for x in layer)
    args.extend(v[:,:,:off+start].contiguous() for off,k,w in ff.kv for v in (k,w))
    args.extend(ff.conv_context[c] for c in ff.convs)
    return tuple(args+list(ff.last))

def run(mod,*args):
    return mod(*args)

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    ckpt=FlowCheckpoint(Path(sys.argv[1]))
    b,steps=map(int,sys.argv[3:5])
    if (ckpt.distillation is None)!=(b==3):
        raise ValueError("Checkpoint does not match preset")
    m=ckpt.model
    dur=torch.full((b,),4.)
    lengths=torch.tensor([25,1,25] if b==3 else [25])
    text=torch.randn(b,25,ckpt.config['model']['text_encoder_dim_for_gen'])
    ff=FastFlow(m,text,lengths,dur)
    ff.refresh(torch.randn(b,31,m.latent_dim),torch.ones(b,31,dtype=torch.long))
    ff.prepare(80,steps)
    if len(ff.blocks)!=8 or ff.njoint!=2 or len(ff.convs)!=37 or m.hidden_dim//m.num_heads!=32:
        raise ValueError("Unsupported generator layout")
    tc=ff.conditions.text_f_c
    ts=torch.arange(steps+1,dtype=torch.float32).repeat(b,1)/steps
    export("sampling_conditions",m,embeddings,(tc,dur,ts),
           ["text_c","duration","step_times"],["global_c","time_c","duration_c"],{})
    gc,times,dc=embeddings(m,tc,dur,ts)
    export("modulations",m,modulation,(gc,times[:,:1],dc),
           ["global_c","step_c","duration_c"],[f"layer{i}" for i in range(9)],{})
    np.save(Path(sys.argv[2])/"rotations.npy",ff._rotations(0,768,tc.device).numpy())
    names=["x","rot","mask"]+[f"m{i}_{j}" for i in range(8) for j in range(6)]
    names+=[f"{k}{i}" for i in range(8) for k in "kv"]
    names+=[f"c{i}" for i in range(37)]+["lshift","lscale"]
    axes={"x":{1:"chunk"},"rot":{1:"chunk"},"mask":{3:"masklen"}}
    axes.update({f"{k}{i}":{2:f"history{i}"} for i in range(8) for k in "kv"})
    updates=[f"n{k}{i}" for k in "kv" for i in range(8)]+[f"ctx{i}" for i in range(37)]
    for name,layer,out in [("flow_step",FlowStep(ff),["velocity"]),("flow_commit",FlowCommit(ff),updates)]:
        with patch.object(transformer_layers,"apply_rope",Rotary.apply):
            infer=export(name,layer,run,inputs(ff,13),names,out,axes)
        for width in (1,8,32):
            args=inputs(ff,width)
            expected=layer(*args)
            actual=infer(*args)
            for a,y in zip(actual,(expected,) if name=="flow_step" else expected,strict=True):
                np.testing.assert_allclose(a,y.numpy(),atol=2e-4,rtol=1e-4)

if __name__=="__main__":main()
