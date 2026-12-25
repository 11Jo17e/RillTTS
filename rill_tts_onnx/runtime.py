"""Stream TTS with explicit ONNX K/V and convolution cache state."""
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

from .bundle import GRAPHS, STREAM_GRAPHS, read_bundle
from .tokenizer import Tokenizer, has_han


class _Graph:
    def __init__(self, path, options):
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.inputs = [item.name for item in self.session.get_inputs()]
        self.outputs = [item.name for item in self.session.get_outputs()]

    def run(self, **feed):
        return self.session.run(None, {name: feed[name] for name in self.inputs})


class PreparedReference(NamedTuple):
    latent: np.ndarray
    seconds: float


def _chunk_ids(prefix, end, branches, first, later):
    positions = np.arange(end, dtype=np.int64)
    generated = positions - prefix
    ref_chunks = (prefix + later - 1) // later
    ids = np.where(positions < prefix, positions // later + 1,
                   ref_chunks + 1 + np.where(generated < first, 0, (generated - first) // later + 1))
    return np.broadcast_to(ids, (branches, end))


def _mask(ids, query):
    visible = (query[:, :, None] >= ids[:, None, :]) & (ids[:, None, :] > 0)
    return np.where(visible, np.float32(0), np.float32(-10000))[:, None]


def _estimate_seconds(reference_seconds, reference_text, text):
    if has_han(text):
        estimate = reference_seconds * len(text.strip()) / len(reference_text.strip())
    else:
        per_word = np.clip(reference_seconds / len(reference_text.split()), 0.25, 0.8)
        estimate = len(text.split()) * per_word * 1.2
    return float(np.clip(estimate, 2, 30))


class RillTTS:
    def __init__(self, model_dir, *, threads=4, verify=False):
        if threads < 1:
            raise ValueError("threads must be positive")
        model_dir = Path(model_dir)
        self.config = read_bundle(model_dir, verify=verify)
        self.sample_rate = self.config["sample_rate"]
        self.tokenizer = Tokenizer(model_dir / "vocab.txt", self.config["max_tokens"])
        self.graph = {}
        self.fast = self.config["schema_version"] == 2
        if self.fast:
            self.rot = np.load(model_dir/"rotations.npy",allow_pickle=False)
            if self.rot.shape!=(1,768,16,2,2) or self.rot.dtype!=np.float32:
                raise ValueError("Invalid rotary table")
        for name in (STREAM_GRAPHS if self.fast else GRAPHS):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
            # Only the flow graph runs repeatedly within a single sampling loop.
            if name not in ("flow_precomputed","flow_step","flow_commit"):
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.graph[name] = _Graph(model_dir / (name + ".onnx"), options)

    def stream(self, reference_audio, reference_text, text, *, seconds=None, seed=1234, noise=None):
        """Yield newly decoded mono float32 PCM at 24 kHz."""
        if not text.strip() or not reference_text.strip():
            raise ValueError("Reference and target transcripts must be nonempty")
        reference = self.prepare_reference(reference_audio)
        yield from self.stream_prepared(reference, reference_text, text, seconds=seconds, seed=seed, noise=noise)

    def prepare_reference(self, reference_audio):
        """Encode a reference recording once for reuse across target texts."""
        c = self.config
        hop = c["hop_length"]
        pcm, rate = sf.read(reference_audio, dtype="float32", always_2d=True)
        if not pcm.size or not np.isfinite(pcm).all():
            raise ValueError("Reference audio must contain finite samples")
        pcm = pcm.mean(axis=1, dtype=np.float32)
        reference_seconds = len(pcm) / rate
        if rate != self.sample_rate:
            factor = math.gcd(rate, self.sample_rate)
            pcm = resample_poly(pcm, self.sample_rate // factor, rate // factor)
        prefix_frames = (len(pcm) + hop - 1) // hop
        if not 0 < prefix_frames < c["max_context_frames"]:
            raise ValueError("The reference recording leaves no room for generated audio")
        aligned = np.pad(pcm, (0, -len(pcm) % c["codec_alignment"]))
        ref = self.graph["redae_encoder"].run(wave=aligned[None])[0][:, :prefix_frames]
        return PreparedReference(ref, reference_seconds)

    def stream_prepared(self, reference, reference_text, text, *, seconds=None, seed=1234, noise=None,
                        chinese_punctuation=False):
        """Stream synthesis using a reference encoded by this model."""
        if not text.strip() or not reference_text.strip():
            raise ValueError("Reference and target transcripts must be nonempty")
        c = self.config
        hop = c["hop_length"]
        fps = self.sample_rate / hop
        branches, steps = c["branches"], c["steps"]
        ref = reference.latent
        prefix_frames = ref.shape[1]
        if seconds is None:
            available = (c["max_context_frames"] - prefix_frames) / fps
            seconds = min(available, _estimate_seconds(reference.seconds, reference_text, text))
        if not math.isfinite(seconds) or seconds <= 0 or seconds > c["max_context_frames"] / fps:
            raise ValueError("Invalid target duration")
        samples = round(seconds * self.sample_rate)
        frames = (samples + hop - 1) // hop
        total = prefix_frames + frames
        if total > c["max_context_frames"] or samples < 1:
            raise ValueError(f"Reference and target must fit within {c['max_context_frames']} latent frames")
        shape = (1, frames, c["latent_dim"])
        if noise is None:
            noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
        else:
            noise = np.asarray(noise, dtype=np.float32)
            if noise.shape != shape or not np.isfinite(noise).all():
                raise ValueError(f"Noise must contain finite float32 values with shape {shape}")

        tokens = self.tokenizer.encode(reference_text, text, chinese_punctuation=chinese_punctuation)
        token_count = tokens.shape[1]
        lengths = np.array([token_count], dtype=np.int64)
        text_feat = self.graph["text_encoder"].run(
            tokens=tokens, lengths=lengths, blank=np.array([False]),
        )[0]
        prefix = ref
        if branches == 3:
            text_feat = np.concatenate((text_feat, np.zeros_like(text_feat), text_feat))
            lengths = np.array([token_count, 1, token_count], dtype=np.int64)
            prefix = np.repeat(ref, branches, axis=0)
            prefix[2] = 0

        text_f, text_c = self.graph["condition"].run(text=text_feat, lengths=lengths)
        if self.fast:
            yield from self._stream_fast(prefix,text_f,text_c,lengths,noise,samples)
            return
        text_ids = (np.arange(text_f.shape[1])[None] < lengths[:, None]).astype(np.int64)
        duration = np.full(branches, total / fps, dtype=np.float32)
        step_times = np.broadcast_to(np.arange(steps, dtype=np.float32) / steps, (branches, steps))
        global_c, time_c, duration_c = self.graph["sampling_conditions"].run(
            text_c=text_c, duration=duration, step_times=step_times,
        )

        refresh = self.graph["cache_refresh"]
        append = self.graph["cache_append"]
        flow = self.graph["flow_precomputed"]
        first, later = c["first_chunk"], c["later_chunk"]
        start = prefix_frames
        end = min(start + first, total)
        ids = _chunk_ids(prefix_frames, end, branches, first, later)
        cache = dict(zip(refresh.outputs, refresh.run(
            prefix=prefix, ids=ids, text_f=text_f, text_c=text_c, lengths=lengths, duration=duration,
        )))
        while start < total:
            local_start, local_end = start - prefix_frames, end - prefix_frames
            query = ids[:, start:end]
            joint_ids = np.concatenate((text_ids, ids + 1), axis=1)
            masks = dict(ids=ids, joint_mask=_mask(joint_ids, query + 1), latent_mask=_mask(ids, query))
            current = noise[:, local_start:local_end].copy()
            for step in range(steps):
                velocity = flow.run(
                    current=np.repeat(current, branches, axis=0), global_c=global_c,
                    step_c=time_c[:, step:step + 1], duration_c=duration_c, **masks, **cache,
                )[0]
                if branches == 3:
                    both, no_text, no_ref = velocity
                    velocity = no_text + c["text_cfg"] * (both - no_text) + c["speech_cfg"] * (both - no_ref)
                current += velocity / steps

            audio = self.graph["redae_decoder"].run(latent=current)[0].reshape(-1)
            count = min(local_end * hop, samples) - local_start * hop
            if audio.size < count:
                audio = np.pad(audio, (0, count - audio.size))
            yield audio[:count]

            # Commit the denoised block before generating the next one.
            if end < total:
                updated = append.run(
                    current=np.repeat(current, branches, axis=0), text_c=text_c, duration=duration,
                    **masks, **cache,
                )
                for name, value in zip(append.outputs, updated):
                    key = name.removeprefix("new_")
                    if key.startswith("kv_"):
                        value = np.concatenate((cache[key], value), axis=2)
                    cache[key] = value
            start, end = end, min(end + later, total)
            ids = _chunk_ids(prefix_frames, end, branches, first, later)

    def _stream_fast(self,prefix,text_f,text_c,lengths,noise,samples):
        c=self.config
        branches,steps=c["branches"],c["steps"]
        hop=c["hop_length"]
        start=prefix_frames=prefix.shape[1]
        total=start+noise.shape[1]
        nt=text_f.shape[1]
        text_ok=np.arange(nt)[None,:]<lengths[:,None]
        mask=np.pad(text_ok,((0,0),(0,total)),constant_values=True)
        duration=np.full(branches,total*hop/self.sample_rate,dtype=np.float32)
        times=np.tile(np.arange(steps+1,dtype=np.float32)/steps,(branches,1))
        g,t,d=self.graph["sampling_conditions"].run(text_c=text_c,duration=duration,step_times=times)
        mods=[]
        for i in range(steps+1):
            layers=self.graph["modulations"].run(global_c=g,step_c=np.ascontiguousarray(t[:,i:i+1]),duration_c=d)
            values={f"m{j}_{k}":np.ascontiguousarray(part) for j,layer in enumerate(layers[:-1])
                    for k,part in enumerate(np.split(layer,6,axis=-1))}
            values["lshift"],values["lscale"]=np.split(layers[-1],2,axis=-1)
            mods.append(values)

        first,later=c["first_chunk"],c["later_chunk"]
        ids=_chunk_ids(start,min(start+first,total),branches,first,later)
        refresh=self.graph["cache_refresh"]
        state=dict(zip(refresh.outputs,refresh.run(prefix=prefix,ids=ids,text_f=text_f,
                        text_c=text_c,lengths=lengths,duration=duration)))
        # Schema 2 has two joint blocks followed by six audio-only blocks.
        history={}
        for i in range(8):
            for name in ("key","value"):
                value=state[f"kv_{i}_{name}"]
                if i<2:
                    value=np.concatenate((state[f"kv_{8+i}_{name}"],value),axis=2)
                history[f"{name[0]}{i}"]=value
        for i,width in enumerate([6]*4+[2]*32+[6]):
            a=state[f"conv_{i}"]
            history[f"c{i}"]=np.pad(a,((0,0),(max(0,width-a.shape[1]),0),(0,0))) if a.shape[1]<width else a
        step=self.graph["flow_step"]
        commit=self.graph["flow_commit"]
        while start<total:
            end=min(start+(first if start==prefix_frames else later),total)
            common=dict(history,rot=self.rot[:,start:end],mask=np.ascontiguousarray(mask[:,None,None,:nt+end]))
            x=noise[:,start-prefix_frames:end-prefix_frames].copy()
            for params in mods[:-1]:
                velocity=step.run(x=np.repeat(x,branches,axis=0),**common,**params)[0]
                if branches==3:
                    both,no_text,no_ref=velocity
                    velocity=no_text+c["text_cfg"]*(both-no_text)+c["speech_cfg"]*(both-no_ref)
                x=x+velocity/steps
            pcm=self.graph["redae_decoder"].run(latent=x)[0].reshape(-1)
            count=min(samples,(end-prefix_frames)*hop)-(start-prefix_frames)*hop
            if len(pcm)<count:
                pcm=np.pad(pcm,(0,count-len(pcm)))
            yield pcm[:count]
            if end<total:
                new=commit.run(x=np.repeat(x,branches,axis=0),**common,**mods[-1])
                for name,value in zip(commit.outputs,new):
                    if name.startswith("ctx"):
                        history["c"+name[3:]]=value
                    else:
                        key=name[1:]
                        history[key]=np.concatenate((history[key],value),axis=2)
            start=end
