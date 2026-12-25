# Third-party notices

## F5-TTS

The Hanzi text encoder in `rill_tts_onnx/torch_model/text_encoder.py`
adapts the positional embedding, global response normalization and
ConvNeXt V2 block implementation from
[F5-TTS](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/model/modules.py).
RillTTS uses its own character vocabulary and masks padding before global
response normalization.

The upstream code is MIT-licensed. The
[upstream license with its copyright notice](licenses/F5-TTS-MIT.txt)
is included here. F5-TTS publishes its pretrained weights under separate
terms. RillTTS does not include F5-TTS pretrained weights.
[F5-TTS license information](https://github.com/SWivid/F5-TTS#license)

## RedAE (FireRedAudio)

The RillTTS model bundles contain `redae_encoder.onnx` and
`redae_decoder.onnx`. These graphs are ONNX exports of the RedAE codec
using the original weights without retraining or fine-tuning. Both
RillTTS inference backends use these graphs. They are distributed
separately from the source and Python package.

The [FireRedAudio source repository](https://github.com/FireRedTeam/FireRedAudio)
and [model card](https://huggingface.co/FireRedTeam/FireRedAudio) declare
Apache 2.0. A copy of the license is in
[FireRedAudio-Apache-2.0.txt](licenses/FireRedAudio-Apache-2.0.txt).
The upstream project also publishes a
[zero-shot voice-cloning usage statement](https://github.com/FireRedTeam/FireRedAudio#usage-disclaimer).

For redistribution, identify the exact upstream codec artifact and
revision, mark the graphs as ONNX exports, and include the applicable
license texts, copyright notices and any required upstream NOTICE with
the codec artifacts.

The RedAE decoder uses the inverse STFT implementation from
[Vocos](https://github.com/gemelo-ai/vocos). Its
[MIT license and copyright notice](licenses/Vocos-MIT.txt) are included.

RillTTS-authored source is licensed under [Apache 2.0](LICENSE). The
license scope for pretrained weights is described in [MODEL_LICENSE.md](MODEL_LICENSE.md).
