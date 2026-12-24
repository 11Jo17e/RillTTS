# LeanTTS

![LeanTTS cover, showing a paper waveform split into streaming chunks](assets/leantts-cover.webp)

LeanTTS is a lightweight streaming text-to-speech model for English and Mandarin Chinese. Give it a short recording and its transcript, and it reads new text in a similar voice. Its 58M-parameter flow generator streams 24 kHz audio on a CPU.

[简体中文](README_zh.md) · [Audio showcase](https://11jo17e.github.io/LeanTTS-demo-page/) · [Hugging Face model card](https://huggingface.co/mrjoker17/LeanTTS) · [CPU benchmark](#cpu-streaming-performance) · [Quickstart](#quickstart) · [Local browser demo](#browser-demo) · [Paper](https://arxiv.org/abs/2612.38755) 

## CPU streaming performance

With the voice reference already prepared, **LeanTTS 4-Step reaches 178.9 ms median time to first audio and 0.1995 RTF in ONNX Runtime**. The benchmark also measures the cost of preparing the reference within the same request.

| ONNX model | Reference registration | RTF ↓ | TTFA P50 ↓ | TTFA P95 ↓ |
| --- | --- | ---: | ---: | ---: |
| LeanTTS 8-Step | Excluded | 0.5878 | 441.7 ms | 520.1 ms |
| LeanTTS 8-Step | Included | 0.6573 | 787.0 ms | 1,032.6 ms |
| LeanTTS 4-Step (DMD) | Excluded | **0.1995** | **178.9 ms** | **217.9 ms** |
| LeanTTS 4-Step (DMD) | Included | 0.2687 | 532.7 ms | 726.7 ms |

ONNX Runtime was measured on 109 requests, with four CPU threads and five warm-up requests. RTF divides total measured wall time by emitted audio duration. TTFA ends when the first server-side PCM block is ready. With registration excluded, timing starts after reference audio loading, resampling, and reusable voice feature extraction. Both presets use a first chunk of 8 latent frames, which represents up to 320 ms of speech, followed by chunks of up to 32 frames.

<details>
<summary>PyTorch paper benchmark and baselines</summary>

The paper uses the same 109 English and Mandarin requests on four physical Intel Xeon Gold 6326 cores, one request at a time, with five warm-up requests. Reference registration is excluded. LeanTTS runs in PyTorch FP32 and the baselines use their official CPU configurations.

| System | RTF ↓ | TTFA P50 ↓ | TTFA P95 ↓ |
| --- | ---: | ---: | ---: |
| LeanTTS 8-Step | 0.669 | 467 ms | 525 ms |
| LeanTTS 4-Step (DMD) | 0.274 | 199 ms | 216 ms |
| M5-TTS | 1.066 | 548 ms | 587 ms |
| MOSS-TTS-Nano | 1.516 | 234 ms | 277 ms |
| Hojo-TTS-Light | 0.715 | — | — |
| Audio8-TTS Preview | 6.339 | 4,700 ms | 5,797 ms |

</details>

## Speech quality

Results from the full English and Mandarin sets of Seed-TTS Eval in the paper. WER and CER are transcription error rates. SIM measures speaker similarity to the reference.

| Streaming model | Seed-EN WER ↓ | Seed-EN SIM ↑ | Seed-ZH CER ↓ | Seed-ZH SIM ↑ |
| --- | ---: | ---: | ---: | ---: |
| LeanTTS 8-Step | 2.86% | 0.607 | 2.74% | 0.702 |
| LeanTTS 4-Step (DMD) | 3.64% | 0.591 | 3.48% | 0.690 |

## Models

| Model | When to use it | ONNX download |
| --- | --- | --- |
| **LeanTTS 8-Step** | The standard model and a good starting point. | [leantts-base](https://huggingface.co/mrjoker17/LeanTTS/tree/main/leantts-base) |
| **LeanTTS 4-Step (DMD)** | A distilled model for applications that need faster generation. | [leantts-dmd4](https://huggingface.co/mrjoker17/LeanTTS/tree/main/leantts-dmd4) |

Download the complete folder for your chosen preset, including its manifest, vocabulary, and codec graphs.

## Quickstart

Use Python 3.10 or newer and a complete [ONNX model bundle](docs/model-bundle.md). Model files are separate from this source repository. Place either bundle in `./models/leantts` to run the example.

```bash
python -m pip install .
python infer_onnx.py --model ./models/leantts --reference-audio ./reference.wav --reference-text "This is what I said in the clip." --text "Shall we meet tomorrow morning?" --output ./generated.wav
```

Replace the sample reference transcript with what is actually spoken in `reference.wav`. The generated speech is saved as `generated.wav`.

## Browser demo

```bash
python -m pip install ".[demo]"
python app.py --model ./models/leantts
```

Open the local address printed in the terminal. Upload or record a voice sample, enter its transcript, then type the text you want to hear. Audio plays as it is generated, and the page shows the wait for the first sound.

To auto-fill the reference transcript, install `".[demo,asr]"` and launch with `--whisper-model ./models/whisper-base`. The directory should contain a local Transformers Whisper model. The transcript stays editable, and you can switch to manual input.

The demo encodes the reference when you select it and reuses that encoding for subsequent requests. For Chinese synthesis, it normalizes punctuation and reads questions and exclamations with a sentence-ending full stop. Decimal points are preserved.

## How it works

LeanTTS uses the reference recording to guide the voice and generates 24 kHz mono audio one segment at a time.

![LeanTTS architecture, streaming generation, and attention mask from the paper](assets/architecture.png)

## Documentation

- [Inference and streaming API](docs/inference.md)
- [Data preparation](docs/data.md) and [training and distillation](docs/training.md)
- [ONNX model bundles](docs/model-bundle.md) and [export validation](docs/onnx-validation.md)
- [CPU benchmark](docs/benchmark.md) for generation speed and time to first audio

[Source license](LICENSE) · [Model weight license](MODEL_LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
