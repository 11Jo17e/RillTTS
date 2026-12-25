# RillTTS

![RillTTS 标志](assets/RillTTS.png)

RillTTS 是面向中文和英文的轻量流式语音合成模型。给它一段参考录音和对应的文字，就能用相近的声音朗读新文本。58M 参数的流匹配生成器可在 CPU 上流式输出 24 kHz 音频。

[English](README.md) · [在线样本试听](https://11jo17e.github.io/LeanTTS-demo-page/) · [Hugging Face 模型卡](https://huggingface.co/mrjoker17/LeanTTS) · [CPU 测速](#cpu-测速) · [快速开始](#快速开始) · [本地网页体验](#网页体验)

## CPU 测速

参考音频提前注册后，**RillTTS ONNX 4 步版的首段等待 P50 为 172.4 ms，RTF 为 0.1912**。测速也报告将本次参考音频注册计入请求的结果。

| ONNX 模型 | 参考音频注册 | RTF ↓ | TTFA P50 ↓ | TTFA P95 ↓ |
| --- | --- | ---: | ---: | ---: |
| RillTTS 8 步 | 排除 | 0.3955 | 333.9 ms | 413.0 ms |
| RillTTS 8 步 | 包含 | 0.4621 | 684.8 ms | 931.3 ms |
| RillTTS 4 步（DMD） | 排除 | **0.1912** | **172.4 ms** | **216.3 ms** |
| RillTTS 4 步（DMD） | 包含 | 0.2566 | 517.5 ms | 763.1 ms |

ONNX Runtime 使用 4 个 CPU 线程，预热 5 条请求后测了 109 条。RTF 是总计时除以输出音频总时长。TTFA 计时到服务端首段 PCM 就绪。排除注册时，计时在参考音频读取、重采样和可复用音色特征提取之后开始。两个版本的首块均为 8 帧，对应最多 320 ms 音频，后续每块最多 32 帧。

<details>
<summary>论文中的 PyTorch 测速和基线对照</summary>

论文在 Intel Xeon Gold 6326 的 4 个物理核上，用相同的 109 条中英文请求测速。单路推理，预热 5 条请求，排除参考音频注册。RillTTS 采用 PyTorch FP32，基线使用各自的官方 CPU 配置。

| 系统 | RTF ↓ | TTFA P50 ↓ | TTFA P95 ↓ |
| --- | ---: | ---: | ---: |
| RillTTS 8 步 | 0.669 | 467 ms | 525 ms |
| RillTTS 4 步（DMD） | 0.274 | 199 ms | 216 ms |
| M5-TTS | 1.066 | 548 ms | 587 ms |
| MOSS-TTS-Nano | 1.516 | 234 ms | 277 ms |
| Hojo-TTS-Light | 0.715 | — | — |
| Audio8-TTS Preview | 6.339 | 4,700 ms | 5,797 ms |

</details>

## 合成质量

下表是论文在 Seed-TTS Eval 英文和中文完整子集上的结果。WER 和 CER 分别是词错误率和字符错误率，SIM 衡量合成音色与参考音色的相似度。

| 流式模型 | Seed-EN WER ↓ | Seed-EN SIM ↑ | Seed-ZH CER ↓ | Seed-ZH SIM ↑ |
| --- | ---: | ---: | ---: | ---: |
| RillTTS 8 步 | 2.86% | 0.607 | 2.74% | 0.702 |
| RillTTS 4 步（DMD） | 3.64% | 0.591 | 3.48% | 0.690 |

## 模型

| 模型 | 适用场景 | ONNX 下载 |
| --- | --- | --- |
| **RillTTS 8 步版** | 标准模型，适合初次使用。 | [rilltts-base](https://huggingface.co/mrjoker17/LeanTTS/tree/main/leantts-base) |
| **RillTTS 4 步版（DMD）** | 蒸馏得到的版本，适合希望更快生成语音的应用。 | [rilltts-dmd4](https://huggingface.co/mrjoker17/LeanTTS/tree/main/leantts-dmd4) |

请下载所选版本的完整目录，保留其中的清单、词表和编解码图。

## 快速开始

需要 Python 3.10 或更新版本以及完整的 [ONNX 模型包](docs/model-bundle.md)。模型文件与源码分开存放。运行下面的示例时，将任一版本的模型包放到 `./models/rilltts`。

```bash
python -m pip install .
python infer_onnx.py --model ./models/rilltts --reference-audio ./reference.wav --reference-text "这就是我在录音里说的话。" --text "我们明天上午见面，好吗？" --output ./generated.wav
```

把示例里的参考转写换成 `reference.wav` 里的实际内容。生成的语音保存在 `generated.wav`。

## 网页体验

```bash
python -m pip install ".[demo]"
python app.py --model ./models/rilltts
```

打开终端显示的本地地址，上传或录制一段语音，填写录音里的内容，再输入想听的文本。生成的语音会边合成边播放，页面会显示首段等待时间。

需要自动转写时，安装 `".[demo,asr]"`，启动时加上 `--whisper-model ./models/whisper-base`，并在该目录准备本地 Transformers Whisper 模型。转写结果可以修改，也可以切换为手动输入。

选择参考录音后，Demo 会提前编码音色。在同一页面使用同一段参考录音生成多句时，会复用编码。Demo 合成中文时会统一标点，将问号和感叹号改为中文句号，并保留小数点。

## 工作原理

RillTTS 用参考录音确定声音特征，然后分段生成 24 kHz 单声道语音。

![论文中的 RillTTS 架构、流式生成流程和注意力示意图](assets/architecture.png)

## 文档

- [推理和流式接口](docs/inference.md)
- [数据准备](docs/data.md)与[训练和蒸馏](docs/training.md)
- [ONNX 模型包](docs/model-bundle.md)与[导出校验](docs/onnx-validation.md)
- [CPU 测速](docs/benchmark.md)，测量生成速度和首段音频等待时间

[源码许可](LICENSE) · [模型权重许可](MODEL_LICENSE.md) · [第三方许可声明](THIRD_PARTY_NOTICES.md)
