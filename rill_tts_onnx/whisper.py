"""Optional local Whisper transcription for the browser demo."""
from io import BytesIO
import math

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


class WhisperTranscriber:
    sample_rate = 16000

    def __init__(self, model_dir, *, threads):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(threads)
        self.torch = torch
        self.processor = WhisperProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True,
        ).eval()

    def __call__(self, data):
        try:
            with sf.SoundFile(BytesIO(data)) as recording:
                rate = recording.samplerate
                if recording.frames > 30 * rate:
                    raise ValueError("Use a reference recording no longer than 30 seconds.")
                wave = recording.read(dtype="float32", always_2d=True).mean(axis=1)
        except sf.LibsndfileError as error:
            raise ValueError("Choose a supported audio recording.") from error
        if not wave.size or not np.isfinite(wave).all():
            raise ValueError("Choose a recording with valid audio.")
        if rate != self.sample_rate:
            factor = math.gcd(rate, self.sample_rate)
            wave = resample_poly(wave, self.sample_rate // factor, rate // factor)
        inputs = self.processor(
            wave, sampling_rate=self.sample_rate, return_tensors="pt", return_attention_mask=True,
        )
        with self.torch.inference_mode():
            tokens = self.model.generate(**inputs, task="transcribe", num_beams=1)
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
