"""Text frontend from the Hanzi training configuration."""
import re
import jieba
import numpy as np

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ffff\U00030000-\U000323af]")
_CLAUSE_COMMA = re.compile(r"(?<!\d)\uff0c|\uff0c(?!\d)")
_QUOTES = str.maketrans({
    "\u201c": '"', "\u201d": '"',
    "\u2018": "'", "\u2019": "'",
})
_TRANSLATE = _QUOTES | str.maketrans({";": ",", "\uff1a": ":"})


def has_han(text):
    return _HAN.search(text) is not None


def normalize_commas(text):
    return _CLAUSE_COMMA.sub(",", text) if has_han(text) else text


def normalize_chinese_punctuation(text):
    """Use the demo's Chinese punctuation policy while preserving numeric separators."""
    if not has_han(text):
        return text
    text = re.sub(r"(?<![A-Za-z0-9])\.|\.(?![A-Za-z0-9])", "。", text)
    text = re.sub(r"(?<!\d)[,;；:：]|[,;；:：](?!\d)", "，", text)
    return re.sub(r"[。！？!?]+", "。", text)


def tokenize(text, *, chinese_punctuation=False):
    if chinese_punctuation and has_han(text):
        text = normalize_chinese_punctuation(text).translate(_QUOTES)
    else:
        text = normalize_commas(text).translate(_TRANSLATE)
    if has_han(text):
        return list(text)
    out = []
    for segment in jieba.cut(text):
        if segment.isascii() and out and len(segment) > 1 and out[-1] not in (" ", ":", "'", '"'):
            out.append(" ")
        out.extend(segment)
    return out


class Tokenizer:
    def __init__(self, vocab_path, max_tokens):
        self.vocab = {
            token: index + 3
            for index, token in enumerate(vocab_path.read_text(encoding="utf-8").splitlines())
        }
        self.max_tokens = max_tokens

    def encode(self, reference_text, text, *, chinese_punctuation=False):
        if chinese_punctuation and (has_han(reference_text) or has_han(text)):
            tokens = tokenize(reference_text.strip(), chinese_punctuation=True)
            tokens += [" "] + tokenize(text.strip(), chinese_punctuation=True)
        else:
            transcript = " ".join((reference_text.strip(), normalize_commas(text.strip())))
            tokens = tokenize(transcript)
        tokens = tokens[:self.max_tokens]
        return np.array([[self.vocab.get(token, 1) for token in tokens] or [2]], dtype=np.int64)
