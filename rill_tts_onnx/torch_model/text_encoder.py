"""F5-style text encoder with direct Unicode Han tokens.

F5-TTS attribution and the upstream MIT license are in THIRD_PARTY_NOTICES.md.
"""
from pathlib import Path

import torch
from torch import nn

from ..tokenizer import tokenize

VOCAB_PATH = Path(__file__).with_name('vocab.txt')
VOCAB = {line.rstrip('\n'): index + 3 for index, line in enumerate(VOCAB_PATH.read_text().splitlines())}
PAD, UNK, NULL = 0, 1, 2


def precompute_freqs_cis(dim, end, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)


class GRN(nn.Module):
    """Global Response Normalization（ConvNeXt V2）。"""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=1, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim, intermediate_dim, dilation=1):
        super().__init__()
        padding = (dilation * (7 - 1)) // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=padding, groups=dim, dilation=dilation)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.grn = GRN(intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)

    def forward(self, x, mask):
        residual = x
        x = x.transpose(1, 2)
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        # Exclude padded activations from the token-wise GRN statistics.
        x = self.grn(x.masked_fill(~mask, 0))
        x = self.pwconv2(x)
        return residual + x


class TextEncoder(nn.Module):
    def __init__(self, width=384, max_length=640, layers=4, conv_mult=2):
        super().__init__()
        self.max_length = max_length
        self.embedding = nn.Embedding(len(VOCAB) + 3, width, padding_idx=PAD)
        self.register_buffer('freqs_cis', precompute_freqs_cis(width, max_length), persistent=False)
        self.blocks = nn.ModuleList(ConvNeXtV2Block(width, width * conv_mult) for _ in range(layers))

    def forward(self, texts):
        return self.encode(texts)

    def encode(self, texts):
        rows = [[VOCAB.get(c, UNK) for c in tokenize(t)[:self.max_length]] or [NULL] for t in texts]
        device = self.embedding.weight.device
        lengths = torch.tensor([len(r) for r in rows], device=device)
        tokens = torch.zeros(len(rows), int(lengths.max()), dtype=torch.long, device=device)
        for i, row in enumerate(rows):
            tokens[i, :len(row)] = torch.tensor(row, device=device)
        mask = (torch.arange(tokens.shape[1], device=device)[None, :] < lengths[:, None]).unsqueeze(-1)
        x = self.embedding(tokens) * mask
        x = (x + self.freqs_cis[:tokens.shape[1]].unsqueeze(0).to(x.dtype)) * mask
        for block in self.blocks:
            x = block(x, mask) * mask
        blank = torch.tensor([not t.strip() for t in texts], device=device)
        return x.masked_fill(blank[:, None, None], 0), lengths
