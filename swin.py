"""Window attention with relative bias and a real cyclic-shift attention mask."""
import torch
from torch import nn
from torch.nn import functional as F


def windows(x, size):
    b, h, w, c = x.shape
    return x.reshape(b, h // size, size, w // size, size, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, size * size, c)


def unwindow(x, size, batch, height, width):
    return x.reshape(batch, height // size, width // size, size, size, -1).permute(0, 1, 3, 2, 4, 5).reshape(batch, height, width, -1)


def shift_mask(height, width, window, shift, device):
    ids = torch.zeros(1, height, width, 1, device=device)
    hs = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    ws = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    index = 0
    for y in hs:
        for x in ws:
            ids[:, y, x] = index
            index += 1
    ids = windows(ids, window).squeeze(-1)
    return ids[:, :, None] != ids[:, None, :]


class SwinBlock(nn.Module):
    def __init__(self, channels, heads=8, window=8, shifted=False, mlp_ratio=4):
        super().__init__()
        if channels % heads:
            raise ValueError('Swin channels must be divisible by heads')
        self.window, self.shifted, self.heads = window, shifted, heads
        self.norm1, self.norm2 = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.qkv, self.output = nn.Linear(channels, 3 * channels), nn.Linear(channels, channels)
        self.mlp = nn.Sequential(nn.Linear(channels, mlp_ratio * channels), nn.GELU(), nn.Linear(mlp_ratio * channels, channels))
        self.bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        yy, xx = torch.meshgrid(torch.arange(window), torch.arange(window), indexing='ij')
        coords = torch.stack([yy, xx]).flatten(1)
        relative = coords[:, :, None] - coords[:, None, :]
        relative = relative + window - 1
        self.register_buffer('relative_index', relative[0] * (2 * window - 1) + relative[1])
        nn.init.trunc_normal_(self.bias, std=.02)

    def forward(self, feature):
        x = feature.permute(0, 2, 3, 1)
        b, h, w, c = x.shape
        m = self.window
        shift = m // 2 if self.shifted and min(h, w) > m else 0
        u = self.norm1(x)
        # Bottom/right padding is masked separately from cyclic-shift boundaries.
        ph, pw = (-h) % m, (-w) % m
        u = F.pad(u, (0, 0, 0, pw, 0, ph))
        hp, wp = h + ph, w + pw
        valid = F.pad(torch.ones(1, h, w, 1, device=x.device, dtype=torch.bool), (0, 0, 0, pw, 0, ph))
        if shift:
            u = torch.roll(u, (-shift, -shift), (1, 2))
            valid = torch.roll(valid, (-shift, -shift), (1, 2))
        z = windows(u, m)
        n, length, _ = z.shape
        q, k, v = self.qkv(z).reshape(n, length, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        score = (q @ k.transpose(-1, -2)) * ((c // self.heads) ** -.5)
        score = score + self.bias[self.relative_index.flatten()].reshape(length, length, self.heads).permute(2, 0, 1)[None]
        nw = (hp // m) * (wp // m)
        score = score.reshape(b, nw, self.heads, length, length)
        valid_keys = windows(valid, m).squeeze(-1)
        score = score.masked_fill(~valid_keys[None, :, None, None, :], -1e4)
        if shift:
            mask = shift_mask(hp, wp, m, shift, x.device)
            score = score.masked_fill(mask[None, :, None], -1e4)
        score = score.reshape(n, self.heads, length, length)
        attn = score.float().softmax(-1).to(v.dtype)
        out = (attn @ v).transpose(1, 2).reshape(n, length, c)
        out = unwindow(self.output(out), m, b, hp, wp)
        if shift:
            out = torch.roll(out, (shift, shift), (1, 2))
        x = x + out[:, :h, :w]
        x = x + self.mlp(self.norm2(x))
        return x.permute(0, 3, 1, 2).contiguous()
