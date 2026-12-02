"""Własna, uproszczona definicja BS-Roformera (tylko inferencja, bez STFT).

Nazwy modułów są takie same jak w oryginale (ZFTurbo / lucidrains),
więc wagi z pliku .ckpt pasują 1:1. Wynik: maska zespolona dla widma.
"""
import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # liczone w fp32 nawet w modelu fp16 (suma kwadratów łatwo przekracza zakres fp16)
        xf = x.float()
        return (F.normalize(xf, dim=-1) * self.scale * self.gamma.float()).to(x.dtype)


class Rotary(nn.Module):
    """Rotary embedding (wariant z przeplotem par, theta=10000)."""

    def __init__(self, dim):
        super().__init__()
        freqs = 1.0 / (10000 ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def forward(self, x):  # x: (b, h, n, d)
        n = x.shape[-2]
        t = torch.arange(n, dtype=torch.float32, device=x.device)
        f = t[:, None] * self.freqs.float()[None, :]            # (n, d/2)
        f = torch.stack((f, f), dim=-1).reshape(n, self.freqs.shape[0] * 2)  # (n, d)
        cos, sin = f.cos().to(x.dtype), f.sin().to(x.dtype)
        d = x.shape[-1]
        x2 = x.reshape(x.shape[0], x.shape[1], x.shape[2], d // 2, 2)
        rot = torch.stack((-x2[..., 1], x2[..., 0]), dim=-1).reshape(x.shape[0], x.shape[1], x.shape[2], d)
        return x * cos + rot * sin


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head
        self.rotary_embed = rotary
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False))

    def forward(self, x):
        x = self.norm(x)
        b, n, _ = x.shape
        qkv = self.to_qkv(x).reshape(b, n, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.rotary_embed(q)
        k = self.rotary_embed(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x).sigmoid().permute(0, 2, 1).unsqueeze(-1)  # (b, h, n, 1)
        out = (out * gates).permute(0, 2, 1, 3).reshape(b, n, self.heads * self.dim_head)
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim), nn.Linear(dim, inner), nn.GELU(), nn.Dropout(0.0),
            nn.Linear(inner, dim), nn.Dropout(0.0),
        )

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, rotary):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.ModuleList([Attention(dim, heads, dim_head, rotary), FeedForward(dim)]) for _ in range(depth)]
        )

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class BandSplit(nn.Module):
    def __init__(self, dim, dims_in):
        super().__init__()
        self.dims_in = list(dims_in)
        self.to_features = nn.ModuleList([nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dims_in])

    def forward(self, x):
        parts = x.split(self.dims_in, dim=-1)
        return torch.stack([f(p) for p, f in zip(parts, self.to_features)], dim=-2)


class GLU(nn.Module):
    def forward(self, x):
        h = x.shape[-1] // 2
        return x[..., :h] * torch.sigmoid(x[..., h:])


class MaskEstimator(nn.Module):
    def __init__(self, dim, dims_in, depth, mult=4):
        super().__init__()
        hidden = dim * mult
        self.to_freqs = nn.ModuleList()
        for d in dims_in:
            dims = (dim, *((hidden,) * (depth - 1)), d * 2)
            layers = []
            for i, (a, c) in enumerate(zip(dims[:-1], dims[1:])):
                layers.append(nn.Linear(a, c))
                if i < len(dims) - 2:
                    layers.append(nn.Tanh())
            self.to_freqs.append(nn.Sequential(nn.Sequential(*layers), GLU()))

    def forward(self, x):
        return torch.cat([mlp(x[..., i, :]) for i, mlp in enumerate(self.to_freqs)], dim=-1)


class BSRoformerCore(nn.Module):
    """x: (B, T, F*S*2) – widmo [f][kanał][re/im] → maska w tym samym układzie."""

    def __init__(self, dim, depth, freqs_per_bands, heads=8, dim_head=64,
                 time_transformer_depth=1, freq_transformer_depth=1,
                 mask_estimator_depth=2, stereo=True, **_):
        super().__init__()
        ch = 2 if stereo else 1
        dims_in = tuple(2 * f * ch for f in freqs_per_bands)
        t_rot, f_rot = Rotary(dim_head), Rotary(dim_head)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                Transformer(dim, time_transformer_depth, heads, dim_head, t_rot),
                Transformer(dim, freq_transformer_depth, heads, dim_head, f_rot),
            ]) for _ in range(depth)
        ])
        self.final_norm = RMSNorm(dim)
        self.band_split = BandSplit(dim, dims_in)
        self.mask_estimators = nn.ModuleList([MaskEstimator(dim, dims_in, mask_estimator_depth)])

    def forward(self, x):
        x = x.to(self.final_norm.gamma.dtype)
        x = self.band_split(x)                      # (b, t, f, d)
        b, t, f, d = x.shape
        for time_t, freq_t in self.layers:
            x = x.permute(0, 2, 1, 3).reshape(b * f, t, d)
            x = time_t(x)
            x = x.reshape(b, f, t, d).permute(0, 2, 1, 3).reshape(b * t, f, d)
            x = freq_t(x)
            x = x.reshape(b, t, f, d)
        x = self.final_norm(x)
        return self.mask_estimators[0](x).float()
