import math
import torch
from torch import nn
from torch.nn import functional as F

def _up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

class HaarDown(nn.Module):

    def __init__(self, ch):
        super().__init__()
        w = torch.tensor([[[[1., 1.], [1., 1.]]], [[[1., -1.], [1., -1.]]],
                          [[[1., 1.], [-1., -1.]]], [[[1., -1.], [-1., 1.]]]]) / 2.0
        self.register_buffer("filt", w.repeat(ch, 1, 1, 1), persistent=False)
        self.ch = ch

    def forward(self, x):
        return F.conv2d(x, self.filt.to(x.dtype), stride=2, groups=self.ch)

class EncLevel(nn.Module):
    def __init__(self, cin, cout, down):
        super().__init__()
        self.down = HaarDown(cin) if down else None
        f_cin = cin * 4 if down else cin
        self.f = nn.Sequential(
            nn.Conv2d(f_cin, cout, 3, padding=1), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GELU(),
        )

    def forward(self, x):
        if self.down is not None:
            x = self.down(x)
        return self.f(x)

class LatentMixer(nn.Module):

    def __init__(self, dim, latents=64, heads=8):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, latents, dim) * 0.02)
        self.n_l1, self.n_t1 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.c1 = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff1 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))
        self.n_t2, self.n_l2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.c2 = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff2 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, x):
        B, C, H, W = x.shape
        tok = x.flatten(2).transpose(1, 2)
        lat = self.latents.expand(B, -1, -1)
        lat = lat + self.c1(self.n_l1(lat), self.n_t1(tok), self.n_t1(tok), need_weights=False)[0]
        lat = lat + self.ff1(lat)
        tok = tok + self.c2(self.n_t2(tok), self.n_l2(lat), self.n_l2(lat), need_weights=False)[0]
        tok = tok + self.ff2(tok)
        return tok.transpose(1, 2).view(B, C, H, W)

class ConvGRUCell(nn.Module):

    def __init__(self, in_ch, hid, cond_dim):
        super().__init__()
        self.gates = nn.Conv2d(in_ch + hid, 2 * hid, 3, padding=1)
        self.cand = nn.Conv2d(in_ch + hid, hid, 3, padding=1)
        self.cond = nn.Linear(cond_dim, hid)

    def forward(self, x, h, cond):
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], 1)) + self.cond(cond)[:, :, None, None])
        return (1.0 - z) * h + z * n

class CGAMixup(nn.Module):

    def __init__(self, ch_up, ch_enc):
        super().__init__()
        self.align = nn.Conv2d(ch_up, ch_enc, 1)
        self.w1 = nn.Conv2d(ch_enc * 2, ch_enc, 3, padding=1)
        self.w2 = nn.Conv2d(ch_enc, ch_enc, 1)
        self.proj = nn.Conv2d(ch_enc, ch_enc, 1)

    def forward(self, up, enc):
        up = self.align(up)
        w = torch.sigmoid(self.w2(F.gelu(self.w1(torch.cat([up, enc], 1)))))
        return self.proj(up * w + enc * (1.0 - w) + up + enc)

class DSA(nn.Module):

    def __init__(self, ch, k=3, hidden=8):
        super().__init__()
        self.k = k
        self.g1 = nn.Conv2d(ch, hidden, 1)
        self.g2 = nn.Conv2d(hidden, k * k, 1)

    def forward(self, x):
        B = x.shape[0]
        pooled = x.float().mean((2, 3), keepdim=True).to(x.dtype)
        w = torch.sigmoid(self.g2(F.relu(self.g1(pooled)))).view(B, 1, self.k, self.k)
        fmean = x.mean(dim=1, keepdim=True)
        fm = fmean.reshape(1, B, *x.shape[-2:])
        satt = torch.sigmoid(F.conv2d(fm, w, padding=self.k // 2, groups=B))
        satt = satt.reshape(B, 1, *x.shape[-2:])
        return x * (0.5 + 0.5 * satt)

class BandHead(nn.Module):

    def __init__(self, ch, ctx_ch, out_ch):
        super().__init__()
        self.gate = nn.Conv2d(ch + ctx_ch, 1, 3, padding=1)
        self.dsa = DSA(ch)
        self.body = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(ch, out_ch, 3, padding=1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, h, ctx):
        g = torch.sigmoid(self.gate(torch.cat([h, ctx], 1)))
        return self.body(self.dsa(h)) * g, g

class G1_1(nn.Module):
    def __init__(self, task, scale, in_channels=1, out_channels=1, widths=(96, 192, 320, 448),
                 iterations=2, latents=64, heads=8, cond_dim=96):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"unsupported task {task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError("denoise requires scale=1")
        if task == "sr" and scale not in (2, 4):
            raise ValueError("sr scale must be 2 or 4")
        if in_channels != out_channels:
            raise ValueError("residual restoration requires in_channels == out_channels")
        widths = tuple(int(w) for w in widths)
        if len(widths) != 4 or min(widths) < 16 or iterations < 1:
            raise ValueError("widths must be 4 values >=16 and iterations>=1")
        self.task = task
        self.scale = scale
        self.iterations = iterations
        w0, w1, w2, w3 = widths
        idx = 0 if task == "denoise" else (1 if scale == 2 else 2)
        self.register_buffer("task_index", torch.tensor(idx, dtype=torch.long), persistent=False)
        self.task_emb = nn.Embedding(3, cond_dim)
        self.e0 = EncLevel(in_channels, w0, down=False)
        self.e1 = EncLevel(w0, w1, down=True)
        self.e2 = EncLevel(w1, w2, down=True)
        self.e3 = EncLevel(w2, w3, down=True)
        self.mixer = LatentMixer(w3, latents, heads)
        self.cond_proj = nn.Linear(w3, cond_dim)
        self.h3_init = nn.Conv2d(w3, w3, 1)
        self.h2_init = CGAMixup(w3, w2)
        self.h1_init = CGAMixup(w2, w1)
        self.h0_init = CGAMixup(w1, w0)
        self.gru2 = ConvGRUCell(w3 + w2, w2, cond_dim)
        self.gru1 = ConvGRUCell(w2 + w1, w1, cond_dim)
        self.gru0 = ConvGRUCell(w1 + w0, w0, cond_dim)
        self.gru3 = ConvGRUCell(w3 + w0, w3, cond_dim)
        self.band3 = BandHead(w3, w2, out_channels)
        self.band2 = BandHead(w2, w1, out_channels)
        self.band1 = BandHead(w1, w0, out_channels)
        self.band0 = BandHead(w0, w0, out_channels)
        if task == "sr":
            stages = int(round(math.log2(scale)))
            self.sr_reduce1 = nn.Conv2d(w1, w0, 1)
            self.sr_reduce2 = nn.Conv2d(w2, w0, 1)
            self.sr_mix = nn.Conv2d(w0 * 3, w0, 3, padding=1)
            self.sr_body = nn.ModuleList(nn.Conv2d(w0, w0, 3, padding=1) for _ in range(stages))
            self.sr_up = nn.ModuleList(nn.Conv2d(w0, w0 * 4, 3, padding=1) for _ in range(stages))
            self.sr_refine = nn.Conv2d(w0 + 1, w0, 3, padding=1)
            self.sr_head = nn.Conv2d(w0, out_channels, 3, padding=1)
            nn.init.zeros_(self.sr_head.weight)
            nn.init.zeros_(self.sr_head.bias)

    def forward(self, lq):
        e0 = self.e0(lq)
        e1 = self.e1(e0)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        lat = self.mixer(e3)
        pooled = lat.float().mean((2, 3)).to(lat.dtype)
        cond = self.task_emb(self.task_index) + self.cond_proj(pooled)
        h3 = self.h3_init(lat)
        h2 = self.h2_init(_up(h3, e2), e2)
        h1 = self.h1_init(_up(h2, e1), e1)
        h0 = self.h0_init(_up(h1, e0), e0)
        for _ in range(self.iterations):
            h2 = self.gru2(torch.cat([_up(h3, e2), e2], 1), h2, cond)
            h1 = self.gru1(torch.cat([_up(h2, e1), e1], 1), h1, cond)
            h0 = self.gru0(torch.cat([_up(h1, e0), e0], 1), h0, cond)
            fb = F.avg_pool2d(h0, 8)
            h3 = self.gru3(torch.cat([lat, fb], 1), h3, cond)
        b3, _ = self.band3(h3, _up(h2, h3))
        b2, _ = self.band2(h2, _up(h1, h2))
        b1, _ = self.band1(h1, _up(h0, h1))
        b0, g0 = self.band0(h0, e0)
        clean = lq + b0 + _up(b1, lq) + _up(b2, lq) + _up(b3, lq)
        if self.task == "denoise":
            return clean
        f = F.gelu(self.sr_mix(torch.cat([h0, self.sr_reduce1(_up(h1, h0)),
                                          self.sr_reduce2(_up(h2, h0))], 1)))
        for body, up in zip(self.sr_body, self.sr_up):
            f = F.pixel_shuffle(up(F.gelu(body(f))), 2)
        f = F.gelu(self.sr_refine(torch.cat([f, _up(g0, f)], 1)))
        return _up(clean, f) + self.sr_head(f)
