import math
import torch
import torch.nn.functional as F
from torch import nn

def _conv3x3(cin, cout, groups=1):
    return nn.Conv2d(cin, cout, 3, padding=1, groups=groups)

class DWT2(nn.Module):

    def forward(self, x):
        b, c, hh, ww = x.shape
        xu = F.pixel_unshuffle(x, 2).view(b, c, 4, hh // 2, ww // 2)
        a, bb, cc, d = xu[:, :, 0], xu[:, :, 1], xu[:, :, 2], xu[:, :, 3]
        return ((a + bb + cc + d) * 0.5, (a - bb + cc - d) * 0.5,
                (a + bb - cc - d) * 0.5, (a - bb - cc + d) * 0.5)

class IDWT2(nn.Module):

    def forward(self, ll, lh, hl, hh):
        x00 = (ll + lh + hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll - lh - hl + hh) * 0.5
        stacked = torch.stack([x00, x01, x10, x11], dim=2)
        b, c, _, h, w = stacked.shape
        return F.pixel_shuffle(stacked.reshape(b, 4 * c, h, w), 2)

class WaveConv(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.dwt, self.idwt = DWT2(), IDWT2()
        self.sub = _conv3x3(4 * channels, 4 * channels, groups=4)
        self.mix = nn.Conv2d(4 * channels, 4 * channels, 1)
        self.act = nn.GELU()

    def forward(self, x):
        ll, lh, hl, hh = self.dwt(x)
        s = torch.cat([ll, lh, hl, hh], dim=1)
        s = self.mix(self.act(self.sub(s)))
        c = s.shape[1] // 4
        return self.idwt(s[:, :c], s[:, c:2 * c], s[:, 2 * c:3 * c], s[:, 3 * c:])

class DFE(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.ch_gate = nn.Conv2d(channels, channels, 1)
        self.wave = WaveConv(channels)

    def forward(self, x):
        return self.ch_gate(x) * self.wave(x)

def _window_partition(x, ws):
    b, c, h, w = x.shape
    x = x.view(b, c, h // ws, ws, w // ws, ws)
    x = x.permute(0, 2, 4, 3, 5, 1)
    return x.reshape(b * (h // ws) * (w // ws), ws * ws, c)

def _window_reverse(x, ws, h, w):
    n = (h // ws) * (w // ws)
    b = x.shape[0] // n
    c = x.shape[-1]
    x = x.view(b, h // ws, w // ws, ws, ws, c)
    x = x.permute(0, 5, 1, 3, 2, 4)
    return x.reshape(b, c, h, w)

class SpatialCorrAttn(nn.Module):

    def __init__(self, dim_qv, window):
        super().__init__()
        self.window = window
        self.dim = dim_qv
        self.band_w = nn.Parameter(torch.full((4,), 0.5))
        if window is not None:
            self.bias = nn.Parameter(torch.zeros(window * window,
                                                 (window // 2) * (window // 2)))
        else:
            self.register_parameter("bias", None)

    def _compress(self, v, h, w):
        c = v.shape[-1]
        v4 = v.reshape(v.shape[0], h // 2, 2, w // 2, 2, c)
        stack = torch.stack([v4[:, :, 0, :, 0], v4[:, :, 0, :, 1],
                             v4[:, :, 1, :, 0], v4[:, :, 1, :, 1]], dim=-1)
        weighted = (stack * self.band_w.to(stack.dtype).view(1, 1, 1, 1, 4)).sum(-1)
        return weighted.reshape(v.shape[0], (h // 2) * (w // 2), c)

    def forward(self, q, v, h, w):
        vd = self._compress(v, h, w)
        attn = torch.bmm(q, vd.transpose(1, 2)) / self.dim
        if self.bias is not None:
            attn = attn + self.bias.to(attn.dtype)
        return torch.bmm(attn, vd)

class ChannelCorrAttn(nn.Module):

    def __init__(self, dim_qv):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(dim_qv, dim_qv))

    def forward(self, q, v):
        n = q.shape[1]
        a = torch.bmm(q.transpose(1, 2), v) / n + self.bias.to(q.dtype)
        return torch.bmm(a, v.transpose(1, 2)).transpose(1, 2)

class WaveCorrBlock(nn.Module):

    def __init__(self, channels, window):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, channels)
        self.dfe = DFE(channels)
        self.half = channels // 2
        self.qv = nn.Conv2d(channels, 2 * self.half, 1)
        self.spatial = SpatialCorrAttn(self.half, window)
        self.channel = ChannelCorrAttn(self.half)
        self.proj = nn.Conv2d(2 * self.half, channels, 1)
        self.norm2 = nn.GroupNorm(1, channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 1), nn.GELU(),
            _conv3x3(2 * channels, 2 * channels, groups=2 * channels), nn.GELU(),
            nn.Conv2d(2 * channels, channels, 1))
        self.window = window

    def forward(self, x):
        b, c, h, w = x.shape
        qv = self.qv(self.dfe(self.norm1(x)))
        q, v = qv[:, : self.half], qv[:, self.half:]
        ws = self.window
        if ws is not None:
            q_t, v_t = _window_partition(q, ws), _window_partition(v, ws)
            th, tw = ws, ws
        else:
            q_t = q.flatten(2).transpose(1, 2)
            v_t = v.flatten(2).transpose(1, 2)
            th, tw = h, w
        o_s = self.spatial(q_t, v_t, th, tw)
        o_c = self.channel(q_t, v_t)
        o = torch.cat([o_s, o_c], dim=-1)
        if ws is not None:
            o = _window_reverse(o, ws, h, w)
        else:
            o = o.transpose(1, 2).reshape(b, c, h, w)
        x = x + self.proj(o)
        return x + self.ffn(self.norm2(x))

class FGAUpsampler(nn.Module):

    def __init__(self, in_ch, hr_ch=128, n_freq=8, lr_window=8, overlap=4, n_hr_blocks=2):
        super().__init__()
        if in_ch % 4:
            raise ValueError("FGAUpsampler requires in_ch divisible by 4 (sub-pixel groups)")
        self.in_ch, self.hr_ch = in_ch, hr_ch
        self.lr_window, self.overlap = lr_window, overlap
        self.hr_window = 2 * lr_window
        freqs = torch.tensor([2.0 ** i for i in range(n_freq)]).unsqueeze(1).repeat(1, 2)
        self.freq_w = nn.Parameter(freqs * math.pi)
        self.sub_mlp = nn.Linear(2 * n_freq, in_ch // 4)
        nn.init.zeros_(self.sub_mlp.weight)
        nn.init.zeros_(self.sub_mlp.bias)
        self.mlp = nn.Sequential(nn.Conv2d(in_ch, 2 * in_ch, 1), nn.GELU(),
                                 nn.Conv2d(2 * in_ch, 4 * hr_ch, 1))
        self.n_heads = max(1, hr_ch // 32)
        self.q_lin = nn.Linear(hr_ch, hr_ch)
        self.kv_lin = nn.Linear(in_ch, 2 * hr_ch)
        self.cal_out = nn.Linear(hr_ch, hr_ch)
        self.hr_blocks = nn.ModuleList([
            nn.Sequential(_conv3x3(hr_ch, hr_ch), nn.GroupNorm(8, hr_ch), nn.GELU(),
                          _conv3x3(hr_ch, hr_ch), nn.GroupNorm(8, hr_ch))
            for _ in range(n_hr_blocks)])
        self.head = nn.Sequential(_conv3x3(hr_ch, hr_ch), nn.GELU(),
                                  nn.Conv2d(hr_ch, 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def _coord_enc(self, h, w, device):
        ys = (torch.arange(2 * h, device=device, dtype=torch.float32) + 0.5) / (2 * h)
        xs = (torch.arange(2 * w, device=device, dtype=torch.float32) + 0.5) / (2 * w)
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=0)
        v = F.pixel_unshuffle(grid.unsqueeze(0), 2)
        v = v.view(1, 2, 4, h, w)[0]
        with torch.autocast(device_type=ys.device.type, enabled=False):
            ang = torch.einsum("fc,ckhw->fkhw", self.freq_w.float(), v.float())
            enc = torch.cat([ang.cos(), ang.sin()], dim=0)
            enc = enc.permute(1, 2, 3, 0).reshape(4, h * w, -1)
        return enc.to(self.sub_mlp.weight.dtype)

    def forward(self, feat_lr, lq):
        b, c, h, w = feat_lr.shape
        mod = self.sub_mlp(self._coord_enc(h, w, feat_lr.device))
        mod = mod.transpose(1, 2).reshape(4, c // 4, h, w).permute(1, 0, 2, 3)
        mod = mod.unsqueeze(0).to(feat_lr.dtype)
        grouped = feat_lr.view(b, c // 4, 4, h, w)
        fused = (grouped * (1.0 + mod)).reshape(b, c, h, w)
        hr = F.pixel_shuffle(self.mlp(fused), 2)
        hr = hr + self._cal(hr, feat_lr)
        for blk in self.hr_blocks:
            hr = hr + blk(hr)
        base = F.interpolate(lq, scale_factor=2, mode="bicubic", align_corners=False)
        return base + self.head(hr)

    def _cal(self, hr, feat_lr):
        b, c_hr, hh, hw = hr.shape
        c_lr, h, w = feat_lr.shape[1], feat_lr.shape[-2], feat_lr.shape[-2 + 1]
        m, ks = self.hr_window, self.lr_window + self.overlap
        ctx = F.pad(feat_lr, (self.overlap // 2,) * 4, mode="replicate")
        patches = F.unfold(ctx, ks, stride=self.lr_window)
        n_win = patches.shape[-1]
        if n_win != (hh // m) * (hw // m):
            raise ValueError("CAL window count mismatch between LR and HR grids")
        kv = self.kv_lin(patches.view(b, c_lr, ks * ks, n_win).permute(0, 3, 2, 1)
                         .reshape(b * n_win, ks * ks, c_lr))
        k, v = kv.chunk(2, dim=-1)
        q = self.q_lin(_window_partition(hr, m))
        dh = c_hr // self.n_heads
        q = q.view(b * n_win, m * m, self.n_heads, dh).transpose(1, 2)
        k = k.view(b * n_win, ks * ks, self.n_heads, dh).transpose(1, 2)
        v = v.view(b * n_win, ks * ks, self.n_heads, dh).transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-1, -2)).float() * (dh ** -0.5), dim=-1)
        out = (attn.to(v.dtype) @ v).transpose(1, 2).reshape(b * n_win, m * m, c_hr)
        out = self.cal_out(out)
        return _window_reverse(out, m, hh, hw)

class G3_3(nn.Module):

    MULT = 16

    def __init__(self, task, scale, in_channels=1, out_channels=1,
                 widths=(72, 144, 288), enc_blocks=(3, 3, 4), dec_blocks=(3, 3),
                 windows=(16, 8, None), hr_ch=128, n_freq=8):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"G3_3: unsupported task {task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError("G3_3: denoise requires scale=1")
        if task == "sr" and scale != 2:
            raise ValueError("G3_3: only sr scale=2 is supported")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G3_3 is single-channel grayscale only")
        self.task = task
        w0, w1, w2 = widths
        self.stem = _conv3x3(1, w0)
        self.dwt, self.idwt = DWT2(), IDWT2()
        self.enc = nn.ModuleList([
            nn.ModuleList([WaveCorrBlock(widths[s], windows[s]) for _ in range(enc_blocks[s])])
            for s in range(3)])
        self.down = nn.ModuleList([_conv3x3(4 * widths[0], w1), _conv3x3(4 * widths[1], w2)])
        self.up = nn.ModuleList([_conv3x3(w2, 4 * widths[1]), _conv3x3(w1, 4 * widths[0])])
        self.fuse = nn.ModuleList([_conv3x3(2 * widths[1], w1), _conv3x3(2 * widths[0], w0)])
        self.dec = nn.ModuleList([
            nn.ModuleList([WaveCorrBlock(widths[1], windows[1]) for _ in range(dec_blocks[0])]),
            nn.ModuleList([WaveCorrBlock(widths[0], windows[0]) for _ in range(dec_blocks[1])]),
        ])
        if task == "denoise":
            self.head = nn.Sequential(_conv3x3(w0, w0), nn.GELU(), nn.Conv2d(w0, 1, 3, padding=1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        else:
            self.fga = FGAUpsampler(w0, hr_ch=hr_ch, n_freq=n_freq)

    def _trunk(self, x):
        f0 = self.stem(x)
        e0 = f0
        for blk in self.enc[0]:
            e0 = blk(e0)
        s = self.dwt(e0)
        e1 = self.down[0](torch.cat(s, dim=1))
        for blk in self.enc[1]:
            e1 = blk(e1)
        s = self.dwt(e1)
        e2 = self.down[1](torch.cat(s, dim=1))
        for blk in self.enc[2]:
            e2 = blk(e2)
        d1 = self.idwt(*[t for t in self._split4(self.up[0](e2))])
        d1 = self.fuse[0](torch.cat([d1, e1], dim=1))
        for blk in self.dec[0]:
            d1 = blk(d1)
        d0 = self.idwt(*[t for t in self._split4(self.up[1](d1))])
        d0 = self.fuse[1](torch.cat([d0, e0], dim=1))
        for blk in self.dec[1]:
            d0 = blk(d0)
        return d0

    @staticmethod
    def _split4(t):
        c = t.shape[1] // 4
        return t[:, :c], t[:, c:2 * c], t[:, 2 * c:3 * c], t[:, 3 * c:]

    def _pad(self, lq):
        h, w = lq.shape[-2:]
        if h < self.MULT or w < self.MULT:

            lq = F.pad(lq, (0, -w % self.MULT, 0, -h % self.MULT))
            return lq, (h, w)
        ph, pw = -h % self.MULT, -w % self.MULT
        if ph or pw:
            lq = F.pad(lq, (0, pw, 0, ph), mode="replicate")
        return lq, (h, w)

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != 1:
            raise ValueError("G3_3 expects [B,1,H,W] input")
        lq_pad, (h, w) = self._pad(lq)
        feat = self._trunk(lq_pad)
        if self.task == "denoise":
            out = lq_pad + self.head(feat)
            return out[:, :, :h, :w]
        out = self.fga(feat, lq_pad)
        return out[:, :, : 2 * h, : 2 * w]
