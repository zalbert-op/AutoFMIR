import torch
from torch import nn
from torch.nn import functional as F

_EPS = 1e-5

def _conv1x1(a, b):
    return nn.Conv2d(a, b, 1, 1, 0)

def _conv3x3(a, b):
    return nn.Conv2d(a, b, 3, 1, 1)

def _dwconv3x3(c):
    return nn.Conv2d(c, c, 3, 1, 1, groups=c)

def _gn(c):
    return nn.GroupNorm(1, c)

def _haar_dwt(x):
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // 2, 2, w // 2, 2)
    a = x[..., 0, :, 0]
    p = x[..., 0, :, 1]
    q = x[..., 1, :, 0]
    r = x[..., 1, :, 1]
    ll = (a + p + q + r) * 0.5
    lh = (a - p + q - r) * 0.5
    hl = (a + p - q - r) * 0.5
    hh = (a - p - q + r) * 0.5
    return torch.cat([ll, lh, hl, hh], dim=1)

def _haar_idwt(y):
    b, c4, h, w = y.shape
    c = c4 // 4
    ll, lh, hl, hh = y.reshape(b, 4, c, h, w).unbind(dim=1)
    a = (ll + lh + hl + hh) * 0.5
    p = (ll - lh + hl - hh) * 0.5
    q = (ll + lh - hl - hh) * 0.5
    r = (ll - lh - hl + hh) * 0.5
    z = torch.stack([a, p, q, r], dim=-1).reshape(b, c, h, w, 2, 2)
    return z.permute(0, 1, 2, 4, 3, 5).reshape(b, c, 2 * h, 2 * w)

class _FixedUp2(nn.Module):

    def __init__(self, channels):
        super().__init__()
        w = torch.tensor([0.0, -0.0625, 0.5625, 0.5625, -0.0625], dtype=torch.float32)
        self.channels = channels
        self.register_buffer("wh", w.view(1, 1, 1, 5).repeat(channels, 1, 1, 1).contiguous())
        self.register_buffer("wv", w.view(1, 1, 5, 1).repeat(channels, 1, 1, 1).contiguous())

    def forward(self, x):
        dtype = x.dtype
        wh = self.wh.to(dtype)
        wv = self.wv.to(dtype)
        xo = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), wh, groups=self.channels)
        z = torch.stack((x, xo), dim=-1).reshape(x.shape[0], self.channels, x.shape[2], 2 * x.shape[3])
        zo = F.conv2d(F.pad(z, (0, 0, 2, 2), mode="replicate"), wv, groups=self.channels)
        return torch.stack((z, zo), dim=-2).reshape(z.shape[0], self.channels, 2 * z.shape[2], z.shape[3])

def _radial(H, W, device, dtype):
    i = torch.arange(H, device=device, dtype=dtype)
    fy = torch.minimum(i, (H - i).clamp_min(0)) * (2.0 / max(H, 1))
    j = torch.arange(W // 2 + 1, device=device, dtype=dtype) * (2.0 / max(W, 1))
    r = torch.sqrt(fy.view(H, 1) ** 2 + j.view(1, W // 2 + 1) ** 2)
    return r / 1.4142135623730951

def _lowpass_mask(H, W, ah, aw, sharp, device, dtype):
    i = torch.arange(H, device=device, dtype=dtype)
    fy = torch.minimum(i, (H - i).clamp_min(0)) * (2.0 / max(H, 1))
    j = torch.arange(W // 2 + 1, device=device, dtype=dtype) * (2.0 / max(W, 1))
    dy = fy.view(1, H, 1) / ah.view(-1, 1, 1).clamp_min(1e-2)
    dx = j.view(1, 1, W // 2 + 1) / aw.view(-1, 1, 1).clamp_min(1e-2)

    d = torch.sqrt(dy * dy + dx * dx + 1e-12)
    return torch.sigmoid((1.0 - d) * sharp).unsqueeze(1)

def _cross_frequency_agreement(lq, k=5):
    x = lq.float()
    H, W = x.shape[-2:]
    spec = torch.fft.rfft2(x, dim=(-2, -1))
    r = _radial(H, W, x.device, x.dtype)
    m1 = ((r > 0.30) & (r <= 0.60)).to(spec.dtype)
    m2 = (r > 0.60).to(spec.dtype)
    e1 = torch.fft.irfft2(spec * m1, s=(H, W), dim=(-2, -1)) ** 2
    e2 = torch.fft.irfft2(spec * m2, s=(H, W), dim=(-2, -1)) ** 2
    pad = k // 2
    mu1 = F.avg_pool2d(e1, k, 1, pad)
    mu2 = F.avg_pool2d(e2, k, 1, pad)
    cov = F.avg_pool2d(e1 * e2, k, 1, pad) - mu1 * mu2
    v1 = (F.avg_pool2d(e1 * e1, k, 1, pad) - mu1 * mu1).clamp_min(1e-5).sqrt()
    v2 = (F.avg_pool2d(e2 * e2, k, 1, pad) - mu2 * mu2).clamp_min(1e-5).sqrt()
    corr = (cov / (v1 * v2)).clamp(-1.0, 1.0)
    return 0.5 * (1.0 + corr)

class _SpectralBlock(nn.Module):

    def __init__(self, c, ratio=4):
        super().__init__()
        self.c = c
        self.local = nn.Sequential(_conv3x3(c, c), nn.GELU(), _conv3x3(c, c))
        self.guide_proj = _conv3x3(1, c)
        self.q = nn.Sequential(_conv1x1(c, c), _dwconv3x3(c))
        self.k = nn.Sequential(_conv1x1(c, c), _dwconv3x3(c))
        self.v = nn.Sequential(_conv1x1(c, c), _dwconv3x3(c))
        self.scale = nn.Parameter(torch.tensor(float(c) ** 0.5))
        hid = max(c // ratio, 8)

        self.mask_gen = nn.Sequential(nn.Linear(c, hid), nn.GELU(), nn.Linear(hid, 2))
        self.cut_min = 0.10
        self.cut_span = 0.55
        self.sharp = 6.0

        self.hl = nn.Conv2d(2, 1, 7, 1, 3)
        self.lh_a = nn.Sequential(nn.Linear(c, hid), nn.ReLU(), nn.Linear(hid, c))
        self.lh_b = nn.Sequential(nn.Linear(c, hid), nn.ReLU(), nn.Linear(hid, c))

        self.w_dyn = nn.Conv2d(4 * c, 4 * c, 5, 1, 2, groups=4 * c)
        self.w_q = nn.Linear(c, c)
        self.w_k = nn.Linear(c, c)
        self.w_v = nn.Linear(c, c)

        self.w_gain = nn.Parameter(torch.full((1,), 0.1))
        self.w_pre = _conv1x1(c, c)
        self.w_post = _conv1x1(c, c)
        self.gate = _conv1x1(1, c)
        self.fuse = _conv1x1(2 * c, c)

    def _mine(self, x, guide):
        b, c, h, w = x.shape
        p = self.guide_proj(guide)
        ab = torch.sigmoid(self.mask_gen(p.float().mean(dim=(-2, -1))))
        ah = self.cut_min + self.cut_span * ab[:, 0]
        aw = self.cut_min + self.cut_span * ab[:, 1]
        m = _lowpass_mask(h, w, ah, aw, self.sharp, p.device, torch.float32)
        spec = torch.fft.rfft2(p.float(), dim=(-2, -1))
        low = torch.fft.irfft2(spec * m, s=(h, w), dim=(-2, -1)).to(x.dtype)
        high = p - low
        q_l = self.q(low).flatten(2)
        q_h = self.q(high).flatten(2)
        kk = self.k(x).flatten(2)
        vv = self.v(x).flatten(2)
        s_l = torch.softmax(torch.matmul(q_l, kk.transpose(1, 2)) / self.scale.clamp_min(1e-3), dim=-1)
        s_h = torch.softmax(torch.matmul(q_h, kk.transpose(1, 2)) / self.scale.clamp_min(1e-3), dim=-1)
        xl = torch.matmul(s_l, vv).view(b, c, h, w)
        xh = torch.matmul(s_h, vv).view(b, c, h, w)

        a_hl = torch.sigmoid(self.hl(torch.cat([xh.mean(dim=1, keepdim=True),
                                                xh.amax(dim=1, keepdim=True)], dim=1)))
        xl = xl * a_hl
        a_lh = torch.sigmoid(self.lh_a(xl.float().mean(dim=(-2, -1)))
                             + self.lh_b(xl.float().amax(dim=(-2, -1)))).to(xl.dtype)
        xh = xh * a_lh.unsqueeze(-1).unsqueeze(-1)
        return xl, xh

    def _subband(self, xh):
        b, c, h, w = xh.shape
        if h < 2 or w < 2 or h % 2 or w % 2:
            return xh
        y = _haar_dwt(self.w_pre(xh))
        m = 2.0 * torch.sigmoid(self.w_dyn(y))
        d = y.mean(dim=(-2, -1)).reshape(b, 4, c)
        s = torch.softmax(torch.matmul(self.w_q(d), self.w_k(d).transpose(1, 2)) / (float(c) ** 0.5), dim=-1)
        tok = torch.matmul(s, self.w_v(d)).reshape(b, 4 * c).view(b, 4 * c, 1, 1)
        y = y * m * (1.0 + self.w_gain * tok)
        return self.w_post(_haar_idwt(y))

    def forward(self, x, guide, agree):
        h = self.local(x)
        xl, xh = self._mine(x, guide)
        xh = self._subband(xh)
        xh = xh * torch.sigmoid(self.gate(agree))
        return x + self.fuse(torch.cat([h, xl + xh], dim=1))

class _HRBlock(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(_conv3x3(c, c), nn.GELU(), _conv3x3(c, c))

    def forward(self, x):
        return x + self.body(x)

class G4_3(nn.Module):
    def __init__(self, task, scale, in_channels=1, out_channels=1,
                 widths=(64, 128, 192, 256), enc_blocks=(2, 2, 4, 4), dec_blocks=(4, 3, 2, 2),
                 bottleneck=4, hr_channels=48, hr_blocks=3):
        super().__init__()
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G4_3 works on single-channel images")
        if task not in ("denoise", "sr"):
            raise ValueError("task must be 'denoise' or 'sr'")
        if task == "denoise" and int(scale) != 1:
            raise ValueError("denoise requires scale=1")
        if task == "sr" and int(scale) != 2:
            raise ValueError("G4_3 supports sr scale=2 only")
        self.task, self.scale = task, int(scale)

        c0, c1, c2, c3 = widths
        self.stem = _conv3x3(1, c0)
        self.enc = nn.ModuleList([
            nn.ModuleList([_SpectralBlock(c0) for _ in range(enc_blocks[0])]),
            nn.ModuleList([_SpectralBlock(c1) for _ in range(enc_blocks[1])]),
            nn.ModuleList([_SpectralBlock(c2) for _ in range(enc_blocks[2])]),
            nn.ModuleList([_SpectralBlock(c3) for _ in range(enc_blocks[3])]),
        ])
        self.down = nn.ModuleList([_conv1x1(c0, c1), _conv1x1(c1, c2), _conv1x1(c2, c3)])
        self.bottleneck = nn.ModuleList([_SpectralBlock(c3) for _ in range(bottleneck)])
        self.up = nn.ModuleList([
            nn.Sequential(_conv3x3(c3, 4 * c2), nn.PixelShuffle(2)),
            nn.Sequential(_conv3x3(c2, 4 * c1), nn.PixelShuffle(2)),
            nn.Sequential(_conv3x3(c1, 4 * c0), nn.PixelShuffle(2)),
        ])
        self.reduce = nn.ModuleList([_conv1x1(2 * c2, c2), _conv1x1(2 * c1, c1), _conv1x1(2 * c0, c0)])
        self.dec = nn.ModuleList([
            nn.ModuleList([_SpectralBlock(c3) for _ in range(dec_blocks[0])]),
            nn.ModuleList([_SpectralBlock(c2) for _ in range(dec_blocks[1])]),
            nn.ModuleList([_SpectralBlock(c1) for _ in range(dec_blocks[2])]),
            nn.ModuleList([_SpectralBlock(c0) for _ in range(dec_blocks[3])]),
        ])
        if task == "sr":

            self.tail = None
            self.up2 = _FixedUp2(1)
            self.hr_in = nn.Sequential(_conv3x3(c0, 4 * hr_channels), nn.PixelShuffle(2))
            self.hr_blocks = nn.ModuleList([_HRBlock(hr_channels) for _ in range(hr_blocks)])
            self.hr_tail = nn.Sequential(_conv3x3(hr_channels, hr_channels), nn.GELU(),
                                         _conv1x1(hr_channels, 1))
        else:
            self.tail = nn.Sequential(_conv3x3(c0, c0), nn.GELU(), _conv1x1(c0, 1))
            self.up2 = None
            self.hr_in = None
            self.hr_blocks = None
            self.hr_tail = None

        if self.hr_tail is not None:
            nn.init.zeros_(self.hr_tail[-1].weight)
            nn.init.zeros_(self.hr_tail[-1].bias)
        if self.tail is not None:
            nn.init.zeros_(self.tail[-1].weight)
            nn.init.zeros_(self.tail[-1].bias)

    def _pyramid(self, lq):
        guides = [lq]
        for _ in range(3):
            guides.append(F.avg_pool2d(guides[-1], 2))
        agree = _cross_frequency_agreement(lq)
        agrees = [agree]
        for guide in guides[1:]:
            agrees.append(F.avg_pool2d(agrees[-1], 2))
        return guides, agrees

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != 1:
            raise ValueError("G4_3 expects NCHW input with 1 channel")
        guides, agrees = self._pyramid(lq)
        x = self.stem(lq)
        skips = []
        for level in range(3):
            for blk in self.enc[level]:
                x = blk(x, guides[level], agrees[level])
            skips.append(x)
            x = self.down[level](F.avg_pool2d(x, 2))
        for blk in self.enc[3]:
            x = blk(x, guides[3], agrees[3])
        for blk in self.bottleneck:
            x = blk(x, guides[3], agrees[3])
        for blk in self.dec[0]:
            x = blk(x, guides[3], agrees[3])
        for level in range(3):
            x = self.up[level](x)
            x = self.reduce[level](torch.cat([x, skips[2 - level]], dim=1))
            for blk in self.dec[level + 1]:
                x = blk(x, guides[2 - level], agrees[2 - level])
        if self.task == "denoise":
            return lq + self.tail(x)
        hr = self.hr_in(x)
        for blk in self.hr_blocks:
            hr = blk(hr)
        return self.up2(lq) + self.hr_tail(hr)
