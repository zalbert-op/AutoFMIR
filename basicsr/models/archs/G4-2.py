import math
import torch
from torch import nn
from torch.nn import functional as F

def _small_init(conv, gain=0.02):
    with torch.no_grad():
        conv.weight.mul_(gain)
        if conv.bias is not None:
            conv.bias.zero_()

def _gn(channels):
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)

def _down(x, h, w):
    if x.shape[-2] == h and x.shape[-1] == w:
        return x
    return F.interpolate(x, size=(h, w), mode="area")

def _up(x, h, w):
    if x.shape[-2] == h and x.shape[-1] == w:
        return x
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

def _match(z, h, w):
    z = z[..., :h, :w]
    if z.shape[-2] < h or z.shape[-1] < w:
        z = F.pad(z, (0, w - z.shape[-1], 0, h - z.shape[-2]), mode="replicate")
    return z

def _haar(x):
    ph, pw = x.shape[-2] % 2, x.shape[-1] % 2
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    return ((a + b + c + d) * 0.5, (a + b - c - d) * 0.5,
            (a - b + c - d) * 0.5, (a - b - c + d) * 0.5)

def _ihaar(ll, lh, hl, hh, height=None, width=None):
    if not (ll.shape == lh.shape == hl.shape == hh.shape):
        raise ValueError("All Haar subbands must have identical shapes")

    a = (ll + lh + hl + hh) * 0.5
    b = (ll + lh - hl - hh) * 0.5
    c = (ll - lh + hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5

    top = torch.stack((a, b), dim=-1).flatten(-2)
    bottom = torch.stack((c, d), dim=-1).flatten(-2)
    restored = torch.stack((top, bottom), dim=-2).flatten(-3, -2)
    if height is not None or width is not None:
        restored = restored[..., :height, :width]
    return restored

def _gauss_logits(ks, sigma):
    axis = torch.arange(ks, dtype=torch.float32) - (ks - 1) / 2.0
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    profile = torch.exp(-(yy ** 2 + xx ** 2) / (2.0 * sigma ** 2))
    return torch.log(profile / profile.sum() + 1e-12)

class FiLM(nn.Module):

    def __init__(self, channels, ctx_dim):
        super().__init__()
        self.to_gamma = nn.Linear(ctx_dim, channels)
        self.to_beta = nn.Linear(ctx_dim, channels)

        nn.init.normal_(self.to_gamma.weight, std=0.01)
        nn.init.zeros_(self.to_gamma.bias)
        nn.init.normal_(self.to_beta.weight, std=0.01)
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, ctx):
        gamma = 1.0 + 0.9 * torch.tanh(self.to_gamma(ctx))
        beta = self.to_beta(ctx)
        return gamma[..., None, None], beta[..., None, None]

class ResBlock(nn.Module):

    def __init__(self, channels, ctx_dim):
        super().__init__()
        self.norm = _gn(channels)
        self.film = FiLM(channels, ctx_dim)
        self.gain = nn.Parameter(torch.tensor(-0.6))

    def emit(self, delta, ctx):
        gamma, beta = self.film(ctx)
        return torch.sigmoid(self.gain) * (gamma * delta + beta)

class BandSplitBlock(ResBlock):

    def __init__(self, channels, ctx_dim, mult=2):
        super().__init__(channels, ctx_dim)
        self.mix = nn.Conv2d(4 * channels, channels * mult, 1)
        self.dw = nn.Conv2d(channels * mult, channels * mult, 3, padding=1, groups=channels * mult)
        self.proj = nn.Conv2d(channels * mult, 4 * channels, 1)

        _small_init(self.proj)

    def forward(self, x, ctx):
        ll, lh, hl, hh = _haar(self.norm(x))
        z = self.mix(torch.cat((ll, lh, hl, hh), dim=1))
        bands = self.proj(F.gelu(self.dw(z))).chunk(4, dim=1)
        z = _ihaar(*bands, height=x.shape[-2], width=x.shape[-1])
        return x + self.emit(z, ctx)

class OrientedBlock(ResBlock):

    def __init__(self, channels, ctx_dim):
        super().__init__(channels, ctx_dim)
        self.axis_h = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels)
        self.axis_v = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels)
        self.dil_a = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels)
        self.dil_b = nn.Conv2d(channels, channels, 3, padding=3, dilation=3, groups=channels)
        self.mix = nn.Conv2d(4 * channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x, ctx):
        h = self.norm(x)
        z = torch.cat([self.axis_h(h), self.axis_v(h), self.dil_a(h), self.dil_b(h)], dim=1)
        z = self.proj(F.gelu(self.mix(z)))
        return x + self.emit(z, ctx)

class DilatedContext(ResBlock):

    def __init__(self, channels, ctx_dim, rates=(1, 2, 4, 8)):
        super().__init__(channels, ctx_dim)
        self.rates = tuple(rates)
        self.banks = nn.ModuleList(
            nn.Conv2d(channels, channels, 3, padding=r, dilation=r, groups=channels) for r in self.rates)
        self.mix = nn.Conv2d(len(self.rates) * channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x, ctx):
        h = self.norm(x)
        z = self.proj(F.gelu(self.mix(torch.cat([b(h) for b in self.banks], dim=1))))
        return x + self.emit(z, ctx)

class GatedFFN(ResBlock):

    def __init__(self, channels, ctx_dim, mult=3):
        super().__init__(channels, ctx_dim)
        self.fc1 = nn.Conv2d(channels, channels * mult, 1)
        self.dw = nn.Conv2d(channels * mult, channels * mult, 3, padding=1, groups=channels * mult)
        self.fc2 = nn.Conv2d(channels * mult, 2 * channels, 1)

    def forward(self, x, ctx):
        z = self.fc2(F.gelu(self.dw(self.fc1(self.norm(x)))))
        gate, value = z.chunk(2, dim=1)
        return x + self.emit(value * torch.sigmoid(gate), ctx)

class RelativePositionBias(nn.Module):

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.alpha = nn.Parameter(torch.full((2,), -2.0))

    def forward(self, length, axis):
        pos = torch.arange(length, dtype=torch.float32, device=self.alpha.device)
        delta = pos.view(-1, 1) - pos.view(1, -1)
        decay = F.softplus(self.alpha[axis])
        saturated = torch.sign(delta) * (1.0 - torch.exp(-decay * delta.abs()))
        zero = torch.zeros_like(saturated)
        feats = torch.stack([saturated, zero], dim=-1) if axis == 0 else torch.stack([zero, saturated], dim=-1)
        return self.net(feats).squeeze(-1)

class AxialAttention(ResBlock):

    def __init__(self, channels, ctx_dim, heads=8):
        super().__init__(channels, ctx_dim)
        if channels % heads:
            heads = 1
        self.heads = heads
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.rpb = RelativePositionBias()

    def _attend(self, qkv, bias):

        n, _, length = qkv.shape
        ch = qkv.shape[1] // 3
        q, k, v = qkv.chunk(3, dim=1)
        d = ch // self.heads
        q = q.view(n, self.heads, d, length).transpose(-1, -2)
        k = k.view(n, self.heads, d, length)
        v = v.view(n, self.heads, d, length).transpose(-1, -2)
        att = torch.softmax(torch.matmul(q, k) * (d ** -0.5) + bias, dim=-1)
        return torch.matmul(att, v).transpose(-1, -2).reshape(n, ch, length)

    def forward(self, x, ctx):
        h = self.norm(x)
        b, c, height, width = h.shape
        qkv = self.qkv(h)

        row = self._attend(qkv.view(b, 3 * c, height, width).permute(0, 2, 1, 3).reshape(b * height, 3 * c, width),
                           self.rpb(width, 0).to(qkv.dtype))
        row = row.view(b, height, c, width).permute(0, 2, 1, 3)

        col = self._attend(qkv.view(b, 3 * c, height, width).permute(0, 3, 1, 2).reshape(b * width, 3 * c, height),
                           self.rpb(height, 1).to(qkv.dtype))
        col = col.view(b, width, c, height).permute(0, 2, 3, 1)
        return x + self.emit(self.proj(F.gelu(row + col)), ctx)

class LocalScaleEstimator(nn.Module):

    def __init__(self, width=192):
        super().__init__()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        dia = torch.tensor([[1.0, 0.0, 1.0], [0.0, -4.0, 0.0], [1.0, 0.0, 1.0]])
        chk = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]).view(1, 1, 2, 2)
        self.register_buffer("lap", lap.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("dia", dia.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("chk", chk, persistent=False)
        self.body = nn.Sequential(
            nn.Conv2d(8, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 1), nn.GELU(),
        )
        self.scale_head = nn.Conv2d(width, 1, 1)
        self.weight_head = nn.Conv2d(width, 1, 1)

        _small_init(self.weight_head)

    @staticmethod
    def _box(x, k):
        return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)

    def forward(self, y):
        mean_wide = self._box(y, 7)
        mean_near = self._box(y, 3)

        y_pad = F.pad(y, (0, 1, 0, 1), mode="replicate")
        probes = [F.conv2d(y, self.lap, padding=1), F.conv2d(y, self.dia, padding=1),
                  F.conv2d(y_pad, self.chk, padding=0)]
        energies = [torch.sqrt(self._box(p * p, 5) + 1e-6) for p in probes]
        dev = self._box(torch.abs(y - mean_wide), 5)
        feats = torch.cat([y, mean_wide, mean_near - mean_wide, dev, torch.abs(y - mean_wide)] + energies, dim=1)
        z = self.body(feats)

        lap = F.conv2d(y, self.lap, padding=1)
        var_proxy = self._box(lap * lap, 5) / 20.0
        scale2 = (var_proxy + 1e-6) * (1.0 + 0.5 * torch.tanh(self.scale_head(z)))
        weight = torch.sigmoid(self.weight_head(z))
        return z, weight, scale2

class DebiasedStructureTensor(nn.Module):

    def __init__(self, radius=5):
        super().__init__()
        sobel = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]]) / 16.0
        self.radius = int(radius)
        self.register_buffer("kx", sobel.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("ky", sobel.t().contiguous().view(1, 1, 3, 3), persistent=False)
        self.register_buffer("vx", (sobel.view(1, 1, 3, 3) ** 2).sum().view(1), persistent=False)
        self.register_buffer("vy", (sobel.t().contiguous().view(1, 1, 3, 3) ** 2).sum().view(1), persistent=False)

    def forward(self, x, scale2):
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        k = self.radius
        sxx = F.avg_pool2d(gx * gx - self.vx * scale2, k, 1, k // 2, count_include_pad=False)
        syy = F.avg_pool2d(gy * gy - self.vy * scale2, k, 1, k // 2, count_include_pad=False)
        sxy = F.avg_pool2d(gx * gy, k, 1, k // 2, count_include_pad=False)
        trace = sxx + syy

        disc = torch.sqrt(torch.clamp(trace * trace * 0.25 - (sxx * syy - sxy * sxy), min=1e-12))
        e_max = trace * 0.5 + disc
        e_min = trace * 0.5 - disc

        e_min_r = torch.clamp(e_min, min=0.0)
        e_max_r = torch.clamp(e_max + e_min, min=0.0) - e_min_r

        contrast = (e_max_r - e_min_r) / (e_max_r + e_min_r + 1e-8)

        energy = torch.clamp(trace, min=0.0)
        floor = math.sqrt(2.0 / (k * k)) * self.vx * scale2
        significance = energy / (energy + 6.0 * floor + 1e-12)
        coherence = contrast * significance
        orientation = 0.5 * torch.atan2(2.0 * sxy, sxx - syy)
        return orientation, coherence.clamp(0.0, 1.0)

class AcquisitionOperator(nn.Module):

    def __init__(self, scale, ks):
        super().__init__()
        self.scale = int(scale)
        self.ks = int(ks)
        self.pad = self.ks // 2

        target = max(0.35, 0.5 * self.scale) - 0.3
        init = math.log(math.expm1(max(target, 1e-3)))

        self.log_sigma = nn.Parameter(torch.tensor([init, init - 0.35]))
        self.theta = nn.Parameter(torch.tensor(0.25))
        self.shift = nn.Parameter(torch.zeros(2))

    def kernel(self):
        axis = torch.arange(self.ks, dtype=torch.float32, device=self.log_sigma.device)
        axis = axis - (self.ks - 1) / 2.0
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        xx = xx - torch.tanh(self.shift[0])
        yy = yy - torch.tanh(self.shift[1])
        ca, sa = torch.cos(self.theta), torch.sin(self.theta)
        u = ca * xx + sa * yy
        v = -sa * xx + ca * yy
        sx = F.softplus(self.log_sigma[0]) + 0.3
        sy = F.softplus(self.log_sigma[1]) + 0.3
        logits = -(u * u) / (2.0 * sx * sx) - (v * v) / (2.0 * sy * sy)
        return torch.softmax(logits.reshape(-1), dim=0).view(1, 1, self.ks, self.ks)

    def forward_map(self, x):
        return F.conv2d(x, self.kernel(), stride=self.scale, padding=self.pad)

    def adjoint(self, y, height, width):
        out_h = (y.shape[-2] - 1) * self.scale - 2 * self.pad + self.ks
        out_w = (y.shape[-1] - 1) * self.scale - 2 * self.pad + self.ks
        out_h, out_w = min(out_h, height), min(out_w, width)
        pad_h, pad_w = height - out_h, width - out_w
        if not 0 <= pad_h < max(1, self.scale) or not 0 <= pad_w < max(1, self.scale):
            raise ValueError("Adjoint output_padding out of range; check kernel/stride/padding")
        return F.conv_transpose2d(y, self.kernel(), stride=self.scale, padding=self.pad,
                                  output_padding=(pad_h, pad_w))

    def _block(self, z, h, w):
        b, c = z.shape[:2]
        s = self.scale
        return z.reshape(b, c, s, h, s, w).sum(dim=(2, 4))

    def _unfold(self, z, h, w):
        b, c = z.shape[:2]
        s = self.scale
        return z[:, :, None, :, None, :].expand(b, c, s, h, s, w).reshape(b, c, s * h, s * w)

    def inverse(self, y, height, width, lam):
        b, _, h, w = y.shape
        s2 = self.scale * self.scale
        ks = min(self.ks, min(height, width))
        ks = max(1, ks - 1 if ks % 2 == 0 else ks)
        kernel = self.kernel().float()
        if ks < self.ks:

            start = (self.ks - ks) // 2
            kernel = kernel[:, :, start:start + ks, start:start + ks]
            kernel = kernel / kernel.sum().clamp_min(1e-8)

        flipped = torch.flip(kernel[0, 0], dims=(0, 1))
        padded = F.pad(flipped, (0, width - ks, 0, height - ks))
        fk = torch.fft.fft2(torch.roll(padded, shifts=(-(ks // 2), -(ks // 2)), dims=(0, 1)))
        fk = fk.view(1, 1, height, width)
        low = y.float()
        spec_low = torch.fft.fft2(low)
        power = self._block(fk.conj() * fk, h, w).expand(b, -1, -1, -1)

        ratio = s2 * spec_low / (power + lam.float().view(-1, 1, 1, 1) * s2 + 1e-8)
        return torch.fft.ifft2(fk.conj() * self._unfold(ratio, h, w)).real

class DownProject(nn.Module):

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mix = nn.Conv2d(in_ch, out_ch, 1)
        self.dw = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1, groups=out_ch)

    def forward(self, x):
        return F.gelu(self.dw(self.mix(x)))

class CrossScaleGuide(nn.Module):

    def __init__(self, in_ch, out_ch, steps):
        super().__init__()
        layers = []
        for index in range(steps):
            layers.append(DownProject(in_ch if index == 0 else out_ch, out_ch))
        self.proj = nn.Sequential(*layers)
        self.gate = nn.Sequential(nn.Conv2d(out_ch, 16, 1), nn.GELU(), nn.Conv2d(16, out_ch, 1))
        _small_init(self.gate[-1])

    def forward(self, x, height, width):
        projected = _match(self.proj(x), height, width)
        return torch.sigmoid(self.gate(projected)) * projected

class PriorEncoder(nn.Module):

    def __init__(self, in_ch, widths, ctx_dim):
        super().__init__()
        c0, c1, c2 = widths
        self.stem = nn.Conv2d(in_ch, c0, 3, padding=1)
        self.b0 = nn.ModuleList([BandSplitBlock(c0, ctx_dim), OrientedBlock(c0, ctx_dim),
                                 GatedFFN(c0, ctx_dim)])
        self.down1 = nn.Conv2d(c0, c1, 3, padding=1)
        self.b1 = nn.ModuleList([OrientedBlock(c1, ctx_dim), GatedFFN(c1, ctx_dim),
                                 GatedFFN(c1, ctx_dim), DilatedContext(c1, ctx_dim)])
        self.down2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.b2 = nn.ModuleList([BandSplitBlock(c2, ctx_dim), OrientedBlock(c2, ctx_dim),
                                 GatedFFN(c2, ctx_dim), AxialAttention(c2, ctx_dim),
                                 GatedFFN(c2, ctx_dim), DilatedContext(c2, ctx_dim)])
        self.guide_01 = CrossScaleGuide(c0, c1, 1)
        self.guide_02 = CrossScaleGuide(c0, c2, 2)
        self.guide_12 = CrossScaleGuide(c1, c2, 1)

    def forward(self, x, ctx):
        h, w = x.shape[-2:]
        h1, w1 = max(1, h // 2), max(1, w // 2)
        h2, w2 = max(1, h // 4), max(1, w // 4)
        f0 = self.stem(x)
        for blk in self.b0:
            f0 = blk(f0, ctx)
        f1 = self.down1(_down(f0, h1, w1))
        f1 = f1 + self.guide_01(f0, h1, w1)
        for blk in self.b1:
            f1 = blk(f1, ctx)
        f2 = self.down2(_down(f1, h2, w2))
        f2 = f2 + self.guide_02(f0, h2, w2) + self.guide_12(f1, h2, w2)
        for blk in self.b2:
            f2 = blk(f2, ctx)
        return f0, f1, f2

class ScalarGenerator(nn.Module):

    def __init__(self, channels, init=0.5):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, 3, 1), nn.ReLU(), nn.Conv2d(3, 1, 1))
        _small_init(self.body[-1])
        with torch.no_grad():
            self.body[-1].bias.fill_(math.log(init / (1.0 - init)))

            self.body[0].bias.fill_(1.0)

    def forward(self, z):
        pooled = torch.tanh(F.adaptive_avg_pool2d(z, 1))
        return torch.sigmoid(self.body(pooled))

class Updater(nn.Module):

    def __init__(self, in_ch, feat_ch, width, scale, ctx_dim):
        super().__init__()
        self.scale = int(scale)
        self.inp = nn.Conv2d(in_ch + feat_ch, width, 1)
        self.blocks = nn.ModuleList([OrientedBlock(width, ctx_dim), GatedFFN(width, ctx_dim),
                                     DilatedContext(width, ctx_dim, rates=(1, 2, 4))])
        self.head = nn.Conv2d(width, self.scale * self.scale, 1)
        self.gate = nn.Conv2d(width, 1, 1)
        _small_init(self.head)

    def forward(self, innov, feats, ctx):
        z = self.inp(torch.cat([innov, *feats], dim=1))
        for blk in self.blocks:
            z = blk(z, ctx)
        corr = F.pixel_shuffle(self.head(z), self.scale)
        return corr, torch.sigmoid(self.gate(z))

class DetailSynthesizer(nn.Module):

    def __init__(self, feat_ch, width, scale, ctx_dim, ks=7, n_orient=8, bands=3):
        super().__init__()
        self.scale = int(scale)
        self.ks = int(ks)
        self.pad = self.ks // 2
        self.n_orient = int(n_orient)
        self.inp = nn.Conv2d(feat_ch + 2, width, 1)
        self.blocks = nn.ModuleList([GatedFFN(width, ctx_dim), OrientedBlock(width, ctx_dim),
                                     GatedFFN(width, ctx_dim)])
        self.head = nn.Conv2d(width, self.scale * self.scale, 1)

        self.band_count = int(bands)
        base = max(0.7, 0.6 * self.scale)
        factors = (0.55, 0.85, 1.20, 1.55)[:self.band_count]
        self.lowpass_logits = nn.Parameter(torch.stack(
            [_gauss_logits(self.ks, base * f) for f in factors], dim=0))
        self.band_mix = nn.Sequential(nn.Conv2d(2, 16, 1), nn.GELU(), nn.Conv2d(16, self.band_count, 1))
        _small_init(self.band_mix[-1])
        self.sharpness = nn.Parameter(torch.tensor(1.0))
        self.amp = nn.Linear(ctx_dim, 1)
        _small_init(self.head)

    def _rotate(self, kernel, angle):

        axis = torch.arange(self.ks, dtype=kernel.dtype, device=kernel.device) - (self.ks - 1) / 2.0
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        ca, sa = torch.cos(angle), torch.sin(angle)
        xr = ca * xx + sa * yy
        yr = -sa * xx + ca * yy
        norm = max(self.ks - 1, 1)
        gx = (xr + (self.ks - 1) / 2.0) / norm * 2.0 - 1.0
        gy = (yr + (self.ks - 1) / 2.0) / norm * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        out = F.grid_sample(kernel.view(1, 1, self.ks, self.ks), grid, mode="bilinear",
                            padding_mode="border", align_corners=True)
        return out.view(self.ks, self.ks)

    def _highpass(self, x, angle, band):
        rotated = self._rotate(self.lowpass_logits[band].view(self.ks, self.ks), angle)
        low = torch.softmax(rotated.view(-1), dim=0).view(1, 1, self.ks, self.ks)

        delta = torch.zeros_like(low)
        delta[0, 0, self.ks // 2, self.ks // 2] = 1.0
        return F.conv2d(x, delta - low, padding=self.pad)

    def forward(self, feats, x_hr, ctx, orientation, coherence, scale2_hr, gate):
        h, w = x_hr.shape[-2:]
        lr = _down(x_hr, max(1, h // self.scale), max(1, w // self.scale))
        cond = torch.cat([_up(coherence, *lr.shape[-2:]), _up(scale2_hr, *lr.shape[-2:])], dim=1)
        z = self.inp(torch.cat([*feats, cond], dim=1))
        for blk in self.blocks:
            z = blk(z, ctx)
        coarse = F.pixel_shuffle(self.head(z), self.scale)
        coarse = coarse[..., :h, :w]
        angles = torch.arange(self.n_orient, dtype=x_hr.dtype, device=x_hr.device) * (3.14159265 / self.n_orient)
        responses = torch.stack([torch.stack([self._highpass(coarse, a, k) for a in angles], dim=1)
                                 for k in range(self.band_count)], dim=1)

        ori = orientation.unsqueeze(1)
        weight = torch.cos(2.0 * (ori - angles.view(1, -1, 1, 1, 1)))

        weight = torch.softmax(F.softplus(self.sharpness) * (coherence.unsqueeze(1) + 1e-3) * weight,
                               dim=1)
        descriptor = torch.cat([coherence, torch.log1p(scale2_hr.clamp_min(0.0))], dim=1)
        band_weight = torch.softmax(self.band_mix(descriptor), dim=1).unsqueeze(2)
        detail = (band_weight.unsqueeze(2) * weight.unsqueeze(1) * responses).sum(dim=(1, 2))
        amplitude = torch.tanh(self.amp(ctx)).view(-1, 1, 1, 1) + 0.25
        return detail * amplitude * gate

class G4_2(nn.Module):
    def __init__(self, task, scale, in_channels, out_channels,
                 widths=(256, 448, 640), stat_width=192, updater_width=256,
                 detail_width=320, ctx_dim=256, rounds=2, detail_ks=7, detail_orientations=8,
                 detail_bands=3, tensor_radius=5):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError("task must be 'denoise' or 'sr'")
        if task == "denoise" and scale != 1:
            raise ValueError("denoise requires scale=1")
        if task == "sr" and scale not in (2, 4):
            raise ValueError("sr supports scale in {2, 4}")
        if in_channels != out_channels:
            raise ValueError("G4_2 restores the same channel count it receives")
        if min(widths) < 8 or stat_width < 8 or updater_width < 8 or detail_width < 8:
            raise ValueError("Channel widths must be at least 8")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        if tuple(widths) != tuple(sorted(widths)) or len(set(widths)) != 3:
            raise ValueError("widths must be three increasing values (LR, LR/2, LR/4)")
        self.task, self.scale, self.in_channels, self.out_channels = task, int(scale), in_channels, out_channels
        self.rounds = int(rounds)
        self.tensor = DebiasedStructureTensor(tensor_radius)
        self.stats = LocalScaleEstimator(stat_width)
        self.prior = PriorEncoder(1 + stat_width, tuple(widths), ctx_dim)
        feat_ch = sum(widths)
        self.updater = Updater(1 + 1 + 1 + stat_width, feat_ch, updater_width, self.scale, ctx_dim)
        self.detail = DetailSynthesizer(feat_ch, detail_width, self.scale, ctx_dim,
                                        ks=detail_ks, n_orient=detail_orientations,
                                        bands=detail_bands)
        self.acq = AcquisitionOperator(self.scale, max(5, 2 * self.scale + 1))
        self.ctx_mlp = nn.Sequential(nn.Linear(1 + stat_width + 8, ctx_dim), nn.GELU(),
                                     nn.Linear(ctx_dim, ctx_dim))
        self.task_mlp = nn.Sequential(nn.Linear(8, ctx_dim), nn.GELU(), nn.Linear(ctx_dim, ctx_dim))
        self.task_embed = nn.Parameter(torch.zeros(1, ctx_dim))
        self.round_embed = nn.Parameter(torch.zeros(self.rounds, ctx_dim))

        innov_ch = 3 + stat_width
        self.step_gen = nn.ModuleList([ScalarGenerator(innov_ch) for _ in range(self.rounds)])
        self.final_gen = ScalarGenerator(innov_ch)
        self.lam_reg = nn.Parameter(torch.full((self.rounds,), -1.0))
        self.lam_final_reg = nn.Parameter(torch.tensor(-1.0))
        self.damp = nn.Parameter(torch.tensor(-2.0))
        self.dc_proj = nn.Conv2d(1, 1, 1)

        nn.init.zeros_(self.dc_proj.bias)

        index = 0 if task == "denoise" else (1 if self.scale == 2 else 2)
        self.register_buffer("task_onehot", F.one_hot(torch.tensor(index), 8).float(), persistent=False)
        if in_channels == 1:
            self.lift = None
            self.expand = None
        else:
            self.lift = nn.Conv2d(in_channels, 1, 1)
            self.expand = nn.Conv2d(1, in_channels, 1)

    def _conditioning(self, y, stat_feat):
        pooled = F.adaptive_avg_pool2d(torch.cat([y, stat_feat], dim=1), 1).flatten(1)
        embed = self.task_embed + self.task_mlp(self.task_onehot.expand(pooled.shape[0], -1))
        return self.ctx_mlp(torch.cat([pooled, self.task_onehot.expand(pooled.shape[0], -1)], dim=1)) + embed

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != self.in_channels:
            raise ValueError("Expected NCHW input with the declared channel count")
        y = lq if self.lift is None else self.lift(lq)
        b, _, h, w = y.shape
        hr_h, hr_w = h * self.scale, w * self.scale
        base = y if self.scale == 1 else F.interpolate(y, size=(hr_h, hr_w), mode="bicubic",
                                                       align_corners=False)
        stat_feat, reliability, scale2 = self.stats(y)
        ctx = self._conditioning(y, stat_feat)
        f0, f1, f2 = self.prior(torch.cat([y, stat_feat], dim=1), ctx)
        feats_lr = [_up(f0, h, w), _up(f1, h, w), _up(f2, h, w)]

        corr = torch.zeros_like(base)
        for k in range(self.rounds):
            obs = self.acq.forward_map(base + corr)
            resid = reliability * (y - obs)
            innov = torch.cat([resid, obs, y, stat_feat], dim=1)

            lam = (F.softplus(self.lam_reg[k]) + 0.02).reshape(1)
            lam = lam * (1.0 + F.softplus(self.damp) * (1.0 - reliability.mean()))
            dc = self.dc_proj(self.acq.inverse(resid, hr_h, hr_w, lam.expand(resid.shape[0])))
            upd, gate = self.updater(innov, feats_lr, ctx + self.round_embed[k])

            corr = corr + self.step_gen[k](innov) * _up(gate, hr_h, hr_w) * dc + upd
        x = base + corr

        scale2_hr = _up(scale2, hr_h, hr_w)
        orientation, coherence = self.tensor(x, scale2_hr)
        gate_in = _up(reliability, hr_h, hr_w)
        detail = self.detail(feats_lr, x, ctx, orientation, coherence, scale2_hr, gate_in)
        x = x + detail

        obs = self.acq.forward_map(x)
        resid = reliability * (y - obs)
        innov = torch.cat([resid, obs, y, stat_feat], dim=1)
        lam = (F.softplus(self.lam_final_reg) + 0.02).reshape(1)
        x = x + self.final_gen(innov) * self.acq.inverse(resid, hr_h, hr_w, lam.expand(resid.shape[0]))
        if self.expand is None:
            return {"pred": x}
        carrier = lq if self.scale == 1 else F.interpolate(lq, size=(hr_h, hr_w), mode="bicubic",
                                                           align_corners=False)
        return {"pred": carrier + self.expand(x - base)}

class G4_2Warp(torch.nn.Module):

    def __init__(self, **kwargs):
        super().__init__()
        self.core = G4_2(**kwargs)

    def forward(self, x):
        y = self.core(x)
        if isinstance(y, dict):
            y = y['pred'] if 'pred' in y else y[next(iter(y))]
        elif isinstance(y, (tuple, list)):
            y = y[0]
        return y
