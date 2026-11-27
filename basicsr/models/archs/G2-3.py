import torch
from torch import nn
from torch.nn import functional as F

def _cubic(d):
    a = abs(float(d))
    if a < 1.0:
        return 1.5 * a ** 3 - 2.5 * a ** 2 + 1.0
    if a < 2.0:
        return -0.5 * a ** 3 + 2.5 * a ** 2 - 4.0 * a + 2.0
    return 0.0

def _upsample_kernel():
    taps = [3.5, 2.5, 1.5, 0.5, -0.5, -1.5, -2.5, -3.5]
    one = torch.tensor([0.5 * _cubic(0.5 * t) for t in taps], dtype=torch.float32)
    one = one / one.sum()
    return one[:, None] * one[None, :]

def _fold_replicate_padding(z, height, width):
    out = z[:, :, 3:3 + height, 3:3 + width].clone()
    out[:, :, :1, :] = out[:, :, :1, :] + z[:, :, :3, 3:3 + width].sum(dim=2, keepdim=True)
    out[:, :, -1:, :] = out[:, :, -1:, :] + z[:, :, 3 + height:, 3:3 + width].sum(dim=2, keepdim=True)
    out[:, :, :, :1] = out[:, :, :, :1] + z[:, :, 3:3 + height, :3].sum(dim=3, keepdim=True)
    out[:, :, :, -1:] = out[:, :, :, -1:] + z[:, :, 3:3 + height, 3 + width:].sum(dim=3, keepdim=True)
    out[:, :, :1, :1] = out[:, :, :1, :1] + z[:, :, :3, :3].sum(dim=(2, 3), keepdim=True)
    out[:, :, :1, -1:] = out[:, :, :1, -1:] + z[:, :, :3, 3 + width:].sum(dim=(2, 3), keepdim=True)
    out[:, :, -1:, :1] = out[:, :, -1:, :1] + z[:, :, 3 + height:, :3].sum(dim=(2, 3), keepdim=True)
    out[:, :, -1:, -1:] = out[:, :, -1:, -1:] + z[:, :, 3 + height:, 3 + width:].sum(dim=(2, 3), keepdim=True)
    return out

def _pool_to(x, height, width):
    kernel = (max(1, x.shape[-2] // height), max(1, x.shape[-1] // width))
    return _fit(F.avg_pool2d(x, kernel, stride=kernel), height, width)

def _fit(x, height, width):
    if x.shape[-2:] == (height, width):
        return x
    if x.shape[-2] > height or x.shape[-1] > width:
        x = x[..., :height, :width]
    pad = (0, width - x.shape[-1], 0, height - x.shape[-2])
    return F.pad(x, pad, mode="replicate") if any(pad) else x

class _ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.gelu(self.conv1(x)))

class _Stack(nn.Module):
    def __init__(self, channels, blocks):
        super().__init__()
        self.blocks = nn.ModuleList([_ResBlock(channels) for _ in range(blocks)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

class _FusionBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.fuse = nn.Conv2d(2 * channels, channels, 3, padding=1)
        self.block = _ResBlock(channels)

    def forward(self, x, coarse):
        return x + self.block(F.gelu(self.fuse(torch.cat([x, coarse], dim=1))))

class _FusionStack(nn.Module):
    def __init__(self, channels, blocks):
        super().__init__()
        self.blocks = nn.ModuleList([_FusionBlock(channels) for _ in range(blocks)])

    def forward(self, x, coarse):
        for block in self.blocks:
            x = block(x, coarse)
        return x

class _CrossScaleNonLocal(nn.Module):

    def __init__(self, channels, gallery_channels, match_channels=64, radius=3):
        super().__init__()
        self.radius = int(radius)
        self.match_channels = int(match_channels)
        self.query = nn.Conv2d(channels, match_channels, 1)
        self.key = nn.ModuleList([nn.Conv2d(c, match_channels, 1) for c in gallery_channels])
        self.value = nn.ModuleList([nn.Conv2d(c, match_channels, 1) for c in gallery_channels])
        self.project = nn.Sequential(nn.Conv2d(match_channels, 2 * match_channels, 3, padding=1),
                                     nn.GELU(),
                                     nn.Conv2d(2 * match_channels, channels, 3, padding=1))
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, query, galleries):
        b, _, h, w = query.shape
        window = 2 * self.radius + 1
        q = self.query(query).flatten(2).unsqueeze(2)
        logits, values = [], []
        for gallery, key, value in zip(galleries, self.key, self.value):
            k = F.unfold(key(_fit(gallery, h, w)), window, padding=self.radius)
            v = F.unfold(value(_fit(gallery, h, w)), window, padding=self.radius)
            k = k.view(b, self.match_channels, window * window, h * w)
            v = v.view(b, self.match_channels, window * window, h * w)
            logits.append((q * k).sum(dim=1) / (self.match_channels ** 0.5))
            values.append(v)
        attention = torch.softmax(torch.cat(logits, dim=1), dim=1)
        chunks = attention.split(window * window, dim=1)
        pooled = sum((chunk.unsqueeze(1) * value).sum(dim=2)
                     for chunk, value in zip(chunks, values))
        out = self.project(pooled.view(b, self.match_channels, h, w))
        return query + self.scale * out

class _DeformableAlign(nn.Module):

    def __init__(self, channels, match_channels=64, window=5):
        super().__init__()
        self.window = int(window)
        self.radius = self.window // 2
        self.taps = 9
        taps_y, taps_x = torch.meshgrid(torch.arange(3) - 1, torch.arange(3) - 1, indexing="ij")
        self.register_buffer("tap_y", taps_y.flatten().float())
        self.register_buffer("tap_x", taps_x.flatten().float())
        self.source = nn.Conv2d(channels, match_channels, 1)
        self.reference = nn.Conv2d(channels, match_channels, 1)
        self.offset = nn.Sequential(nn.Conv2d(2 * match_channels, 2 * match_channels, 3, padding=1),
                                    nn.GELU(),
                                    nn.Conv2d(2 * match_channels, 2 * self.taps, 3, padding=1))
        self.mask = nn.Sequential(nn.Conv2d(2 * match_channels, 2 * match_channels, 3, padding=1),
                                  nn.GELU(),
                                  nn.Conv2d(2 * match_channels, self.taps, 3, padding=1))
        self.project = nn.Conv2d(match_channels, channels, 1)

        nn.init.normal_(self.offset[-1].weight, std=1e-3)
        nn.init.zeros_(self.offset[-1].bias)

    def _weights(self, offset, mask):
        b, _, h, w = offset.shape
        cells = self.window * self.window
        dy, dx = offset[:, :self.taps], offset[:, self.taps:]
        ty = dy + self.tap_y.view(1, -1, 1, 1)
        tx = dx + self.tap_x.view(1, -1, 1, 1)
        base_y, uy = torch.floor(ty), ty - torch.floor(ty)
        base_x, ux = torch.floor(tx), tx - torch.floor(tx)
        total = None
        for oy, ox, weight in ((0, 0, (1 - uy) * (1 - ux)), (0, 1, (1 - uy) * ux),
                               (1, 0, uy * (1 - ux)), (1, 1, uy * ux)):
            index = ((base_y + oy + self.radius) * self.window + (base_x + ox + self.radius))
            index = index.reshape(b, self.taps, h * w).clamp_(0, cells - 1).long()
            onehot = F.one_hot(index, cells).to(weight.dtype)
            contribution = (onehot * (mask * weight).reshape(b, self.taps, h * w, 1)).sum(dim=1)
            total = contribution if total is None else total + contribution
        return total.transpose(1, 2)

    def forward(self, source, reference):
        b, _, h, w = reference.shape
        aligned = _fit(source, h, w)
        pair = torch.cat([self.source(aligned), self.reference(reference)], dim=1)
        offset = torch.tanh(self.offset(pair))
        mask = torch.sigmoid(self.mask(pair))
        window = F.unfold(self.source(aligned), self.window, padding=self.radius)
        window = window.view(b, -1, self.window * self.window, h * w)
        combined = (window * self._weights(offset, mask).unsqueeze(1)).sum(dim=2)
        return self.project(combined.view(b, -1, h, w))

class _ImplicitHead(nn.Module):

    def __init__(self, latent_channels, mixed_channels=128, hidden=1024, depth=3,
                 with_relative=True):
        super().__init__()
        self.mixed_channels = int(mixed_channels)
        self.with_relative = bool(with_relative)
        self.unfold_mix = nn.Conv2d(9 * latent_channels, mixed_channels, 1)

        inputs = mixed_channels + (4 if self.with_relative else 2)
        layers = [nn.Linear(inputs, hidden), nn.GELU()]
        layers += [layer for _ in range(depth - 1)
                   for layer in (nn.Linear(hidden, hidden), nn.GELU())]
        layers.append(nn.Linear(hidden, 1))
        self.mlp = nn.Sequential(*layers)

    def _coordinates(self, out_h, out_w, h, w, device, dtype):
        rows = torch.arange(out_h, dtype=dtype, device=device)
        cols = torch.arange(out_w, dtype=dtype, device=device)
        qy = -1.0 + (2.0 * rows + 1.0) / out_h
        qx = -1.0 + (2.0 * cols + 1.0) / out_w
        ny = torch.clamp(torch.floor((qy + 1.0) * h / 2.0), 0.0, h - 1.0)
        nx = torch.clamp(torch.floor((qx + 1.0) * w / 2.0), 0.0, w - 1.0)
        cell_y = torch.full((out_h, out_w), 2.0 / h, dtype=dtype, device=device)
        cell_x = torch.full((out_h, out_w), 2.0 / w, dtype=dtype, device=device)
        if not self.with_relative:
            return torch.stack([cell_y, cell_x])
        rel_y = (qy - (-1.0 + (2.0 * ny + 1.0) / h))[:, None].expand(out_h, out_w)
        rel_x = (qx - (-1.0 + (2.0 * nx + 1.0) / w))[None, :].expand(out_h, out_w)
        return torch.stack([rel_y, rel_x, cell_y, cell_x])

    def forward(self, latent, out_h, out_w, scale):
        b, c, h, w = latent.shape
        codes = self.unfold_mix(F.unfold(latent, 3, padding=1).view(b, 9 * c, h, w))
        if scale > 1:
            codes = codes.repeat_interleave(scale, dim=-2).repeat_interleave(scale, dim=-1)
        coords = self._coordinates(out_h, out_w, h, w, latent.device, latent.dtype)
        codes = _fit(codes, out_h, out_w)
        query = torch.cat([codes, coords.expand(b, -1, -1, -1)], dim=1).flatten(2)
        out = self.mlp(query.transpose(1, 2)).transpose(1, 2)
        return out.view(b, 1, out_h, out_w)

class G2_3(nn.Module):
    def __init__(self, task, scale, in_channels, out_channels, widths=(64, 144, 224, 320),
                 enc_blocks=(4, 6, 8, 6), dec_blocks=(4, 3, 3), latent_channels=32,
                 match_channels=64, radius=3):
        super().__init__()
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G2_3 works on single-channel images")
        if task not in ("denoise", "sr"):
            raise ValueError(f"Unsupported task {task!r}; use 'denoise' or 'sr'")
        if task == "denoise" and scale != 1:
            raise ValueError("Denoising requires scale=1")
        if task == "sr" and scale != 2:
            raise ValueError("G2_3 supports super-resolution with scale=2 only")
        if min(widths) < 16 or min(enc_blocks) < 1 or min(dec_blocks) < 1:
            raise ValueError("widths and block counts must be positive")
        self.task, self.scale = task, scale
        c0, c1, c2, c3 = widths
        self.stem = nn.Conv2d(1, c0, 3, padding=1)
        self.enc0 = _Stack(c0, enc_blocks[0])
        self.enc1 = _Stack(c1, enc_blocks[1])
        self.enc2 = _Stack(c2, enc_blocks[2])
        self.enc3 = _Stack(c3, enc_blocks[3])
        self.dec2 = _FusionStack(c2, dec_blocks[0])
        self.dec1 = _FusionStack(c1, dec_blocks[1])
        self.dec0 = _FusionStack(c0, dec_blocks[2])
        self.down0 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.up0 = nn.ConvTranspose2d(c1, c0, 2, stride=2)
        self.gallery_up = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.cross_scale = _CrossScaleNonLocal(c2, (c1, c2), match_channels, radius)
        self.align32 = _DeformableAlign(c2, match_channels)
        self.align21 = _DeformableAlign(c1, match_channels)
        self.latent = nn.Conv2d(c0, latent_channels, 1)
        self.head = _ImplicitHead(latent_channels, with_relative=scale > 1)
        if scale == 2:
            self.register_buffer("upsample_kernel", (4.0 * _upsample_kernel())[None, None])

    def forward(self, lq):
        if lq.ndim != 4:
            raise ValueError("Expected an NCHW low-quality input")
        h, w = lq.shape[-2:]
        f0 = self.enc0(self.stem(lq))
        f1 = self.enc1(self.down0(f0))
        f2 = self.enc2(self.down1(f1))
        f3 = self.enc3(self.down2(f2))

        finer = _pool_to(f1, *f2.shape[-2:])
        f2 = self.cross_scale(f2, [finer, self.gallery_up(f3)])
        up2 = _fit(self.up2(f3), *f2.shape[-2:])
        d2 = self.dec2(up2, self.align32(up2, f2))
        up1 = _fit(self.up1(d2), *f1.shape[-2:])
        d1 = self.dec1(up1, self.align21(up1, f1))
        up0 = self.up0(d1)
        d0 = self.dec0(up0, _fit(f0, *up0.shape[-2:]))
        out_h, out_w = h * self.scale, w * self.scale
        residual = self.head(self.latent(d0), out_h, out_w, self.scale)
        if self.scale == 2:
            skip = _fold_replicate_padding(F.conv_transpose2d(lq, self.upsample_kernel, stride=2),
                                           out_h, out_w)
        else:
            skip = lq
        return _fit(skip, *residual.shape[-2:]) + residual
