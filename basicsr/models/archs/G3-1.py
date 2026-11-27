import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

def _conv3(x, conv):
    return conv(F.pad(x, (1, 1, 1, 1), mode="replicate"))

def _pad_to_multiple(x, mult):
    h, w = x.shape[-2:]
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, h, w

_PATTERN9 = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]

def _norm_coords(grid, h, w):

    gx = (grid[..., 0] + 0.5) / max(w, 1) * 2.0 - 1.0
    gy = (grid[..., 1] + 0.5) / max(h, 1) * 2.0 - 1.0
    return torch.stack([gx, gy], dim=-1)

def _sr_reassemble(y, d_off, m, groups, dilations, c_g):
    out_dtype = y.dtype
    with torch.autocast(device_type=y.device.type, enabled=False):
        y, d_off, m = y.float(), d_off.float(), m.float()
        return _sr_reassemble_fp32(y, d_off, m, groups, dilations, c_g).to(out_dtype)

def _sr_reassemble_fp32(y, d_off, m, groups, dilations, c_g):
    B, C, H, W = y.shape
    dev, dt = y.device, y.dtype
    ys = torch.arange(2 * H, device=dev, dtype=dt)
    xs = torch.arange(2 * W, device=dev, dtype=dt)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pre = torch.stack([(gx + 0.5) / 2.0 - 0.5, (gy + 0.5) / 2.0 - 0.5], dim=-1)
    pre = pre.view(1, 1, 2 * H, 2 * W, 2)
    dil = (dilations if isinstance(dilations, torch.Tensor)
           else torch.tensor(dilations)).to(device=dev, dtype=dt).view(1, groups, 1, 1)
    pattern = torch.tensor(_PATTERN9, device=dev, dtype=dt)
    ysrc = y.view(B, groups, c_g, H, W).reshape(B * groups, c_g, H, W)
    acc = y.new_zeros(B * groups, c_g, 2 * H, 2 * W)
    for k in range(9):
        nb = pre + pattern[k].view(1, 1, 1, 1, 2) * dil.view(1, groups, 1, 1, 1)
        grid = nb + d_off[:, :, k].permute(0, 1, 3, 4, 2)
        grid = _norm_coords(grid.reshape(B * groups, 2 * H, 2 * W, 2), H, W)
        sampled = F.grid_sample(ysrc, grid, mode="bilinear", padding_mode="border",
                                align_corners=False)
        mk = m[:, :, k].reshape(B * groups, 1, 2 * H, 2 * W)
        acc = acc + sampled * mk
    return acc.view(B, C, 2 * H, 2 * W)

class _DeformAgg(nn.Module):

    def __init__(self, dim, groups=8, dilations=(1, 1, 2, 2, 4, 4, 8, 8)):
        super().__init__()
        assert len(dilations) == groups
        self.groups = groups
        self.dilations = tuple(dilations)
        cg = dim // groups
        assert cg * groups == dim
        self.c_g = cg
        self.off_dw = nn.Conv2d(dim, dim, 3, padding=0, groups=dim)
        self.off_fc = nn.Conv2d(dim, 2 * 9 * groups, 1)
        self.wt_fc = nn.Conv2d(dim, 9 * groups, 1)
        nn.init.zeros_(self.off_fc.weight)
        nn.init.zeros_(self.off_fc.bias)
        nn.init.zeros_(self.wt_fc.weight)
        nn.init.constant_(self.wt_fc.bias, 1.0 / 9.0)
        self.register_buffer("pattern", torch.tensor(_PATTERN9, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("dil_buf", torch.tensor(self.dilations, dtype=torch.float32),
                             persistent=False)

    def predict(self, x, prior=None):
        feats = _conv3(x, self.off_dw)
        d_off = self.off_fc(feats)
        if prior is not None:
            d_off = d_off + prior
        m = self.wt_fc(feats)
        B, _, H, W = d_off.shape
        return d_off.view(B, self.groups, 9, 2, H, W), m.view(B, self.groups, 9, H, W)

    def aggregate(self, x, d_off, m):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._aggregate_fp32(x.float(), d_off.float(), m.float()).to(x.dtype)

    def _aggregate_fp32(self, x, d_off, m):
        B, C, H, W = x.shape
        G, cg = self.groups, self.c_g
        ys = torch.arange(H, device=x.device, dtype=x.dtype)
        xs = torch.arange(W, device=x.device, dtype=x.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([gx, gy], dim=-1).to(x.dtype).view(1, 1, H, W, 2)
        dil = self.dil_buf.to(x.dtype).view(1, G, 1, 1)
        pattern = self.pattern.to(x.dtype)
        xg = x.view(B, G, cg, H, W).reshape(B * G, cg, H, W)
        out = x.new_zeros(B * G, cg, H, W)
        for k in range(9):
            nb = (base + pattern[k].view(1, 1, 1, 1, 2) * dil.view(1, G, 1, 1, 1))
            grid = nb + d_off[:, :, k].permute(0, 1, 3, 4, 2)
            grid = _norm_coords(grid.reshape(B * G, H, W, 2), H, W)
            sampled = F.grid_sample(xg, grid, mode="bilinear", padding_mode="border",
                                    align_corners=False)
            mk = m[:, :, k].reshape(B * G, 1, H, W)
            out = out + sampled * mk
        return out.view(B, C, H, W)

class _AggBlock(nn.Module):

    def __init__(self, dim, groups=8):
        super().__init__()
        self.dim = dim
        self.dw = nn.Conv2d(dim, dim, 3, padding=0, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.agg = _DeformAgg(dim, groups)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 6 * dim)
        self.fc2 = nn.Linear(6 * dim, dim)

    def forward(self, x, prior=None):
        B, C, H, W = x.shape
        x = x + _conv3(x, self.dw)
        d_off, m = self.agg.predict(x, prior)
        xn = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        x = x + self.agg.aggregate(xn, d_off, m).to(x.dtype)
        z = self.norm2(x.permute(0, 2, 3, 1)).reshape(B, H * W, C)
        x = x + self.fc2(F.gelu(self.fc1(z))).transpose(1, 2).reshape(B, C, H, W)
        return x, d_off

class G3_1(nn.Module):

    def __init__(self, task, scale, in_channels=1, out_channels=1, dim=192,
                 enc_blocks=(3, 2, 2), dec_blocks=(2, 2), groups=8):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"G3_1 unsupported task {task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError("G3_1 denoise requires scale=1")
        if task == "sr" and scale != 2:
            raise ValueError("G3_1 sr supports only scale=2")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G3_1 is single-channel (grayscale) only")
        if dim % groups != 0:
            raise ValueError("dim must be divisible by groups")
        self.task, self.scale = task, scale
        self.dim = dim
        self.groups = groups
        d1, d2, d3 = dim, 2 * dim, 4 * dim
        self.stem = nn.Conv2d(1, d1, 3, padding=0)
        self.enc1 = nn.ModuleList([_AggBlock(d1, groups) for _ in range(enc_blocks[0])])
        self.enc2 = nn.ModuleList([_AggBlock(d2, groups) for _ in range(enc_blocks[1])])
        self.enc3 = nn.ModuleList([_AggBlock(d3, groups) for _ in range(enc_blocks[2])])
        self.down1 = nn.Conv2d(d1, d2, 3, stride=2, padding=0)
        self.down2 = nn.Conv2d(d2, d3, 3, stride=2, padding=0)
        self.up2 = nn.Conv2d(d3, d2, 3, padding=0)
        self.up1 = nn.Conv2d(d2, d1, 3, padding=0)
        self.red2 = nn.Conv2d(2 * d2, d2, 1)
        self.red1 = nn.Conv2d(2 * d1, d1, 1)
        self.dec2 = nn.ModuleList([_AggBlock(d2, groups) for _ in range(dec_blocks[0])])
        self.dec1 = nn.ModuleList([_AggBlock(d1, groups) for _ in range(dec_blocks[1])])
        if task == "denoise":
            self.head = nn.ModuleDict({
                "c1": nn.Conv2d(d1, d1, 3, padding=0), "c2": nn.Conv2d(d1, 1, 3, padding=0)})
            self.sr_agg = None
        else:
            self.head = nn.ModuleDict({
                "c1": nn.Conv2d(d1, d1, 3, padding=0), "c2": nn.Conv2d(d1, 1, 3, padding=0)})
            self.sr_agg = _DeformAgg(d1, groups)
        nn.init.zeros_(self.head["c2"].weight)
        nn.init.zeros_(self.head["c2"].bias)

    def _run(self, x, blocks, prior=None):
        last_off = None
        for blk in blocks:
            x, last_off = checkpoint(blk, x, prior, use_reentrant=False)
        return x, last_off

    def forward(self, lq):
        x, h0, w0 = _pad_to_multiple(lq, 4)
        x = _conv3(x, self.stem)
        f1, _ = self._run(x, self.enc1)
        y = _conv3(f1, self.down1)
        f2, _ = self._run(y, self.enc2)
        y = _conv3(f2, self.down2)
        y, off3 = self._run(y, self.enc3)

        H, W = y.shape[-2:]
        y = F.interpolate(y, size=(2 * H, 2 * W), mode="bilinear", align_corners=False)
        y = _conv3(y, self.up2)
        y = self.red2(torch.cat([y, f2], dim=1))
        off3_flat = off3.reshape(off3.shape[0], -1, *off3.shape[-2:])
        y, off2 = self._run(y, self.dec2,
                            F.interpolate(off3_flat, size=y.shape[-2:], mode="bilinear",
                                          align_corners=False) if off3 is not None else None)
        H, W = y.shape[-2:]
        y = F.interpolate(y, size=(2 * H, 2 * W), mode="bilinear", align_corners=False)
        y = _conv3(y, self.up1)
        y = self.red1(torch.cat([y, f1], dim=1))
        off2_flat = off2.reshape(off2.shape[0], -1, *off2.shape[-2:])
        y, _ = self._run(y, self.dec1,
                         F.interpolate(off2_flat, size=y.shape[-2:], mode="bilinear",
                                       align_corners=False) if off2 is not None else None)

        if self.task == "denoise":
            out = _conv3(_conv3(y, self.head["c1"]), self.head["c2"])
            return out[..., :h0, :w0] + lq

        B, C, Hf, Wf = y.shape
        up_feat = F.interpolate(y, size=(2 * Hf, 2 * Wf), mode="bilinear", align_corners=False)
        d_off, m = self.sr_agg.predict(up_feat)

        hr = _sr_reassemble(y, d_off, m, self.sr_agg.groups, self.sr_agg.dil_buf,
                            self.sr_agg.c_g)
        out = _conv3(_conv3(hr, self.head["c1"]), self.head["c2"])
        out = out[..., : 2 * h0, : 2 * w0]
        base_img = F.interpolate(lq, scale_factor=2, mode="bicubic", align_corners=False)
        return out + base_img
