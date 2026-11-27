import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

THETA_FLOOR = 0.02
STEM_GAIN = 3.0

def _ckpt(fn, *args):
    if torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)

def _pad5(x):
    return F.pad(x, (2, 2, 2, 2), mode="replicate")

def _local_stats(lq):
    with torch.autocast(device_type="cuda", enabled=False):
        y = lq.float()
        low = F.avg_pool2d(_pad5(y), 5, 1)
        hp = (y - low).abs()
        scale = F.avg_pool2d(_pad5(hp), 5, 1) / 0.7978845608
        return low, scale.clamp_min(1.0e-4)

def _soft_shrink(z, theta):
    return torch.sign(z) * F.relu(z.abs() - theta)

class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.f(x))

class BackgroundNet(nn.Module):

    def __init__(self, in_ch=128, widths=(160, 192, 224), blocks=3, feat_ch=16):
        super().__init__()
        c1, c2, c3 = widths
        self.in_proj = nn.Conv2d(in_ch, c1, 3, padding=1)
        self.e1 = nn.Sequential(*[ResBlock(c1) for _ in range(blocks)])
        self.d12 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(*[ResBlock(c2) for _ in range(blocks)])
        self.d23 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.e3 = nn.Sequential(*[ResBlock(c3) for _ in range(blocks)])
        self.u2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.r2 = nn.Sequential(*[ResBlock(c2) for _ in range(blocks)])
        self.u1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.r1 = nn.Sequential(*[ResBlock(c1) for _ in range(blocks)])
        self.out = nn.Conv2d(c1, 1 + feat_ch, 3, padding=1)
        nn.init.normal_(self.out.weight, std=3.0e-2)
        nn.init.zeros_(self.out.bias)
        self.feat_ch = feat_ch

    def forward(self, x):
        h1 = _ckpt(self.e1, self.in_proj(x))
        h2 = _ckpt(self.e2, self.d12(h1))
        h3 = _ckpt(self.e3, self.d23(h2))
        H2, W2 = h2.shape[-2:]
        h2u = F.interpolate(h3, size=(H2, W2), mode="bilinear", align_corners=False)
        h2 = _ckpt(self.r2, self.u2(torch.cat([h2u, h2], dim=1)))
        H1, W1 = h1.shape[-2:]
        h1u = F.interpolate(h2, size=(H1, W1), mode="bilinear", align_corners=False)
        h1 = _ckpt(self.r1, self.u1(torch.cat([h1u, h1], dim=1)))
        out = self.out(h1)
        return out[:, :1], out[:, 1:]

class SparseStep(nn.Module):

    def __init__(self, in_ch, enc_width, enc_blocks, code_ch):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, enc_width, 3, padding=1), nn.SiLU(),
            *[ResBlock(enc_width) for _ in range(enc_blocks)])
        for m in self.enc.modules():
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.zeros_(m.bias)
        self.refresh = nn.Conv2d(enc_width, code_ch, 3, padding=1)
        nn.init.normal_(self.refresh.weight, std=1.5e-2)
        nn.init.zeros_(self.refresh.bias)
        self.relax = nn.Conv2d(code_ch, code_ch, 3, padding=1)
        nn.init.zeros_(self.relax.weight)
        with torch.no_grad():
            for i in range(code_ch):
                self.relax.weight[i, i, 1, 1] = 1.0
            self.relax.weight += torch.randn_like(self.relax.weight) * 1.0e-3
        nn.init.zeros_(self.relax.bias)
        self.bg_delta = nn.Conv2d(enc_width, 1, 3, padding=1)
        nn.init.normal_(self.bg_delta.weight, std=1.0e-2)
        nn.init.zeros_(self.bg_delta.bias)
        self.bg_gain = nn.Parameter(torch.tensor(0.5))
        self.thr_base = nn.Parameter(torch.full((code_ch,), math.log(math.exp(0.3) - 1.0)))
        self.thr_a = nn.Parameter(torch.tensor(math.log(math.exp(0.8) - 1.0)))
        self.thr_b = nn.Parameter(torch.tensor(-3.5))

    def forward(self, c, r, sig, lq, bgfeat, ctx):
        cstat = F.avg_pool2d(_pad5(c.abs().mean(dim=1, keepdim=True)), 5, 1)
        rstat = F.avg_pool2d(_pad5(r.abs()), 5, 1)
        h = _ckpt(self.enc, torch.cat([lq, r, sig, cstat, rstat, bgfeat, ctx], dim=1))
        u = self.bg_delta(h)
        return h, u

    def shrink(self, z, sig):
        theta = (F.softplus(self.thr_base).view(1, -1, 1, 1)
                 * (F.softplus(self.thr_a) * sig + F.softplus(self.thr_b) + THETA_FLOOR))
        with torch.autocast(device_type="cuda", enabled=False):
            return _soft_shrink(z.float(), theta.float()).to(z.dtype)

class CleanupHead(nn.Module):

    def __init__(self, width=160, blocks=3):
        super().__init__()
        self.in_conv = nn.Conv2d(5, width, 3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        self.out = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.normal_(self.out.weight, std=1.0e-2)
        nn.init.zeros_(self.out.bias)
        self.film = nn.Linear(4, 2 * width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, spike_mag, sig, cenergy, mismatch, gstats):
        h = _ckpt(self.blocks, self.in_conv(torch.cat([x, spike_mag, sig, cenergy, mismatch], 1)))
        g, b = self.film(gstats).view(-1, 2 * h.shape[1], 1, 1).chunk(2, dim=1)
        h = h * (1.0 + torch.tanh(g)) + torch.tanh(b)
        return self.out(h)

class G4_1(nn.Module):
    def __init__(self, task="denoise", scale=1, in_channels=1, out_channels=1,
                 stem_width=128, enc_width=256, enc_blocks=3, steps=6,
                 atoms=32, atom_ks=9, head_width=160, ctx_ch=32):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"G4_1: unsupported task {task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError("G4_1: denoise requires scale=1")
        if task == "sr" and scale != 2:
            raise ValueError("G4_1: sr requires scale=2")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G4_1 is defined for single-channel images")
        if atom_ks % 2 != 1:
            raise ValueError("G4_1 requires an odd atom kernel size")
        self.task, self.scale = task, scale
        self.atom_ks = atom_ks
        self.code_ch = atoms * (4 if task == "sr" else 1)
        self.atoms = atoms

        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_width, 3, padding=1), nn.SiLU(),
            ResBlock(stem_width), ResBlock(stem_width))
        self.ctx_proj = nn.Conv2d(stem_width, ctx_ch, 3, padding=1)
        self.bg_net = BackgroundNet(in_ch=stem_width, feat_ch=16)
        self.steps = nn.ModuleList(
            [SparseStep(3 + 2 + 16 + ctx_ch, enc_width, enc_blocks, self.code_ch)
             for _ in range(steps)])
        self.head = CleanupHead(head_width, 3)
        bank = torch.randn(atoms, atom_ks, atom_ks) * 8.0e-2
        bank = bank - bank.mean(dim=(1, 2), keepdim=True)
        bank = bank / bank.flatten(1).norm(dim=1).view(-1, 1, 1)

        self.atom_bank = nn.Parameter(bank / math.sqrt(atoms))

        g0 = 4.0 if task == "sr" else 1.0
        self.ana_gain_raw = nn.Parameter(torch.tensor(math.log(math.exp(g0) - 1.0)))

    def _ana_gain(self):
        return F.softplus(self.ana_gain_raw).clamp(max=8.0)

    def _synthesis(self, c):
        if self.task == "denoise":
            w = self.atom_bank.view(1, self.atoms, self.atom_ks, self.atom_ks)
            return F.conv2d(c, w, padding=self.atom_ks // 2)
        c = F.pixel_shuffle(c, 2)
        w = self.atom_bank.view(1, self.atoms, self.atom_ks, self.atom_ks)
        return F.conv2d(c, w, padding=self.atom_ks // 2)

    def _analysis(self, r):
        bank = self.atom_bank
        ks = self.atom_ks
        if self.task == "denoise":
            w = torch.flip(bank, dims=(-1, -2)).view(self.atoms, 1, ks, ks)
            return F.conv2d(r, w, padding=ks // 2)
        ks_lr = (ks + 1) // 2
        ks4 = []
        for ph in range(2):
            for pw in range(2):

                d = F.pad(bank, (1 - pw, (ks + 1 - pw) % 2, 1 - ph, (ks + 1 - ph) % 2))
                ks4.append(F.avg_pool2d(d, 2, 2))
        kp = torch.stack(ks4)
        kp = kp.permute(1, 0, 2, 3).reshape(self.code_ch, 1, ks_lr, ks_lr)
        return F.conv2d(r, torch.flip(kp, dims=(-1, -2)), padding=ks_lr // 2)

    def _down2(self, x):
        return F.avg_pool2d(x.float(), 2).to(x.dtype)

    def forward(self, lq):
        low, sig = _local_stats(lq)
        f0 = STEM_GAIN * self.stem(torch.cat([lq, low, sig.to(lq.dtype)], dim=1))
        ctx = self.ctx_proj(f0)
        bg, bgfeat = self.bg_net(f0)

        r = lq - bg
        gain = self._ana_gain()
        c = self.steps[0].shrink(gain * self._analysis(r), sig)
        for step in self.steps:
            h, u = step(c, r, sig, lq, bgfeat, ctx)
            z = c + gain * self._analysis(r) - step.relax(c) + step.refresh(h)
            c = step.shrink(z, sig)
            bg = bg + step.bg_gain * torch.tanh(u)
            r = lq - bg

        s = self._synthesis(c)
        cenergy = F.avg_pool2d(_pad5(c.abs().mean(dim=1, keepdim=True)), 5, 1)
        spike_mag = s.abs()
        gstats = torch.stack([c.abs().mean(dim=(1, 2, 3)),
                              sig.mean(dim=(1, 2, 3)).to(lq.dtype),
                              (lq - bg).abs().mean(dim=(1, 2, 3)),
                              spike_mag.mean(dim=(1, 2, 3))], dim=1)
        if self.task == "denoise":
            x = bg + s
            mismatch = lq - x
            sig_o, ce_o = sig.to(lq.dtype), cenergy
        else:
            bg_hr = F.interpolate(bg, scale_factor=2, mode="bilinear", align_corners=False)
            x = bg_hr + s
            with torch.autocast(device_type="cuda", enabled=False):
                mis_lr = lq.float() - self._down2(x.float())
            mismatch = F.interpolate(mis_lr.to(lq.dtype), scale_factor=2,
                                     mode="bilinear", align_corners=False)
            sig_o = F.interpolate(sig.to(lq.dtype), scale_factor=2,
                                  mode="bilinear", align_corners=False)
            ce_o = F.interpolate(cenergy, scale_factor=2,
                                 mode="bilinear", align_corners=False)
        return (x + self.head(x, spike_mag, sig_o, ce_o, mismatch, gstats)).to(lq.dtype)
