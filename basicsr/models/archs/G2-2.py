import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

def _gn_groups(channels, want):
    g = min(want, channels)
    while channels % g != 0:
        g -= 1
    return max(g, 1)

class ResBlock(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, x):
        return x + self.body(x)

class StepAdapter(nn.Module):
    def __init__(self, c_full, c_half):
        super().__init__()
        self.film0 = nn.Conv2d(3, 2 * c_full, 1)
        self.film1 = nn.Conv2d(3, 2 * c_half, 1)
        for conv in (self.film0, self.film1):
            nn.init.normal_(conv.weight, std=1e-3)
            nn.init.zeros_(conv.bias)

    @staticmethod
    def modulate(h, cond, film):
        gain, bias = film(cond).chunk(2, dim=1)
        return h * (1.0 + gain) + bias

class CondScalarGen(nn.Module):
    def __init__(self, lo=0.5, hi=1.5):
        super().__init__()
        self.lo, self.span = lo, hi - lo
        self.net = nn.Sequential(nn.Conv2d(3, 8, 1), nn.GELU(), nn.Conv2d(8, 1, 1))
        nn.init.normal_(self.net[-1].weight, std=1e-2)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fe):
        with torch.autocast(device_type=fe.device.type, enabled=False):
            z = fe.float().mean(dim=(2, 3), keepdim=True)
            m = self.lo + self.span * torch.sigmoid(self.net(z))
        return m.view(-1, 1, 1, 1)

class AdaKernConv(nn.Module):
    def __init__(self, cin, cout, cond_dim=3):
        super().__init__()
        self.cout = cout
        self.weight = nn.Parameter(torch.empty(cout, cin, 3, 3))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(cin * 9)
        self.bias = nn.Parameter(torch.empty(cout).uniform_(-bound, bound))
        self.lam = nn.Sequential(nn.Linear(cond_dim, cout), nn.GELU(),
                                 nn.Linear(cout, 2 * cout))
        nn.init.normal_(self.lam[-1].weight, std=1e-2)
        nn.init.zeros_(self.lam[-1].bias)

    def forward(self, x, z):
        b, ci, h, w = x.shape
        co = self.cout
        with torch.autocast(device_type=x.device.type, enabled=False):
            wf = self.weight.float()
            wbar = wf.mean(dim=(2, 3), keepdim=True)
            whi = wf - wbar
            lam = 0.5 + torch.sigmoid(self.lam(z.float()))
        ll = lam[:, :co].view(b, co, 1, 1, 1).to(x.dtype)
        lh = lam[:, co:].view(b, co, 1, 1, 1).to(x.dtype)
        wp = ll * wbar.to(x.dtype) + lh * whi.to(x.dtype)
        xc = x.reshape(1, b * ci, h, w)
        out = F.conv2d(xc, wp.reshape(b * co, ci, 3, 3), padding=1, groups=b)
        return out.reshape(b, co, h, w) + self.bias.view(1, co, 1, 1).to(x.dtype)

class G2_2(nn.Module):
    def __init__(self, task, scale, in_channels=1, out_channels=1, feat_channels=48,
                 unet_channels=256, num_steps=4, kernel_size=7, enc_blocks=3, dec_blocks=2,
                 kp_channels=32, gate_channels=16, head_channels=32, base_channels=8,
                 norm_groups=32, sigma_hidden=32, grad_checkpointing=True):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"task must be denoise or sr, got {task!r}")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G2_2 is single-channel: in_channels=out_channels=1")
        if task == "denoise" and scale != 1:
            raise ValueError("denoise requires scale == 1")
        if task == "sr" and scale not in (2, 4):
            raise ValueError("sr supports scale in {2, 4}")
        if num_steps < 1 or feat_channels < 1 or unet_channels < 2 or enc_blocks < 1 or dec_blocks < 1:
            raise ValueError("structural sizes must be positive integers")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd number")
        if min(kp_channels, gate_channels, head_channels, base_channels, sigma_hidden) < 1:
            raise ValueError("channel widths must be positive")

        self.task = task
        self.scale = int(scale)
        self.num_steps = num_steps
        self.kernel_size = kernel_size
        self.grad_checkpointing = bool(grad_checkpointing)
        s = self.scale
        s2 = s * s
        cu, c = feat_channels, unet_channels
        c2 = 2 * c

        self.img_head = nn.Conv2d(cu, 1, 1)

        if task == "sr":
            self.stem = nn.Conv2d(1, cu * s2, 3, padding=1)
        else:
            self.stem = nn.Conv2d(1, cu, 3, padding=1)

        gk = _gn_groups(kp_channels, 8)
        self.kp_trunk = nn.Sequential(
            nn.Conv2d(3 * s2 + 1, kp_channels, 3, padding=1), nn.GroupNorm(gk, kp_channels), nn.GELU(),
            nn.Conv2d(kp_channels, kp_channels, 3, padding=1), nn.GroupNorm(gk, kp_channels), nn.GELU(),
            nn.Conv2d(kp_channels, kp_channels, 3, padding=1), nn.GroupNorm(gk, kp_channels), nn.GELU(),
        )
        self.kp_linear = nn.Linear(kp_channels, kernel_size * kernel_size)
        nn.init.zeros_(self.kp_linear.bias)
        with torch.no_grad():
            self.kp_linear.bias[kernel_size * kernel_size // 2] = 6.0
        self.kp_mods = nn.ModuleList(
            [nn.Linear(kernel_size * kernel_size, kernel_size * kernel_size) for _ in range(num_steps)])
        for lin in self.kp_mods:
            nn.init.eye_(lin.weight)
            nn.init.zeros_(lin.bias)

        if s2 > 1:
            self.down_logits = nn.Parameter(torch.zeros(1, s2, 1, 1))
        else:
            self.register_buffer("down_ones", torch.ones(1, 1, 1, 1))

        self.register_buffer("box3", torch.full((1, 1, 3, 3), 1.0 / 9.0))
        self.sigma_mlp = nn.Sequential(nn.Linear(1, sigma_hidden), nn.GELU(),
                                       nn.Linear(sigma_hidden, 1))
        self.gate_net = nn.Sequential(nn.Conv2d(4, gate_channels, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(gate_channels, 1, 3, padding=1))
        nn.init.zeros_(self.gate_net[-1].bias)

        self.inject = nn.Conv2d(1, cu, 1)

        self.eta = nn.Parameter(torch.full((num_steps,), math.log(math.expm1(0.5))))

        self.eta_gen = nn.ModuleList([CondScalarGen() for _ in range(num_steps)])
        self.temp_gen = nn.ModuleList([CondScalarGen() for _ in range(num_steps)])

        g0, g1 = _gn_groups(c, norm_groups), _gn_groups(c2, norm_groups)
        self.unet_in = AdaKernConv(cu, c)
        self.enc0 = nn.Sequential(*[ResBlock(c, g0) for _ in range(enc_blocks)])
        self.down = nn.Conv2d(c, c2, 3, stride=2, padding=1)
        self.enc1 = nn.Sequential(*[ResBlock(c2, g1) for _ in range(enc_blocks)])
        self.fuse = nn.Conv2d(2 * c2, c2, 1)
        self.dec1 = nn.Sequential(*[ResBlock(c2, g1) for _ in range(dec_blocks)])
        self.up = nn.ConvTranspose2d(c2, c, 2, stride=2)
        self.skip = nn.Conv2d(2 * c, c, 1)
        self.dec0 = nn.Sequential(*[ResBlock(c, g0) for _ in range(dec_blocks)])
        self.unet_out = AdaKernConv(c, cu)

        self.f_init = nn.Parameter(torch.empty(1, c2, 1, 1).normal_(std=0.02))
        self.adapters = nn.ModuleList([StepAdapter(c, c2) for _ in range(num_steps)])

        self.alpha = nn.Parameter(torch.ones(num_steps, cu))

        if task == "sr":

            self.base_conv1 = nn.Conv2d(1, base_channels * s2, 3, padding=1)
            self.base_conv2 = nn.Conv2d(base_channels, 1, 3, padding=1)
            self.detail_conv = nn.Conv2d(cu, head_channels * s2, 3, padding=1)
            self.detail_hr = nn.Sequential(nn.Conv2d(head_channels * s2, head_channels, 3, padding=1),
                                           nn.GELU(), nn.Conv2d(head_channels, 1, 3, padding=1))

    def _blur(self, x, k):
        B = x.shape[0]
        xc = x.reshape(1, B, x.shape[2], x.shape[3])
        out = F.conv2d(xc, k.to(x.dtype), padding=self.kernel_size // 2, groups=B)
        return out.reshape(B, 1, out.shape[2], out.shape[3])

    def _down_w(self, dtype):
        if self.scale == 1:
            return self.down_ones.to(dtype)
        with torch.autocast(device_type=self.down_logits.device.type, enabled=False):
            return torch.softmax(self.down_logits.float(), dim=1).to(dtype)

    def _apply_D(self, x_hr, k):
        y = self._blur(x_hr, k)
        if self.scale > 1:
            y = F.pixel_unshuffle(y, self.scale)
        return (y * self._down_w(y.dtype)).sum(1, keepdim=True)

    def _apply_DT(self, r_lr, k):
        y = r_lr * self._down_w(r_lr.dtype)
        if self.scale > 1:
            y = F.pixel_shuffle(y, self.scale)
        return self._blur(y, torch.flip(k.to(y.dtype), dims=(2, 3)))

    def _predict_kernel(self, xhat, x_lr, t):
        s = self.scale
        xl = x_lr.to(xhat.dtype)
        xu = F.pixel_unshuffle(xhat, s) if s > 1 else xhat

        feats = torch.cat([xu, xl, xu - xl, xu * xl], dim=1)
        h = self.kp_trunk(feats)
        with torch.autocast(device_type=h.device.type, enabled=False):
            v = h.float().mean(dim=(2, 3))
            logits = self.kp_mods[t](self.kp_linear(v))
            k = torch.softmax(logits.float(), dim=1)
        return k.view(-1, 1, self.kernel_size, self.kernel_size).to(xhat.dtype)

    def _sigma(self, x_lr):
        with torch.autocast(device_type=x_lr.device.type, enabled=False):
            x32 = x_lr.float()
            hp = (x32 - F.conv2d(x32, self.box3.to(x32.dtype), padding=1)).abs()
            m = hp.mean(dim=(1, 2, 3)).unsqueeze(1)
            sigma = F.softplus(self.sigma_mlp(m))
        return sigma.view(-1, 1, 1, 1)

    def _feat_lr(self, r, sigma_lr):
        with torch.autocast(device_type=r.device.type, enabled=False):
            r32 = r.float()
            sl = torch.sign(r32) * torch.log1p(r32.abs())
            e = torch.log1p(r32 * r32)
            fe = torch.cat([sl, e, sigma_lr.float().expand_as(r32)], dim=1)
        return fe.to(r.dtype)

    def _gate(self, fe, temp):
        with torch.autocast(device_type=fe.device.type, enabled=False):
            fe32 = fe.float()
            inp = torch.cat([fe32, F.avg_pool2d(fe32[:, 1:2], 3, stride=1, padding=1)], dim=1)
            g = torch.sigmoid(temp.float() * self.gate_net(inp))
        return g.to(fe.dtype)

    def _cond(self, g, r, sigma_lr):
        with torch.autocast(device_type=r.device.type, enabled=False):
            e = torch.log1p(r.float() * r.float()).to(g.dtype)
        if self.scale > 1:
            g = F.interpolate(g, scale_factor=self.scale, mode="nearest")
            e = F.interpolate(e, scale_factor=self.scale, mode="nearest")
        sig = sigma_lr.to(g.dtype).expand(g.shape[0], 1, g.shape[2], g.shape[3])
        return torch.cat([g, e, sig], dim=1)

    def _unet_step(self, u, cond_hr, f_prev, adapter, alpha_t):
        z = cond_hr.mean(dim=(2, 3))
        h0 = self.unet_in(u, z)
        h0 = adapter.modulate(h0, cond_hr, adapter.film0)
        e0 = self.enc0(h0)
        h1 = self.down(e0)
        cond_half = F.interpolate(cond_hr, size=(h1.shape[-2], h1.shape[-1]), mode="nearest")
        h1 = adapter.modulate(h1, cond_half, adapter.film1)
        e1 = self.enc1(h1)
        hf = self.fuse(torch.cat([e1, f_prev.to(e1.dtype)], dim=1))
        hf = self.dec1(hf)
        hs = self.skip(torch.cat([self.up(hf), e0], dim=1))
        hs = self.dec0(hs)
        return u + alpha_t.view(1, -1, 1, 1) * self.unet_out(hs, z), e1

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != 1:
            raise ValueError("G2_2 expects [B,1,H,W] input")
        B, _, H, W = lq.shape
        s = self.scale
        mult = 2 if s == 1 else 1
        ph, pw = (-H) % mult, (-W) % mult
        x_lr = F.pad(lq, (0, pw, 0, ph), mode="replicate") if (ph or pw) else lq
        Hp, Wp = H + ph, W + pw
        Hhr, Whr = Hp * s, Wp * s

        sigma = self._sigma(x_lr)

        if self.task == "sr":
            u = F.pixel_shuffle(self.stem(x_lr), s)
        else:
            u = self.stem(x_lr)
        f_prev = self.f_init.to(u.dtype).expand(B, self.f_init.shape[1], Hhr // 2, Whr // 2)

        for t in range(self.num_steps):
            xhat = self.img_head(u)
            k = self._predict_kernel(xhat, x_lr, t)
            r = x_lr.to(xhat.dtype) - self._apply_D(xhat, k)
            fe = self._feat_lr(r, sigma)
            g = self._gate(fe, self.temp_gen[t](fe))
            a = self._apply_DT(g * r, k)

            eta = F.softplus(self.eta[t]) * self.eta_gen[t](fe).to(a.dtype)
            u = u + eta * self.inject(a)
            cond_hr = self._cond(g, r, sigma)
            if self.training and self.grad_checkpointing:

                u, f_prev = _checkpoint(self._unet_step, u, cond_hr, f_prev,
                                        self.adapters[t], self.alpha[t], use_reentrant=False)
            else:
                u, f_prev = self._unet_step(u, cond_hr, f_prev, self.adapters[t], self.alpha[t])

        if self.task == "denoise":
            out = x_lr + self.img_head(u)
            return out[:, :, :H, :W]
        base = self.base_conv2(F.pixel_shuffle(self.base_conv1(x_lr), s))
        detail = self.detail_hr(self.detail_conv(u))
        return (base + detail)[:, :, :H * s, :W * s]
