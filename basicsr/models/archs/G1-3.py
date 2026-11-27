import torch
from torch import nn
from torch.nn import functional as F

def _corr_per_sample(u, k):
    b, _, h, w = u.shape
    kk = k.shape[-1]
    out = F.conv2d(u.reshape(1, b, h, w), k, padding=kk // 2, groups=b)
    return out.reshape(b, 1, h, w)

def _fwd_a(u, k):
    return _corr_per_sample(u, k)[:, :, ::2, ::2]

def _adj_a(v, k, hr_hw):
    hh, ww = hr_hw
    up = v.new_zeros(v.shape[0], 1, 2 * hh, 2 * ww)
    up[:, :, ::2, ::2] = v
    return _corr_per_sample(up, k.flip(-1, -2))

def _cg_data_consistency(x, y, k, alpha, iters):
    dtype = x.dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        y = y.float()
        k = k.float()
        alpha = alpha.reshape(-1, 1, 1, 1).float()
        lh, lw = y.shape[-2:]

        def normal(u):
            return _adj_a(_fwd_a(u, k), k, (lh, lw)) + alpha * u

        b = _adj_a(y, k, (lh, lw)) + alpha * x
        z = x.clone()
        r = b - normal(z)
        p = r
        rs = (r * r).flatten(1).sum(1).reshape(-1, 1, 1, 1)
        for _ in range(iters):
            ap = normal(p)
            pap = (p * ap).flatten(1).sum(1).reshape(-1, 1, 1, 1).clamp_min(1e-12)
            step = rs / pap
            z = z + step * p
            r = r - step * ap
            rs_new = (r * r).flatten(1).sum(1).reshape(-1, 1, 1, 1)
            p = r + (rs_new / rs.clamp_min(1e-12)) * p
            rs = rs_new
    return z.to(dtype)

class _FiLM(nn.Module):
    def __init__(self, cond_dim, chunk_dims, hidden=64):
        super().__init__()
        self.chunk_dims = list(chunk_dims)
        self.net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, sum(self.chunk_dims)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond):
        return self.net(cond).split(self.chunk_dims, dim=1)

class _PriorBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.act = nn.GELU()

    def forward(self, x, film):
        g1, b1, g2, b2 = (t.reshape(t.shape[0], -1, 1, 1) for t in film.chunk(4, dim=1))
        h = self.conv1(x)
        h = self.act(h * (1.0 + g1) + b1)
        h = self.conv2(h)
        h = self.act(h * (1.0 + g2) + b2)
        return x + h

class _PriorFull(nn.Module):
    def __init__(self, c, blocks, cond_dim):
        super().__init__()
        self.inp = nn.Conv2d(2, c, 3, padding=1)
        self.blocks = nn.ModuleList(_PriorBlock(c) for _ in range(blocks))
        self.out = nn.Conv2d(c, 1, 3, padding=1)
        self.film = _FiLM(cond_dim, [4 * c] * blocks)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, base, cond):
        h = self.inp(torch.cat([x, base], dim=1))
        for blk, fm in zip(self.blocks, self.film(cond)):
            h = blk(h, fm)
        return x + self.out(h)

class _PriorContext(nn.Module):
    def __init__(self, c, pre_blocks, mid_blocks, cond_dim):
        super().__init__()
        self.inp = nn.Conv2d(2, c, 3, padding=1)
        self.pre = nn.ModuleList(_PriorBlock(c) for _ in range(pre_blocks))
        self.down = nn.Conv2d(c, 2 * c, 3, padding=1)
        self.mid = nn.ModuleList(_PriorBlock(2 * c) for _ in range(mid_blocks))
        self.up = nn.Conv2d(2 * c, c, 1)
        self.fuse = nn.Conv2d(2 * c, c, 3, padding=1)
        self.out = nn.Conv2d(c, 1, 3, padding=1)
        self.film = _FiLM(cond_dim, [4 * c] * pre_blocks + [4 * 2 * c] * mid_blocks)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, base, cond):
        h = self.inp(torch.cat([x, base], dim=1))
        films = iter(self.film(cond))
        for blk in self.pre:
            h = blk(h, next(films))
        hh, ww = h.shape[-2:]
        hl = F.adaptive_avg_pool2d(h, (max(hh // 2, 1), max(ww // 2, 1)))
        hl = self.down(hl)
        for blk in self.mid:
            hl = blk(hl, next(films))
        hl = self.up(F.interpolate(hl, size=(hh, ww), mode="bilinear", align_corners=False))
        h = self.fuse(torch.cat([h, hl], dim=1))
        return x + self.out(h)

class _DegradationEstimator(nn.Module):
    def __init__(self, cond_dim, kernel_size, stages, need_kernel):
        super().__init__()
        self.feat = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(32, 64, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.mlp = nn.Linear(64, 128)
        self.kernel_head = nn.Linear(128, kernel_size * kernel_size) if need_kernel else None
        self.alpha_head = nn.Linear(128, stages)
        self.cond_head = nn.Linear(128, cond_dim)
        self.stage_emb = nn.Parameter(torch.zeros(stages, cond_dim))
        nn.init.normal_(self.stage_emb, std=0.02)
        nn.init.constant_(self.alpha_head.bias, 0.5413)
        self.kernel_size = kernel_size

    def forward(self, lq):
        g = F.gelu(self.mlp(self.feat(lq).mean(dim=(-2, -1))))
        ks = self.kernel_size
        k = None
        if self.kernel_head is not None:
            k = torch.softmax(self.kernel_head(g).reshape(-1, 1, ks, ks).flatten(2), dim=2)
            k = k.reshape(-1, 1, ks, ks)
        alpha = F.softplus(self.alpha_head(g)) + 1e-3
        cond = self.cond_head(g)
        return k, alpha, cond

class G1_3(nn.Module):
    def __init__(self, task, scale, in_channels, out_channels, width=128, cond_dim=128,
                 stages=8, full_blocks=8, ctx_pre_blocks=3, ctx_mid_blocks=4,
                 kernel_size=13, cg_iters=6):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"G1_3 supports only denoise/sr, got task={task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError(f"G1_3 denoise requires scale=1, got {scale}")
        if task == "sr" and scale != 2:
            raise ValueError(f"G1_3 sr requires scale=2, got {scale}")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G1_3 is defined for single-channel microscopy images")
        self.task, self.scale, self.cg_iters = task, scale, int(cg_iters)
        self.estimator = _DegradationEstimator(cond_dim, kernel_size, stages, need_kernel=(task == "sr"))
        self.priors = nn.ModuleList(
            _PriorFull(width, full_blocks, cond_dim) if i % 2 == 0
            else _PriorContext(width, ctx_pre_blocks, ctx_mid_blocks, cond_dim)
            for i in range(stages))
        self.head = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, lq):
        base = lq if self.scale == 1 else F.interpolate(lq, scale_factor=2, mode="nearest")
        k, alphas, cond = self.estimator(lq)
        x = base
        for i, prior in enumerate(self.priors):
            z = prior(x, base, cond + self.estimator.stage_emb[i])
            if self.scale == 1:
                a = alphas[:, i].reshape(-1, 1, 1, 1).to(z.dtype)
                x = (lq + a * z) / (1.0 + a)
            else:
                x = _cg_data_consistency(z, lq, k, alphas[:, i], self.cg_iters)
        return base + self.head(x)
