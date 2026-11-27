import math
import torch
from torch import nn
from torch.nn import functional as F

def _resample(x, size, mode="bilinear"):
    size = (int(size[0]), int(size[1]))
    if tuple(x.shape[-2:]) == size:
        return x
    if mode == "area":
        return F.interpolate(x, size=size, mode="area")
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

def _zero_conv(in_ch, out_ch, kernel=3):
    head = nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head

def _small_head(in_ch):

    net = nn.Sequential(nn.Conv2d(in_ch, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1))
    nn.init.normal_(net[-1].weight, std=1.0e-2)
    nn.init.zeros_(net[-1].bias)
    return net

def _upsample_base(y, size):
    if min(y.shape[-2:]) >= 2:
        return F.interpolate(y, size=size, mode="bicubic", align_corners=False)
    return F.interpolate(y, size=size, mode="nearest")

class LiftingTower:

    def __init__(self, levels):
        self.levels = levels

    @staticmethod
    def _forward_last(x):
        even, odd = x[..., 0::2], x[..., 1::2]
        if odd.shape[-1] == 0:
            return x, odd
        k = odd.shape[-1]
        ev = even[..., :k]
        nxt = torch.cat([even[..., 1:], even[..., -1:]], dim=-1)[..., :k]
        detail = odd - 0.5 * (ev + nxt)
        prev = detail if k == 1 else torch.cat([detail[..., :1], detail[..., :-1]], dim=-1)
        head = ev + 0.25 * (prev + detail)

        coarse = head if even.shape[-1] == k else torch.cat([head, even[..., k:]], dim=-1)
        return coarse, detail

    @staticmethod
    def _inverse_last(coarse, detail):
        if detail.shape[-1] == 0:
            return coarse
        k = detail.shape[-1]
        prev = detail if k == 1 else torch.cat([detail[..., :1], detail[..., :-1]], dim=-1)
        head = coarse[..., :k] - 0.25 * (prev + detail)
        even = head if coarse.shape[-1] == k else torch.cat([head, coarse[..., k:]], dim=-1)
        nxt = torch.cat([even[..., 1:], even[..., -1:]], dim=-1)[..., :k]
        odd = detail + 0.5 * (even[..., :k] + nxt)
        width = even.shape[-1] + odd.shape[-1]
        out = even.new_empty(tuple(even.shape[:-1]) + (width,))
        out[..., 0::2] = even
        out[..., 1::2] = odd
        return out

    @classmethod
    def _forward_dim(cls, x, dim):
        if dim == -1:
            return cls._forward_last(x)
        coarse, detail = cls._forward_last(x.transpose(-1, -2))
        return coarse.transpose(-1, -2), detail.transpose(-1, -2)

    @classmethod
    def _inverse_dim(cls, coarse, detail, dim):
        if dim == -1:
            return cls._inverse_last(coarse, detail)
        return cls._inverse_last(coarse.transpose(-1, -2), detail.transpose(-1, -2)).transpose(-1, -2)

    def _analysis_level(self, x):
        s_w, d_w = self._forward_dim(x, -1)
        ll, lh = self._forward_dim(s_w, -2)
        hl, hh = self._forward_dim(d_w, -2)
        return ll, lh, hl, hh

    def _synthesis_level(self, ll, lh, hl, hh):
        s_w = self._inverse_dim(ll, lh, -2)
        d_w = self._inverse_dim(hl, hh, -2)
        return self._inverse_dim(s_w, d_w, -1)

    def analysis(self, x):
        bands, cur = [], x
        for _ in range(self.levels):
            ll, lh, hl, hh = self._analysis_level(cur)
            bands.append((lh, hl, hh))
            cur = ll
        return cur, bands

    def reconstruct(self, ll, bands):
        cur = ll
        for lh, hl, hh in reversed(bands):
            cur = self._synthesis_level(cur, lh, hl, hh)
        return cur

    def synthesize_detail(self, lh, hl, hh):
        zero = torch.zeros_like(lh)
        return self._synthesis_level(zero, lh, hl, hh)

class VarianceCurrency(nn.Module):

    def __init__(self, block=4):
        super().__init__()
        self.block = block
        taps = torch.tensor([-1.0, 1.0]) / math.sqrt(2.0)
        self.register_buffer("k_v", taps.reshape(1, 1, 2, 1))
        self.register_buffer("k_h", taps.reshape(1, 1, 1, 2))

    @staticmethod
    def _window(h, w):
        return min(2, h - 1), min(2, w - 1)

    def _local_mean(self, y):
        h, w = y.shape[-2:]
        ph, pw = self._window(h, w)
        if ph or pw:
            y = F.pad(y, (pw, pw, ph, ph), mode="replicate")
        return F.avg_pool2d(y, (2 * ph + 1, 2 * pw + 1), stride=1)

    def _local_median(self, g):
        h, w = g.shape[-2:]
        ph, pw = self._window(h, w)
        gp = F.pad(g, (pw, pw, ph, ph), mode="replicate")
        kh, kw = 2 * ph + 1, 2 * pw + 1
        win = gp.unfold(2, kh, 1).unfold(3, kw, 1).reshape(gp.shape[0], gp.shape[1], h, w, kh * kw)
        return win.median(dim=-1).values

    @staticmethod
    def _solve(mu, m, weight):
        s1 = weight.sum(dim=-1).clamp_min(1.0e-12)
        su = (weight * mu).sum(dim=-1)
        sm = (weight * m).sum(dim=-1)
        suu = (weight * mu * mu).sum(dim=-1)
        s_um = (weight * mu * m).sum(dim=-1)
        den = suu * s1 - su * su
        den = torch.maximum(den, 1.0e-6 * suu.clamp_min(1.0e-6) * s1 * s1 + 1.0e-12)
        a = ((s_um * s1 - sm * su) / den).clamp(0.0, 100.0)
        b = ((suu * sm - su * s_um) / den).clamp(0.0, 1.0e4)
        return a, b

    def forward(self, y):
        bsz, _, h, w = y.shape
        hp_v = F.conv2d(F.pad(y, (0, 0, 1, 0), mode="replicate"), self.k_v) if h >= 2 else torch.zeros_like(y)
        hp_h = F.conv2d(F.pad(y, (1, 0, 0, 0), mode="replicate"), self.k_h) if w >= 2 else torch.zeros_like(y)
        energy = (hp_v * hp_v + hp_h * hp_h) / max(float(h >= 2) + float(w >= 2), 1.0)
        mu = self._local_mean(y)
        sigma_mad = self._local_median(energy.sqrt()) / 0.6745
        v_mad = sigma_mad * sigma_mad
        k = self.block
        m_b = F.avg_pool2d(energy, k, k // 2).flatten(2).squeeze(1) if h >= k and w >= k else None
        if m_b is not None and m_b.shape[-1] >= 4:
            mu_b = F.avg_pool2d(mu, k, k // 2).flatten(2).squeeze(1)
            a, bb = self._solve(mu_b, m_b, torch.ones_like(m_b))
            resid = m_b - (a.unsqueeze(1) * mu_b + bb.unsqueeze(1))
            center = resid.median(dim=-1, keepdim=True).values
            spread = (resid - center).abs().median(dim=-1, keepdim=True).values * 1.4826 + 1.0e-3
            keep = (resid <= center + 3.0 * spread).to(m_b.dtype) / (m_b + 0.1)
            a2, b2 = self._solve(mu_b, m_b, keep)
            enough = (keep > 0).to(m_b.dtype).sum(dim=-1) >= 4.0
            a = torch.where(enough, a2, a)
            bb = torch.where(enough, b2, bb)
            v_param = a.view(bsz, 1, 1, 1) * mu + bb.view(bsz, 1, 1, 1)
        else:
            v_param = energy.mean(dim=(2, 3), keepdim=True).expand_as(y).contiguous()
        v = torch.maximum(torch.maximum(v_param, v_mad), torch.full_like(v_mad, 1.0e-6)).clamp(max=1.0e6)
        snr = mu / (v.sqrt() + 1.0e-6)
        ratio = v / (mu.abs() + 1.0e-3)
        stats = torch.cat([mu / (1.0 + mu.abs()), torch.log1p(v),
                           snr / (1.0 + snr.abs()), ratio / (1.0 + ratio)], dim=1)
        return v, stats, mu

class SubbandProcessor(nn.Module):

    def __init__(self, in_ch, width, ctx_ch, stat_ch, use_ctx=True, dw_kernel=3,
                 emit_ctx=True):
        super().__init__()
        self.use_ctx = use_ctx
        self.stat_embed = nn.Conv2d(4, stat_ch, 3, padding=1)
        self.in_proj = nn.Conv2d(in_ch + stat_ch, width, 3, padding=1)
        if use_ctx:
            self.ctx_in = nn.Conv2d(ctx_ch + stat_ch, width, 1)
            self.film = nn.Conv2d(ctx_ch, 2 * width, 1)
        self.dw1 = nn.Conv2d(width, width, dw_kernel, padding=dw_kernel // 2, groups=width)
        self.pw1 = nn.Conv2d(width, width, 1)
        self.dw2 = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.pw2 = nn.Conv2d(width, width, 1)
        self.out = nn.Conv2d(width, width, 3, padding=1)

        self.ctx_out = nn.Conv2d(width, ctx_ch, 1) if emit_ctx else None

    def forward(self, sub, stats, ctx=None):
        emb = self.stat_embed(stats).float()
        h = F.gelu(self.in_proj(torch.cat([sub, emb], dim=1)))
        if self.use_ctx and ctx is not None:
            gamma, beta = self.film(ctx).chunk(2, dim=1)
            h = (1.0 + 0.5 * torch.tanh(gamma.float())) * h.float() + 0.5 * torch.tanh(beta.float())
            h = h + 0.25 * F.gelu(self.ctx_in(torch.cat([ctx, emb], dim=1))).float()
        h = h + F.gelu(self.pw1(self.dw1(h))).float()
        h = h + F.gelu(self.pw2(self.dw2(h))).float()
        return self.out(h), (self.ctx_out(h) if self.ctx_out is not None else None)

class SpatialContextTrack(nn.Module):

    def __init__(self, width, stat_ch):
        super().__init__()
        self.embed = nn.Conv2d(4, stat_ch, 3, padding=1)
        self.in_proj = nn.Conv2d(2 + stat_ch, width, 3, padding=1)
        self.dw_long = nn.Conv2d(width, width, (7, 1), padding=(3, 0), groups=width)
        self.dw_lat = nn.Conv2d(width, width, (1, 7), padding=(0, 3), groups=width)
        self.dw_iso = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.dw_dil = nn.Conv2d(width, width, 5, padding=4, dilation=2, groups=width)
        self.mix1 = nn.Conv2d(2 * width, width, 1)
        self.mix2 = nn.Conv2d(2 * width, width, 1)
        self.refine = nn.Conv2d(width, width, 3, padding=1)
        self.out = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, y, y_stab, stats):
        h = F.gelu(self.in_proj(torch.cat([y, y_stab, self.embed(stats).float()], dim=1)))
        filament = self.dw_lat(self.dw_long(h))
        h = h + 0.3 * self.mix1(torch.cat([filament, self.dw_iso(h)], dim=1))
        h = h + 0.3 * self.mix2(torch.cat([self.dw_dil(h), self.dw_iso(h)], dim=1))
        return self.out(F.gelu(self.refine(h)))

class CurrencyRefine(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Conv2d(4, 16, 3, padding=1)
        self.dw = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.pw = nn.Conv2d(width + 16, width, 1)

    def forward(self, feat, stats):
        side = self.dw(feat)
        return feat + F.gelu(self.pw(torch.cat([side, self.embed(stats).float()], dim=1))).float()

class BlueFusion(nn.Module):

    def __init__(self, feat_chs, hidden=32):
        super().__init__()
        self.logvar = nn.ModuleList([self._head(ch, hidden) for ch in feat_chs])

        self.pow_raw = nn.Parameter(torch.tensor([math.log(math.expm1(0.75)),
                                                  math.log(math.expm1(0.50))]))
        self.log_gain = nn.Parameter(torch.zeros(2))

    @staticmethod
    def _head(feat_ch, hidden):

        net = nn.Sequential(nn.Conv2d(feat_ch + 1, hidden, 3, padding=1), nn.GELU(),
                            nn.Conv2d(hidden, 1, 1))
        nn.init.normal_(net[-1].weight, std=1.0e-2)
        nn.init.zeros_(net[-1].bias)
        return net

    def forward(self, deltas, feats, v):
        logv = torch.log(v.float().clamp_min(1.0e-12))
        powers = 0.25 + F.softplus(self.pow_raw)

        gs = [head(torch.cat([feat, logv.to(feat.dtype)], dim=1)).float().clamp(-4.0, 4.0)
              for head, feat in zip(self.logvar, feats)]
        with torch.autocast(device_type=v.device.type, enabled=False):
            inv = [torch.exp(-(powers[j] * logv + self.log_gain[j] + gs[j]))
                   for j in range(2)]
            denom = inv[0] + inv[1] + 1.0e-12
            return (inv[0] / denom) * deltas[0].float() + (inv[1] / denom) * deltas[1].float()

class DetailSynthesisStage(nn.Module):

    def __init__(self, in_ch, width, spa_ch, grid_ch):
        super().__init__()
        self.in_proj = nn.Conv2d(in_ch, width, 3, padding=1)
        self.dw1 = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.pw1 = nn.Conv2d(width, width, 1)
        self.dw2 = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.pw2 = nn.Conv2d(width, width, 1)
        self.sub_head = _zero_conv(width, 3)
        self.spa_head = _zero_conv(width, 4)
        self.feat_proj = nn.Conv2d(width, grid_ch, 1)
        self.spa_proj = nn.Conv2d(spa_ch, grid_ch, 1)
        self.fusion = BlueFusion((grid_ch, grid_ch))
        self.gate = _small_head(grid_ch + 5)

    def forward(self, feats, spa_feats, stats, v, tower):
        t = F.gelu(self.in_proj(feats))
        t = t + F.gelu(self.pw1(self.dw1(t)))
        t = t + F.gelu(self.pw2(self.dw2(t)))
        gh, gw = t.shape[-2:]
        th, tw = gh * 2, gw * 2
        d_sub = self.sub_head(t).float()
        with torch.autocast(device_type=t.device.type, enabled=False):
            d_lift = tower.synthesize_detail(d_sub[:, 0:1], d_sub[:, 1:2], d_sub[:, 2:3])
        d_spa = F.pixel_shuffle(self.spa_head(t), 2).float()

        feat_t = _resample(self.feat_proj(t), (th, tw))
        spa_t = _resample(self.spa_proj(spa_feats), (th, tw))
        stats_t = _resample(stats, (th, tw))
        v_t = _resample(v, (th, tw))
        fused = self.fusion([d_lift, d_spa], [feat_t, spa_t], v_t)
        gate_in = torch.cat([feat_t, stats_t.to(feat_t.dtype),
                             torch.log1p(v_t).to(feat_t.dtype)], dim=1)
        gate = torch.sigmoid(self.gate(gate_in)).float()
        return gate * fused, t

class G5_2(nn.Module):

    def __init__(self, task, scale, in_channels, out_channels, levels=3,
                 band_widths=(480, 640, 800), ll_width=960, ctx_ch=96, stat_ch=16,
                 spa_width=448, full_ch=512, sr_width=384, sr2_width=256,
                 grid_ch=96, msg_ch=96, dw_kernels=(5, 3, 3)):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError("G5_2 supports only 'denoise' and 'sr' tasks")
        if task == "denoise" and scale != 1:
            raise ValueError("G5_2 denoise requires scale == 1")
        if task == "sr" and scale not in (2, 4):
            raise ValueError("G5_2 sr requires scale in (2, 4)")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G5_2 requires in_channels == out_channels == 1")
        if not 2 <= levels <= 4:
            raise ValueError("levels must be within [2, 4]")
        if len(dw_kernels) != levels or any(k < 3 or k % 2 == 0 for k in dw_kernels):
            raise ValueError("dw_kernels needs one odd entry (>= 3) per level")
        if len(band_widths) != levels or min(band_widths) < 16 or ll_width < 16:
            raise ValueError("band_widths needs one entry (>= 16) per level plus ll_width")
        if min(spa_width, sr_width, sr2_width) < 16 or \
                min(ctx_ch, full_ch, stat_ch, grid_ch, msg_ch) < 4:
            raise ValueError("channel options are too small")
        self.task, self.scale, self.levels = task, scale, levels
        self.tower = LiftingTower(levels)
        self.currency = VarianceCurrency()

        self.proc_ll = SubbandProcessor(1, ll_width, ctx_ch, stat_ch, use_ctx=False)
        self.band_proc = nn.ModuleList([
            SubbandProcessor(3, band_widths[i], ctx_ch, stat_ch, use_ctx=True,
                             dw_kernel=dw_kernels[i], emit_ctx=i > 0)
            for i in range(levels)])
        self.full_proj = nn.Conv2d(ll_width + sum(band_widths), full_ch, 1)
        self.spatial = SpatialContextTrack(spa_width, stat_ch)
        if task == "denoise":
            self.head_ll = _zero_conv(ll_width, 1)
            self.band_heads = nn.ModuleList([_zero_conv(band_widths[i], 3) for i in range(levels)])
            self.refine_full = CurrencyRefine(full_ch)
            self.refine_spa = CurrencyRefine(spa_width)
            self.head_spa = _zero_conv(spa_width, 1)
            self.fusion = BlueFusion((full_ch, spa_width))
        else:
            self.stage1 = DetailSynthesisStage(full_ch + spa_width + 5, sr_width, spa_width, grid_ch)
            if scale == 4:

                self.msg1 = nn.Conv2d(sr_width, msg_ch, 1)
                self.msg_spa = nn.Conv2d(spa_width, msg_ch, 1)
                self.stage2 = DetailSynthesisStage(2 * msg_ch + 6, sr2_width, spa_width, grid_ch)

    def _pad_band(self, band, gh, gw):
        parts = []
        for t in band:
            if t.shape[-2] == 0 or t.shape[-1] == 0:
                parts.append(torch.zeros(t.shape[0], 1, gh, gw, dtype=t.dtype, device=t.device))
                continue
            ph, pw = gh - t.shape[-2], gw - t.shape[-1]

            if (ph and t.shape[-2] == 1) or (pw and t.shape[-1] == 1):
                parts.append(F.pad(t, (0, pw, 0, ph)))
            else:
                parts.append(F.pad(t, (0, pw, 0, ph), mode="replicate"))
        return torch.cat(parts, dim=1)

    def forward(self, lq):
        if not torch.is_tensor(lq) or lq.ndim != 4 or lq.shape[1] != 1:
            raise ValueError("G5_2.forward expects a [B, 1, H, W] tensor")
        y = lq.float()
        h, w = y.shape[-2:]
        dev = y.device.type

        with torch.autocast(device_type=dev, enabled=False):
            v, stats, _ = self.currency(y)
            y_stab = y / (v.sqrt() + 1.0e-6)
            ll, bands = self.tower.analysis(y)
        grids = [(max(lh.shape[-2], hl.shape[-2], hh.shape[-2]),
                  max(lh.shape[-1], hl.shape[-1], hh.shape[-1])) for lh, hl, hh in bands]

        f, ctx = self.proc_ll(ll, _resample(stats, ll.shape[-2:], "area"))
        outs = [f.float()]
        ctx = ctx.float() if ctx is not None else None
        for idx in range(self.levels - 1, -1, -1):
            gh, gw = grids[idx]
            band_in = self._pad_band(bands[idx], gh, gw)
            ctx_up = None if ctx is None else _resample(ctx, (gh, gw))
            f, ctx = self.band_proc[idx](band_in, _resample(stats, (gh, gw), "area"), ctx_up)
            outs.append(f.float())
            ctx = ctx.float() if ctx is not None else None
        full = self.full_proj(torch.cat([_resample(f, (h, w)) for f in outs], dim=1)).float()
        spa = self.spatial(y, y_stab, stats).float()
        if self.task == "denoise":
            return self._forward_denoise(y, v, stats, ll, bands, outs, full, spa)
        return self._forward_sr(y, v, stats, full, spa)

    def _forward_denoise(self, y, v, stats, ll, bands, outs, full, spa):

        delta_ll = self.head_ll(outs[0]).float()
        delta_bands = []
        empty_link = None
        for idx in range(self.levels):
            d3 = self.band_heads[idx](outs[self.levels - idx]).float()
            lh, hl, hh = bands[idx]
            delta_bands.append((d3[:, 0:1, : lh.shape[-2], : lh.shape[-1]],
                                d3[:, 1:2, : hl.shape[-2], : hl.shape[-1]],
                                d3[:, 2:3, : hh.shape[-2], : hh.shape[-1]]))
            if lh.shape[-2] == 0 or lh.shape[-1] == 0 or hl.shape[-2] == 0 or \
                    hl.shape[-1] == 0 or hh.shape[-2] == 0 or hh.shape[-1] == 0:

                empty_link = d3.sum() if empty_link is None else empty_link + d3.sum()
        with torch.autocast(device_type=y.device.type, enabled=False):
            delta_lift = self.tower.reconstruct(delta_ll, delta_bands)
        r_full = self.refine_full(full, stats)
        r_spa = self.refine_spa(spa, stats)
        delta_spa = self.head_spa(r_spa).float()
        pred = y + self.fusion([delta_spa, delta_lift], [r_full, r_spa], v)
        if empty_link is not None:
            pred = pred + 0.0 * empty_link
        return pred[..., : y.shape[-2], : y.shape[-1]].contiguous().float()

    def _forward_sr(self, y, v, stats, full, spa):
        s = self.scale
        h, w = y.shape[-2:]
        stage_in = torch.cat([full, spa, stats, torch.log1p(v)], dim=1)
        d1, t1 = self.stage1(stage_in, spa, stats, v, self.tower)
        if s == 2:
            base = _upsample_base(y, (h * 2, w * 2))
            pred = base + d1
        else:
            h2, w2 = h * 2, w * 2
            v2 = _resample(v, (h2, w2))
            stats2 = _resample(stats, (h2, w2))

            m1 = _resample(self.msg1(t1), (h2, w2))
            m2 = _resample(self.msg_spa(spa), (h2, w2))
            stage2_in = torch.cat([m1, m2, stats2, torch.log1p(v2), d1], dim=1)
            d2, _ = self.stage2(stage2_in, spa, stats2, v2, self.tower)
            base = _upsample_base(y, (h * 4, w * 4))
            pred = base + _resample(d1, (h * 4, w * 4)) + d2
        return pred[..., : h * s, : w * s].contiguous().float()
