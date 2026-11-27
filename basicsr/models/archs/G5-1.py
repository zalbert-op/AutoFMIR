import math
import torch
import torch.nn.functional as F
from torch import nn

def _conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=True)

class MonoSplineVST(nn.Module):

    def __init__(self, n_segments=64, z_lo=-0.25, z_hi=3.0, gat_a=1.0, gat_b=1.0 / 16.0,
                 stable_vst=False, min_slope=0.1, max_slope=4.0,
                 delta_limit=0.5, offset_limit=0.1):
        super().__init__()
        self.stable_vst = bool(stable_vst)
        self.min_slope, self.max_slope = float(min_slope), float(max_slope)
        self.delta_limit, self.offset_limit = float(delta_limit), float(offset_limit)
        if self.stable_vst:
            if not (0 < self.min_slope < self.max_slope < float('inf')):
                raise ValueError('VST bounds require 0 < min_slope < max_slope < inf')
            if not all(0 < v < float('inf') for v in (self.delta_limit, self.offset_limit)):
                raise ValueError('VST calibration limits must be positive and finite')
        self.n_segments = n_segments
        self.z_lo, self.z_hi = z_lo, z_hi
        self.delta = (z_hi - z_lo) / n_segments
        x = torch.linspace(z_lo, z_hi, n_segments + 1, dtype=torch.float32)
        with torch.no_grad():
            gat = lambda z: (2.0 / gat_a) * torch.sqrt(
                torch.clamp(gat_a * z + 3.0 * gat_a ** 2 / 8.0 + gat_b, min=0.0))
            y_t = gat(x)
            slopes = (y_t[1:] - y_t[:-1]) / self.delta
            u_init = torch.log(torch.expm1(slopes))
        if self.stable_vst:
            if not bool(((slopes > self.min_slope) & (slopes < self.max_slope)).all()):
                raise ValueError('VST bounds must contain every initial GAT segment slope')
            p = (slopes - self.min_slope) / (self.max_slope - self.min_slope)

            self.slope_logits = nn.Parameter(torch.logit(p))
        else:
            self.u_base = nn.Parameter(u_init)
        self.c0 = nn.Parameter(torch.tensor(float(y_t[0])), requires_grad=not self.stable_vst)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        incompatible = 'u_base' if self.stable_vst else 'slope_logits'
        if prefix + incompatible in state_dict:
            error_msgs.append(
                prefix + 'VST checkpoint mode mismatch: stable_vst=True and legacy '
                'weights are not interchangeable, even with strict=False. '
                'Start stable_v2 from scratch or load its own checkpoint.')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def _knots(self, device):

        return torch.linspace(self.z_lo, self.z_hi, self.n_segments + 1,
                              dtype=torch.float32, device=device)

    def build(self, du=None, dc0=None):
        base = self.slope_logits if self.stable_vst else self.u_base
        u = base.float().unsqueeze(0)
        c0 = self.c0.float().reshape(1, 1)
        if du is not None:
            limit = self.delta_limit if self.stable_vst else 4.0
            u = u + limit * torch.tanh(du.float() / limit)
            offset = dc0.float().reshape(-1, 1)
            if self.stable_vst:
                offset = self.offset_limit * torch.tanh(offset / self.offset_limit)
            c0 = c0 + offset
        if self.stable_vst:
            m = self.min_slope + (self.max_slope - self.min_slope) * torch.sigmoid(u)
        else:
            m = F.softplus(u)

        y = torch.cat([c0, c0 + torch.cumsum(m * self.delta, dim=-1)], dim=-1)
        return m, y

    def forward(self, z, m, y):
        z32 = z.float()
        b, _, h, w = z32.shape
        zf = z32.reshape(b, -1)
        idx = torch.floor((zf - self.z_lo) / self.delta).long().clamp(0, self.n_segments - 1)
        m_i = torch.gather(m, 1, idx)
        y_i = torch.gather(y, 1, idx)
        x_i = self._knots(z.device)[idx]
        v = y_i + m_i * (zf - x_i)
        return v.reshape(b, 1, h, w).to(z.dtype)

    def inverse(self, v, m, y):
        v32 = v.float()
        b, _, h, w = v32.shape
        vf = v32.reshape(b, -1).contiguous()
        j = (torch.searchsorted(y.contiguous(), vf) - 1).clamp(0, self.n_segments - 1)
        m_j = torch.gather(m, 1, j).clamp_min(1e-8)
        y_j = torch.gather(y, 1, j)
        x_j = self._knots(v.device)[j]
        z = x_j + (vf - y_j) / m_j
        return z.reshape(b, 1, h, w).to(v.dtype)

class NoiseStatHead(nn.Module):

    WINDOWS = (3, 9, 25)
    REGION = 16

    def __init__(self, width=40, n_segments=64, noise_ch=8, stable_vst=False,
                 alpha_limit=0.05, beta_limit=0.05, noise_floor_var_init=1e-5):
        super().__init__()
        self.stable_vst = bool(stable_vst)
        self.alpha_limit, self.beta_limit = float(alpha_limit), float(beta_limit)
        if self.stable_vst:
            if not all(0 < v < float('inf') for v in
                       (self.alpha_limit, self.beta_limit, noise_floor_var_init)):
                raise ValueError('Correction limits and noise_floor_var_init must be positive and finite')

            b = float(noise_floor_var_init)
            self.noise_floor_raw = nn.Parameter(torch.tensor(b + math.log(-math.expm1(-b))))
        cin = 1 + 2 * len(self.WINDOWS) + 2
        self.noise_ch = noise_ch
        self.body = nn.Sequential(
            _conv3x3(cin, width), nn.GroupNorm(8, width), nn.GELU(),
            _conv3x3(width, width), nn.GroupNorm(8, width), nn.GELU(),
            _conv3x3(width, width), nn.GroupNorm(8, width), nn.GELU(),
        )
        self.map_head = nn.Conv2d(width, noise_ch + 1, 1)
        self.global_head = nn.Linear(width, n_segments + 3)
        nn.init.zeros_(self.global_head.weight)
        nn.init.zeros_(self.global_head.bias)

    def forward(self, z, return_parts=False, s_rms=None):
        z32 = z.float()
        feats = [z32]
        mean3 = None
        for k in self.WINDOWS:
            p = F.pad(z32, (k // 2,) * 4, mode="replicate")
            mean = F.avg_pool2d(p, k, stride=1)
            var = F.avg_pool2d(F.pad(z32 * z32, (k // 2,) * 4, mode="replicate"), k, stride=1) - mean * mean
            std = (var.clamp_min(0) + 1e-8).sqrt()
            if k == 3:
                mean3 = mean
            feats += [mean, std]
        rc = math.ceil(z32.shape[-2] / self.REGION), math.ceil(z32.shape[-1] / self.REGION)
        r_mean = F.adaptive_avg_pool2d(z32, rc)
        r_var = F.adaptive_avg_pool2d(z32 * z32, rc) - r_mean * r_mean
        m_up = F.interpolate(r_mean, size=z32.shape[-2:], mode="bilinear", align_corners=False)
        feats += [m_up,
                  F.interpolate((r_var.clamp_min(0) + 1e-8).sqrt(), size=z32.shape[-2:],
                                mode="bilinear", align_corners=False)]
        act = self.body(torch.cat(feats, dim=1).to(z.dtype))
        raw = self.map_head(act)

        k_g = F.softplus(raw[:, 0:1].float())
        k_p = F.softplus(raw[:, 1:2].float()) + 1e-6
        s_est = mean3.clamp_min(0)
        var_map = (k_g * m_up) ** 2 + m_up * s_est / k_p
        floor_y = floor_z = None
        if self.stable_vst:
            if s_rms is None or s_rms.shape != (z.shape[0], 1, 1, 1):
                raise ValueError('stable_vst requires s_rms with shape [B,1,1,1]')
            floor_y = F.softplus(self.noise_floor_raw.float())

            floor_z = floor_y / s_rms.float().square().clamp_min(1e-6)
            var_map = var_map + floor_z
        m_std = (var_map + 1e-8).sqrt()
        noise_map = torch.cat([m_std.to(act.dtype), raw[:, 2:]], dim=1)
        g = act.float().mean(dim=(-2, -1))
        out = self.global_head(g.to(self.global_head.weight.dtype))
        du = out[:, : self.global_head.out_features - 3]
        dc0, alpha, beta = out[:, -3:-2], out[:, -2:-1], out[:, -1:]
        if self.stable_vst:
            alpha = self.alpha_limit * torch.tanh(alpha.float() / self.alpha_limit)
            beta = self.beta_limit * torch.tanh(beta.float() / self.beta_limit)
        shape = (z.shape[0], 1, 1, 1)
        result = (noise_map, du, dc0.reshape(-1), alpha.reshape(shape).to(z.dtype),
                  beta.reshape(shape).to(z.dtype))
        if return_parts:
            parts = {"k_g": k_g, "k_p": k_p, "M": m_up, "s_est": s_est,
                     "m_std": m_std}
            if self.stable_vst:
                parts.update(noise_floor_var_y=floor_y, noise_floor_var_z=floor_z)
            result = result + (parts,)
        return result

class FiLMResBlock(nn.Module):

    def __init__(self, channels, noise_ch, identity_film=False,
                 film_gain_limit=0.1, film_bias_limit=0.1, residual_scale_init=0.1):
        super().__init__()
        self.identity_film = bool(identity_film)
        self.film_gain_limit = float(film_gain_limit)
        self.film_bias_limit = float(film_bias_limit)
        if self.identity_film:
            if not all(math.isfinite(v) and v > 0 for v in
                       (film_gain_limit, film_bias_limit, residual_scale_init)):
                raise ValueError("FiLM limits and residual_scale_init must be finite and positive")
            if film_gain_limit >= 1:
                raise ValueError("film_gain_limit must be < 1 to keep modulation gain positive")
            self.res_scale = nn.Parameter(torch.full((1, channels, 1, 1),
                                                     float(residual_scale_init)))
        self.film = nn.Conv2d(noise_ch, 2 * channels, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.conv1 = _conv3x3(channels, channels)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = _conv3x3(channels, channels)
        self.norm2 = nn.GroupNorm(8, channels)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):

        if (prefix + 'res_scale' in state_dict) != self.identity_film:
            error_msgs.append(prefix + 'FiLM checkpoint mode mismatch: identity_film must '
                              'match the checkpoint; start the changed architecture as a new run.')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def forward(self, h, m):
        identity = h
        gamma, beta = self.film(m).chunk(2, dim=1)
        if self.identity_film:
            gamma = self.film_gain_limit * torch.tanh(gamma / self.film_gain_limit)
            beta = self.film_bias_limit * torch.tanh(beta / self.film_bias_limit)
        h = h * (1.0 + gamma) + beta
        y = self.conv2(F.gelu(self.norm1(self.conv1(h))))
        if self.identity_film:
            return identity + self.res_scale * self.norm2(y)
        return h + self.norm2(y)

class ChannelGate(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1), nn.GELU(),
            nn.Conv2d(channels // reduction, channels, 1))
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, h):
        s = h.mean(dim=(-2, -1), keepdim=True)
        return h * (2.0 * torch.sigmoid(self.fc(s)))

class CondUNet(nn.Module):

    def __init__(self, in_ch=1, width=64, noise_ch=8, blocks=(2, 2, 2, 2),
                 identity_film=False, film_gain_limit=0.1, film_bias_limit=0.1,
                 residual_scale_init=0.1):
        super().__init__()
        block_args = dict(identity_film=identity_film, film_gain_limit=film_gain_limit,
                          film_bias_limit=film_bias_limit, residual_scale_init=residual_scale_init)
        widths = [width * (2 ** i) for i in range(4)]
        self.stem = _conv3x3(in_ch, widths[0])
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, c in enumerate(widths):
            self.enc_blocks.append(nn.ModuleList(
                [FiLMResBlock(c, noise_ch, **block_args) for _ in range(blocks[i])]))
            if i < 3:
                self.downs.append(_conv3x3(c, widths[i + 1], stride=2))
        self.bottleneck = nn.ModuleList([
            FiLMResBlock(widths[3], noise_ch, **block_args), ChannelGate(widths[3]),
            FiLMResBlock(widths[3], noise_ch, **block_args)])
        self.ups = nn.ModuleList()
        self.fuse = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in (2, 1, 0):
            self.ups.append(_conv3x3(widths[i + 1], widths[i]))
            self.fuse.append(_conv3x3(2 * widths[i], widths[i]))
            self.dec_blocks.append(nn.ModuleList(
                [FiLMResBlock(widths[i], noise_ch, **block_args) for _ in range(blocks[i])]))
        self.head = nn.Conv2d(widths[0], in_ch, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _pool_to(m, ref):
        return F.adaptive_avg_pool2d(m, ref.shape[-2:])

    def forward(self, v, m, need_feat=True):
        h = self.stem(v)
        skips = []
        for i in range(4):
            for blk in self.enc_blocks[i]:
                h = blk(h, self._pool_to(m, h))
            skips.append(h)
            if i < 3:
                h = self.downs[i](h)
        h = self.bottleneck[0](h, self._pool_to(m, h))
        h = self.bottleneck[1](h)
        h = self.bottleneck[2](h, self._pool_to(m, h))
        for k, i in enumerate((2, 1, 0)):
            h = F.interpolate(h, size=skips[i].shape[-2:], mode="nearest")
            h = self.ups[k](h)
            h = self.fuse[k](torch.cat([h, skips[i]], dim=1))
            for blk in self.dec_blocks[k]:
                h = blk(h, self._pool_to(m, h))
        out = self.head(h)
        return (out, h) if need_feat else (out, None)

class G5_1(nn.Module):

    INTERNAL_MULTIPLE = 8

    def __init__(self, task, scale, in_channels=1, out_channels=1, width=64,
                 n_segments=64, noise_ch=8, stat_width=40, hr_width=96, hr_blocks=2,
                 blocks=(2, 2, 3, 2), stable_vst=False,
                 vst_min_slope=0.1, vst_max_slope=4.0, vst_delta_limit=0.5,
                 vst_offset_limit=0.1, vst_alpha_limit=0.05, vst_beta_limit=0.05,
                 noise_floor_var_init=1e-5, identity_film=False,
                 film_gain_limit=0.1, film_bias_limit=0.1, residual_scale_init=0.1):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"G5_1: unsupported task {task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError("G5_1: denoise requires scale=1")
        if task == "sr" and scale != 2:
            raise ValueError("G5_1: only sr scale=2 is supported")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G5_1 is single-channel grayscale only")
        self.task = task
        self.eps = 1e-6
        self.stable_vst = bool(stable_vst)
        self.identity_film = bool(identity_film)
        self.stat = NoiseStatHead(stat_width, n_segments, noise_ch, stable_vst=self.stable_vst,
                                  alpha_limit=vst_alpha_limit, beta_limit=vst_beta_limit,
                                  noise_floor_var_init=noise_floor_var_init)
        self.vst = MonoSplineVST(n_segments=n_segments, stable_vst=self.stable_vst,
                                 min_slope=vst_min_slope, max_slope=vst_max_slope,
                                 delta_limit=vst_delta_limit, offset_limit=vst_offset_limit)
        block_args = dict(identity_film=self.identity_film, film_gain_limit=film_gain_limit,
                          film_bias_limit=film_bias_limit, residual_scale_init=residual_scale_init)
        self.trunk = CondUNet(1, width, noise_ch, blocks=blocks, **block_args)
        if task == "sr":
            self.up_proj = _conv3x3(width, hr_width * 4)
            self.hr_blocks = nn.ModuleList([FiLMResBlock(hr_width, noise_ch, **block_args)
                                           for _ in range(hr_blocks)])
            self.hr_norm = nn.GroupNorm(8, hr_width)
            self.hr_head = nn.Conv2d(hr_width, 1, 3, padding=1)
            nn.init.zeros_(self.hr_head.weight)
            nn.init.zeros_(self.hr_head.bias)

    def _pad_to_multiple(self, *tensors):
        h, w = tensors[0].shape[-2:]
        ph = math.ceil(h / self.INTERNAL_MULTIPLE) * self.INTERNAL_MULTIPLE - h
        pw = math.ceil(w / self.INTERNAL_MULTIPLE) * self.INTERNAL_MULTIPLE - w
        out = [F.pad(t, (0, pw, 0, ph), mode="replicate") for t in tensors]
        return out, (h, w)

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != 1:
            raise ValueError("G5_1 expects [B,1,H,W] input")
        s_rms = torch.sqrt(lq.float().pow(2).mean(dim=(1, 2, 3), keepdim=True) + self.eps)
        z = (lq.float() / s_rms).to(lq.dtype)
        noise_map, du, dc0, alpha, beta = self.stat(z, s_rms=s_rms)
        m_tab, y_tab = self.vst.build(du, dc0)
        v = self.vst.forward(z, m_tab, y_tab)
        (v_pad, m_pad), (h0, w0) = self._pad_to_multiple(v, noise_map)
        trunk_out, feat = self.trunk(v_pad, m_pad, need_feat=(self.task == "sr"))
        v_hat_lr = v_pad + trunk_out
        if self.task == "denoise":
            v_use = v_hat_lr[:, :, :h0, :w0]
            inverse = self.vst.inverse(v_use, m_tab, y_tab).float()
            s_hat = inverse + alpha.float() * v_use.float() + beta.float()
            probe = getattr(self, '_gradient_probe', None)
            if probe is not None:
                probe.observe_vst(s_rms, v_use, m_tab, y_tab, alpha, beta, inverse, lq)
            return (s_hat * s_rms).to(lq.dtype)

        feat = feat[:, :, :h0, :w0]
        v_base = F.interpolate(v_hat_lr[:, :, :h0, :w0], scale_factor=2, mode="bilinear",
                               align_corners=False)
        hr = F.pixel_shuffle(self.up_proj(feat), 2)
        m_up = F.interpolate(noise_map[:, :, :h0, :w0], scale_factor=2, mode="bilinear",
                             align_corners=False)
        for blk in self.hr_blocks:
            hr = blk(hr, m_up)
        delta = self.hr_head(F.gelu(self.hr_norm(hr)))
        v_hat_hr = v_base + delta
        s_hat = self.vst.inverse(v_hat_hr, m_tab, y_tab).float() \
            + alpha.float() * v_hat_hr.float() + beta.float()
        return (s_hat * s_rms).to(lq.dtype)
