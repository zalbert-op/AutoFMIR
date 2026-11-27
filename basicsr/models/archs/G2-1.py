import math
import torch
import torch.nn.functional as F
from torch import nn

def _conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1)

def _window_partition(x, ws):
    b, c, h, w = x.shape
    x = x.view(b, c, h // ws, ws, w // ws, ws)
    x = x.permute(0, 2, 4, 3, 5, 1)
    return x.reshape(b * (h // ws) * (w // ws), ws * ws, c)

def _window_reverse(t, ws, h, w):
    n = (h // ws) * (w // ws)
    b = t.shape[0] // n
    c = t.shape[-1]
    t = t.view(b, h // ws, w // ws, ws, ws, c)
    t = t.permute(0, 5, 1, 3, 2, 4)
    return t.reshape(b, c, h, w)

def _tokenize(x, ws):
    b, c, h, w = x.shape
    if ws is None:
        return x.flatten(2).transpose(1, 2)
    return _window_partition(x, ws)

def _detokenize(t, x_shape, ws):
    b, c, h, w = x_shape
    if ws is None:
        return t.transpose(1, 2).reshape(b, c, h, w)
    return _window_reverse(t, ws, h, w)

@torch.no_grad()
def build_key_graph(tokens, k):
    with torch.no_grad(), torch.autocast(device_type=tokens.device.type, enabled=False):

        g = F.normalize(tokens.float(), dim=-1, eps=1e-6)
        sim = torch.bmm(g, g.transpose(1, 2))
        n = sim.shape[-1]
        if n == 1:
            return torch.zeros(*sim.shape[:2], 1, dtype=torch.long, device=sim.device)
        eye = torch.eye(n, dtype=torch.bool, device=sim.device)
        sim = sim.masked_fill(eye, float("-inf"))
        kk = max(1, min(k, n - 1))
        idx = sim.topk(kk, dim=-1).indices
    return idx

def gather_neighbors(t, idx):
    k = idx.shape[-1]
    d = t.shape[-1]
    expanded = t.unsqueeze(2).expand(-1, -1, k, -1)
    return torch.gather(expanded, 1, idx.unsqueeze(-1).expand(-1, -1, -1, d))

class KeyGraphAttn(nn.Module):

    def __init__(self, channels, dim_kg=None):
        super().__init__()
        dk = dim_kg or max(32, channels // 2)
        self.q = nn.Linear(channels, dk)
        self.k = nn.Linear(channels, dk)
        self.v = nn.Linear(channels, dk)
        self.out = nn.Linear(dk, channels)
        self.scale = dk ** -0.5

    def forward(self, tokens, idx):
        q = self.q(tokens)
        k_nb = gather_neighbors(self.k(tokens), idx)
        v_nb = gather_neighbors(self.v(tokens), idx)
        logits = torch.matmul(q.unsqueeze(-2), k_nb.transpose(-1, -2)).squeeze(-2)
        attn = torch.softmax(logits.float() * self.scale, dim=-1).to(v_nb.dtype)
        out = torch.matmul(attn.unsqueeze(-2), v_nb).squeeze(-2)
        return self.out(out)

class TokenDictAttn(nn.Module):

    def __init__(self, channels, n_entries, d_r=64):
        super().__init__()
        self.w_q = nn.Linear(channels, d_r, bias=False)
        self.w_k = nn.Linear(channels, d_r, bias=False)
        self.w_v = nn.Linear(channels, channels, bias=False)
        self.tau = nn.Parameter(torch.tensor(0.5413))
        self.lnM = math.log(n_entries)

    def forward(self, tokens, dictionary):
        with torch.autocast(device_type=tokens.device.type, enabled=False):

            q = F.normalize(self.w_q(tokens).float(), dim=-1, eps=1e-6)
            kd = F.normalize(self.w_k(dictionary).float(), dim=-1, eps=1e-6)
            sim = torch.matmul(q, kd.t())
            tau_eff = 1.0 + F.softplus(self.tau.float()) * self.lnM
            attn = torch.softmax(sim * tau_eff, dim=-1)
        attn = attn.to(tokens.dtype)
        vd = self.w_v(dictionary)
        out = torch.matmul(attn, vd.to(attn.dtype))
        return out

class ConvFFN(nn.Module):

    def __init__(self, channels, expand=3):
        super().__init__()
        hid = channels * expand
        self.net = nn.Sequential(
            nn.Conv2d(channels, hid, 1),
            nn.Conv2d(hid, hid, 3, padding=1, groups=hid),
            nn.GELU(),
            nn.Conv2d(hid, channels, 1))

    def forward(self, x):
        return self.net(x)

class DualMemoryLayer(nn.Module):

    def __init__(self, channels, k, window, n_entries, d_r=64, use_kg=True, use_tdca=True):
        super().__init__()
        self.window, self.k = window, k
        self.norm1 = nn.GroupNorm(1, channels)
        self.kg = KeyGraphAttn(channels) if use_kg else None
        self.tdca = TokenDictAttn(channels, n_entries, d_r) if use_tdca else None
        self.norm2 = nn.GroupNorm(1, channels)
        self.ffn = ConvFFN(channels)

    def forward(self, x, idx, dictionary):
        b, c, h, w = x.shape
        ws = self.window
        h_in, w_in = h, w
        if ws is not None and (h % ws or w % ws):
            ph, pw = -h % ws, -w % ws

            x = F.pad(x, (0, pw, 0, ph))
            h, w = x.shape[-2:]
        tokens = _tokenize(self.norm1(x), ws)
        y = 0.0
        if self.kg is not None:
            if idx is None:

                idx = build_key_graph(_tokenize(x, ws).detach(), self.k)
            kk = min(self.k, tokens.shape[1])
            idx_use = idx[..., :kk] if idx.shape[-1] >= kk else idx
            y = y + self.kg(tokens, idx_use)
        if self.tdca is not None:
            y = y + self.tdca(tokens, dictionary)
        x = x + _detokenize(y, (b, c, h, w), ws)
        x = x + self.ffn(self.norm2(x))
        return x[:, :, :h_in, :w_in] if (h_in != h or w_in != w) else x

class G2_1(nn.Module):

    MULT = 16

    def __init__(self, task, scale, in_channels=1, out_channels=1,
                 widths=(84, 168, 336, 672), enc_layers=(3, 3, 3, 4), dec_layers=(3, 3, 3),
                 windows=(16, 16, 16, None), k_graph=(16, 32, 64, 64),
                 dict_entries=(256, 256, 512, 512), d_r=64, hr_ch=112,
                 hr_dict_entries=128):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"G2_1: unsupported task {task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError("G2_1: denoise requires scale=1")
        if task == "sr" and scale != 2:
            raise ValueError("G2_1: only sr scale=2 is supported")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("G2_1 is single-channel grayscale only")
        self.task = task
        self.windows, self.k_graph = windows, k_graph
        self.stem = _conv3x3(1, widths[0])

        self.dicts = nn.ParameterDict({
            str(s): nn.Parameter(torch.randn(dict_entries[s], widths[s]))
            for s in range(4)})
        self.enc = nn.ModuleList([
            nn.ModuleList([DualMemoryLayer(widths[s], k_graph[s], windows[s],
                                           dict_entries[s], d_r)
                           for _ in range(enc_layers[s])]) for s in range(4)])
        self.down = nn.ModuleList([_conv3x3(widths[s], widths[s + 1], stride=2) for s in range(3)])
        self.up = nn.ModuleList([_conv3x3(widths[s + 1], widths[s]) for s in range(3)])
        self.fuse = nn.ModuleList([_conv3x3(2 * widths[s], widths[s]) for s in range(3)])
        self.dec = nn.ModuleList([
            nn.ModuleList([DualMemoryLayer(widths[s], k_graph[s], windows[s],
                                           dict_entries[s], d_r)
                           for _ in range(dec_layers[2 - s])]) for s in (2, 1, 0)])
        if task == "denoise":
            self.head = nn.Sequential(_conv3x3(widths[0], widths[0]), nn.GELU(),
                                      nn.Conv2d(widths[0], 1, 3, padding=1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        else:
            self.up_proj = _conv3x3(widths[0], hr_ch * 4)
            self.hr_dict = nn.Parameter(torch.randn(hr_dict_entries, hr_ch))
            self.hr_layer = DualMemoryLayer(hr_ch, k_graph[0], 16, hr_dict_entries,
                                            d_r, use_kg=False)
            self.hr_conv = nn.Sequential(_conv3x3(hr_ch, hr_ch), nn.GroupNorm(8, hr_ch),
                                         nn.GELU(), _conv3x3(hr_ch, hr_ch),
                                         nn.GroupNorm(8, hr_ch))
            self.hr_head = nn.Conv2d(hr_ch, 1, 3, padding=1)
            nn.init.zeros_(self.hr_head.weight)
            nn.init.zeros_(self.hr_head.bias)

    def _run_stage(self, layers, x, scale_idx):
        ws = self.windows[scale_idx]
        idx = None
        if any(layer.kg is not None for layer in layers):
            b, c, h, w = x.shape
            hh, ww = h, w
            xg = x
            if ws is not None and (h % ws or w % ws):
                xg = F.pad(x, (0, -w % ws, 0, -h % ws))
                hh, ww = xg.shape[-2:]
            with torch.no_grad():
                idx = build_key_graph(_tokenize(xg, ws), self.k_graph[scale_idx])
            del xg
        for layer in layers:
            x = layer(x, idx, self.dicts[str(scale_idx)])
        return x

    def _trunk(self, x):
        e = [None] * 4
        x = self.stem(x)
        e[0] = self._run_stage(self.enc[0], x, 0)
        x = self.down[0](e[0])
        e[1] = self._run_stage(self.enc[1], x, 1)
        x = self.down[1](e[1])
        e[2] = self._run_stage(self.enc[2], x, 2)
        x = self.down[2](e[2])
        x = self._run_stage(self.enc[3], x, 3)
        for j, s in enumerate((2, 1, 0)):
            x = F.interpolate(x, size=e[s].shape[-2:], mode="nearest")
            x = self.fuse[s](torch.cat([self.up[s](x), e[s]], dim=1))
            x = self._run_stage(self.dec[j], x, s)
        return x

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
            raise ValueError("G2_1 expects [B,1,H,W] input")
        lq_pad, (h, w) = self._pad(lq)
        feat = self._trunk(lq_pad)
        if self.task == "denoise":
            return (lq_pad + self.head(feat))[:, :, :h, :w]
        hr = F.pixel_shuffle(self.up_proj(feat), 2)
        hr = self.hr_layer(hr, None, self.hr_dict)
        hr = hr + self.hr_conv(hr)
        base = F.interpolate(lq_pad, scale_factor=2, mode="bicubic", align_corners=False)
        return (base + self.hr_head(hr))[:, :, : 2 * h, : 2 * w]
