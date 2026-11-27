import torch
from torch import nn
from torch.nn import functional as F

class PixelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        z = x.float()
        var, mean = torch.var_mean(z, dim=1, unbiased=False, keepdim=True)
        return ((z - mean) * torch.rsqrt(var + 1e-5) * self.weight + self.bias).to(x.dtype)

def haar_split(x):
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    low = (a + b + c + d) * 0.5
    high = torch.cat(((-a - b + c + d) * 0.5,
                      (-a + b - c + d) * 0.5,
                      (a - b - c + d) * 0.5), dim=1)
    return low, high

def haar_merge(low, high):
    h, v, d = high.chunk(3, dim=1)
    pixels = torch.stack((low - h - v + d, low - h + v - d,
                          low + h - v - d, low + h + v + d), dim=2) * 0.5
    return F.pixel_shuffle(pixels.flatten(1, 2), 2)

class LocalGatedBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = PixelNorm(channels)
        self.expand = nn.Conv2d(channels, 4 * channels, 1)
        self.spatial = nn.Conv2d(4 * channels, 4 * channels, 3, padding=1, groups=4 * channels)
        self.project = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x):
        a, b = self.spatial(self.expand(self.norm(x))).chunk(2, dim=1)
        return x + 0.1 * self.project(F.gelu(a) * b)

class FourierMixer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = PixelNorm(channels)
        self.pre = nn.Conv2d(channels, channels, 1)
        self.frequency = nn.Conv2d(2 * channels, 2 * channels, 1)
        self.post = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        z = self.pre(self.norm(x))

        with torch.autocast(device_type=x.device.type, enabled=False):
            f = torch.fft.rfft2(z.float(), norm="ortho")
            packed = torch.cat((f.real, f.imag), dim=1)
            packed = F.gelu(F.conv2d(packed, self.frequency.weight.float(),
                                     self.frequency.bias.float()))
            real, imag = packed.chunk(2, dim=1)
            z = torch.fft.irfft2(torch.complex(real, imag), s=x.shape[-2:], norm="ortho")
        return x + 0.1 * self.post(z.to(x.dtype))

class DictionaryExchange(nn.Module):
    def __init__(self, channels, atoms):
        super().__init__()
        self.norm = PixelNorm(channels)
        self.dnorm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, channels // 4)
        self.key = nn.Linear(channels, channels // 4)
        self.value = nn.Linear(channels, channels)
        self.output = nn.Linear(channels, channels)
        self.write = nn.Linear(channels, channels)
        self.atom_mlp = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 2 * channels),
                                      nn.GELU(), nn.Linear(2 * channels, channels))
        self.local = LocalGatedBlock(channels)
        self.temperature = nn.Parameter(torch.tensor(-1.0))
        self.update_logit = nn.Parameter(torch.tensor(0.0))
        self.atoms = atoms

    def affinity(self, tokens, dictionary):
        q, k = self.query(tokens), self.key(self.dnorm(dictionary))
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
            return ((q @ k.transpose(-2, -1)) * (1 + 19 * self.temperature.sigmoid())).softmax(-1)

    def read(self, tokens, dictionary):
        a = self.affinity(tokens, dictionary)
        v = self.value(self.dnorm(dictionary))
        return self.output(a.to(v.dtype) @ v), a

    def forward(self, x, dictionary):
        b, c, h, w = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        message, a = self.read(tokens, dictionary)
        x = self.local(x + 0.1 * message.transpose(1, 2).reshape(b, c, h, w))
        updated = self.norm(x).flatten(2).transpose(1, 2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            reverse = F.layer_norm(a.float(), (self.atoms,)).transpose(1, 2).softmax(-1)
            summary = reverse @ updated.float()
        summary = self.write(summary.to(updated.dtype))
        summary = summary + 0.1 * self.atom_mlp(summary)
        rate = self.update_logit.sigmoid()
        dictionary = (1 - rate) * dictionary + rate * summary

        message, _ = self.read(updated, dictionary)
        return x + 0.1 * message.transpose(1, 2).reshape(b, c, h, w), dictionary

class WaveletAnalysis(nn.Module):
    def __init__(self, channels, next_channels):
        super().__init__()
        self.low = nn.Conv2d(channels, next_channels, 3, padding=1)
        self.detail_message = nn.Conv2d(3 * channels, next_channels, 1)

    def forward(self, x):
        low, high = haar_split(x)

        return self.low(low) + 0.1 * self.detail_message(high), (low, high)

class SubbandCoupling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.high_norm = PixelNorm(3 * channels)
        self.high_expand = nn.Conv2d(3 * channels, 6 * channels, 3, padding=1, groups=3)
        self.condition = nn.Conv2d(channels, 3 * channels, 1)
        self.high_project = nn.Conv2d(3 * channels, 3 * channels, 1, groups=3)
        self.low_update = nn.Sequential(nn.Conv2d(4 * channels, channels, 1), nn.GELU(),
                                        nn.Conv2d(channels, channels, 5, padding=2, groups=channels),
                                        nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, low, high):
        b, _, h, w = high.shape
        bands = self.high_expand(self.high_norm(high)).reshape(b, 3, 2, self.channels, h, w)
        value, gate = bands.unbind(dim=2)
        value, gate = value.flatten(1, 2), gate.flatten(1, 2)
        high = high + 0.1 * self.high_project(F.gelu(value) * torch.sigmoid(gate + self.condition(low)))
        low = low + 0.1 * self.low_update(torch.cat((low, high), dim=1))
        return low, high

class WaveletSynthesis(nn.Module):
    def __init__(self, channels, next_channels):
        super().__init__()
        self.from_coarse = nn.Conv2d(next_channels, channels, 1)
        self.couple = SubbandCoupling(channels)
        self.refine = LocalGatedBlock(channels)

    def forward(self, x, retained):
        low, high = retained
        low = low + self.from_coarse(x)
        low, high = self.couple(low, high)
        return self.refine(haar_merge(low, high))

class Reconstruction(nn.Module):
    def __init__(self, channels, scale):
        super().__init__()
        self.scale = scale
        if scale == 2:
            self.lift = nn.Sequential(nn.Conv2d(channels, 4 * channels, 3, padding=1), nn.PixelShuffle(2))
        else:
            self.lift = nn.Identity()
        self.refine = LocalGatedBlock(channels)
        self.predict = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, features, lq):
        base = lq if self.scale == 1 else F.interpolate(lq, scale_factor=2, mode="bilinear", align_corners=False)
        return base + self.predict(self.refine(self.lift(features)))

class G3_2(nn.Module):
    def __init__(self, task="denoise", scale=1, in_channels=1, out_channels=1,
                 channels=(96, 192, 384, 576), dictionary_size=64, global_rounds=2):
        super().__init__()
        if (task, scale) not in (("denoise", 1), ("sr", 2)) or type(scale) is not int:
            raise ValueError("Supported configurations: denoise/1 and sr/2")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("BioRestore01_Orin3 requires one input and one output channel")
        if len(channels) != 4 or any(type(c) is not int or c < 4 or c % 4 for c in channels):
            raise ValueError("channels must contain four positive multiples of four")
        if type(dictionary_size) is not int or dictionary_size < 2 or type(global_rounds) is not int or global_rounds < 1:
            raise ValueError("dictionary_size >= 2 and global_rounds >= 1 are required")
        self.task, self.scale = task, scale
        self.stem = nn.Conv2d(1, channels[0], 3, padding=1)
        self.encoder = nn.ModuleList(LocalGatedBlock(c) for c in channels[:-1])
        self.analysis = nn.ModuleList(WaveletAnalysis(c, d) for c, d in zip(channels[:-1], channels[1:]))
        self.dictionary = nn.Parameter(torch.randn(1, dictionary_size, channels[-1]) * 0.02)
        self.spectral = nn.ModuleList(FourierMixer(channels[-1]) for _ in range(global_rounds))
        self.exchange = nn.ModuleList(DictionaryExchange(channels[-1], dictionary_size) for _ in range(global_rounds))
        self.synthesis = nn.ModuleList(WaveletSynthesis(c, d) for c, d in zip(channels[:-1], channels[1:]))
        self.reconstruction = Reconstruction(channels[0], scale)

        _head = self.reconstruction.predict
        nn.init.zeros_(_head.weight)
        nn.init.zeros_(_head.bias)

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != 1 or min(lq.shape[-2:]) < 8 or any(n % 8 for n in lq.shape[-2:]):
            raise ValueError("Expected [B,1,H,W] with H,W >= 8 and divisible by 8; use framework padding")
        x, retained = self.stem(lq), []
        for local, down in zip(self.encoder, self.analysis):
            x, bands = down(local(x))
            retained.append(bands)
        dictionary = self.dictionary.expand(lq.shape[0], -1, -1)
        for spectral, exchange in zip(self.spectral, self.exchange):
            x, dictionary = exchange(spectral(x), dictionary)
        for i in (2, 1, 0):
            x = self.synthesis[i](x, retained[i])
        return self.reconstruction(x, lq)
