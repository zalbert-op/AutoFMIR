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

class ObservationBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + 0.1 * self.body(x)

class ObservationEncoder(nn.Module):
    def __init__(self, fine, state, coarse):
        super().__init__()
        self.stem = nn.Conv2d(1, fine, 3, padding=1)
        self.full = ObservationBlock(fine)
        self.down1 = nn.Conv2d(fine, state, 3, stride=2, padding=1)
        self.half_level = ObservationBlock(state)
        self.down2 = nn.Conv2d(state, coarse, 3, stride=2, padding=1)
        self.quarter = ObservationBlock(coarse)

    def forward(self, lq):
        fine = self.full(self.stem(lq))
        state = self.half_level(self.down1(fine))
        return fine, state, self.quarter(self.down2(state))

class ImageConditioning(nn.Module):
    def __init__(self, fine, state, iteration):
        super().__init__()
        self.iteration = iteration
        self.image = nn.Sequential(nn.Conv2d(min(iteration + 1, 3), fine, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(fine, state, 3, stride=2, padding=1))
        self.statistics = nn.Sequential(nn.Linear(2 if iteration == 0 else 4, state), nn.GELU(),
                                         nn.Linear(state, 2 * state))

    def forward(self, lq, estimate, previous_delta, memory):

        z, delta = estimate.float(), previous_delta.float()
        mean_z = z.mean((2, 3))
        std_z = (z.var((2, 3), unbiased=False) + 1e-6).sqrt()
        if self.iteration == 0:
            image_input = lq
            stats = torch.cat((mean_z, std_z), dim=1)
        else:
            mean_d = delta.mean((2, 3))
            std_d = (delta.var((2, 3), unbiased=False) + 1e-6).sqrt()
            stats = torch.cat((mean_z, std_z, mean_d, std_d), dim=1)

            inputs = (lq, estimate) if self.iteration == 1 else (lq, estimate, previous_delta)
            image_input = torch.cat(inputs, dim=1)
        gain, bias = self.statistics(stats).chunk(2, dim=1)
        condition = self.image(image_input)
        return memory * (1 + 0.1 * gain.tanh()[..., None, None]) + condition + 0.1 * bias[..., None, None]

class SpatialUpdate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = PixelNorm(channels)
        self.gates = nn.Conv2d(3 * channels, 2 * channels, 1)
        self.candidate = nn.Conv2d(3 * channels, channels, 3, padding=1)
        self.refine = LocalGatedBlock(channels)

    def forward(self, memory, observation, context):
        inputs = torch.cat((self.norm(memory), observation, context), dim=1)
        reset, write = self.gates(inputs).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((reset * memory, observation, context), dim=1)).tanh()
        return self.refine((1 - write) * memory + write * candidate)

def power_kernel(logits):
    z = logits.float()
    z = z / z.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    weights = z.abs().pow(3) + 1e-6
    return weights / weights.sum(dim=1, keepdim=True)

def apply_kernel(image, weights, dilation):
    b, c, h, w = image.shape
    padded = F.pad(image.float(), (dilation,) * 4, mode="replicate")
    patches = F.unfold(padded, 3, dilation=dilation).reshape(b, c, 9, h, w)
    return (patches * weights[:, None]).sum(dim=2).to(image.dtype)

class InnovationHead(nn.Module):
    def __init__(self, fine, state, initial):
        super().__init__()
        self.initial = initial
        self.project = nn.Conv2d(state, fine, 1)
        self.fusion = nn.Sequential(nn.Conv2d(2 * fine + (1 if initial else 2), fine, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(fine, fine, 3, padding=1, groups=fine), nn.GELU())
        self.innovation = nn.Conv2d(fine, 1, 3, padding=1)

    def forward(self, memory, observation, lq, estimate):
        high = F.interpolate(self.project(memory), size=lq.shape[-2:], mode="bilinear", align_corners=False)
        inputs = (high, observation, lq) if self.initial else (high, observation, lq, estimate)
        features = self.fusion(torch.cat(inputs, dim=1))
        return features, self.innovation(features)

class KernelUpdate(nn.Module):
    def __init__(self, fine, dilation):
        super().__init__()
        self.kernel = nn.Conv2d(fine, 9, 3, padding=1)
        self.gate = nn.Conv2d(fine, 1, 3, padding=1)
        self.dilation = dilation

        with torch.no_grad():
            self.kernel.bias[4].add_(1.0)

    def forward(self, features, estimate, innovation):
        weights = power_kernel(self.kernel(features))
        filtered = apply_kernel(estimate, weights, self.dilation)
        blend = self.gate(features).sigmoid()
        return estimate + blend * (filtered - estimate) + 0.1 * innovation

class RestorationStage(nn.Module):
    def __init__(self, fine, state, coarse, atoms, dilation, iteration):
        super().__init__()
        self.condition = ImageConditioning(fine, state, iteration)
        self.to_coarse = nn.Conv2d(state, coarse, 3, stride=2, padding=1)
        self.exchange = DictionaryExchange(coarse, atoms)
        self.to_state = nn.Conv2d(coarse, state, 1)
        self.spatial = SpatialUpdate(state)
        self.innovation = InnovationHead(fine, state, initial=(iteration == 0))
        self.filter = KernelUpdate(fine, dilation)

    def forward(self, lq, estimate, previous_delta, memory, dictionary, observation):
        fine_obs, state_obs, coarse_obs = observation
        memory = self.condition(lq, estimate, previous_delta, memory)
        coarse, dictionary = self.exchange(self.to_coarse(memory) + coarse_obs, dictionary)
        context = F.interpolate(self.to_state(coarse), size=memory.shape[-2:], mode="bilinear", align_corners=False)
        memory = self.spatial(memory, state_obs, context)
        features, innovation = self.innovation(memory, fine_obs, lq, estimate)
        estimate = self.filter(features, estimate, innovation)
        return estimate, memory, dictionary, features

class OutputHead(nn.Module):
    def __init__(self, fine, scale):
        super().__init__()
        self.scale = scale
        self.lift = (nn.Sequential(nn.Conv2d(fine, 4 * fine, 3, padding=1), nn.PixelShuffle(2))
                     if scale == 2 else nn.Identity())
        self.refine = LocalGatedBlock(fine)
        self.output = nn.Conv2d(fine, 1, 3, padding=1)

    def forward(self, features, estimate):
        base = estimate if self.scale == 1 else F.interpolate(estimate, scale_factor=2, mode="bilinear", align_corners=False)
        return base + 0.1 * self.output(self.refine(self.lift(features)))

class G1_2(nn.Module):
    def __init__(self, task="denoise", scale=1, in_channels=1, out_channels=1,
                 channels=(160, 320, 512), dictionary_size=64, dilations=(1, 2, 1)):
        super().__init__()
        if (task, scale) not in (("denoise", 1), ("sr", 2)) or type(scale) is not int:
            raise ValueError("Supported configurations: denoise/1 and sr/2")
        if in_channels != 1 or out_channels != 1:
            raise ValueError("BioRestore02_Orin3 requires one input and one output channel")
        if len(channels) != 3 or any(type(c) is not int or c < 4 or c % 4 for c in channels):
            raise ValueError("channels must contain three positive multiples of four")
        if type(dictionary_size) is not int or dictionary_size < 2:
            raise ValueError("dictionary_size must be an integer >= 2")
        if not dilations or any(type(d) is not int or d < 1 for d in dilations):
            raise ValueError("dilations must contain positive integers")
        self.task, self.scale = task, scale
        fine, state, coarse = channels
        self.observation = ObservationEncoder(fine, state, coarse)
        self.dictionary = nn.Parameter(torch.randn(1, dictionary_size, coarse) * 0.02)
        self.stages = nn.ModuleList(RestorationStage(fine, state, coarse, dictionary_size, d, i)
                                    for i, d in enumerate(dilations))
        self.reconstruction = OutputHead(fine, scale)

        _head = self.reconstruction.output
        nn.init.zeros_(_head.weight)
        nn.init.zeros_(_head.bias)

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != 1 or min(lq.shape[-2:]) < 4 or any(n % 4 for n in lq.shape[-2:]):
            raise ValueError("Expected [B,1,H,W] with H,W >= 4 and divisible by 4; use framework padding")
        observation = self.observation(lq)
        memory = observation[1]
        estimate, previous_delta = lq, torch.zeros_like(lq)
        dictionary = self.dictionary.expand(lq.shape[0], -1, -1)
        for stage in self.stages:
            previous = estimate
            estimate, memory, dictionary, features = stage(lq, estimate, previous_delta, memory, dictionary, observation)
            previous_delta = estimate - previous
        return self.reconstruction(features, estimate)
