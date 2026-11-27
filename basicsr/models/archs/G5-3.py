import torch
from torch import nn
from torch.nn import functional as F

def _resize(value, height, width, mode="bilinear"):
    if value.shape[-2] == height and value.shape[-1] == width:
        return value
    if mode == "bilinear":
        return F.interpolate(value, size=(height, width), mode="bilinear", align_corners=False)
    return F.interpolate(value, size=(height, width), mode=mode)

def _area(value, factor):
    height, width = value.shape[-2:]
    keep_h, keep_w = max(1, height // factor) * factor, max(1, width // factor) * factor
    current_h, current_w = min(height, keep_h), min(width, keep_w)
    value = value[..., :current_h, :current_w]
    if current_h < keep_h or current_w < keep_w:
        value = F.pad(value, (0, keep_w - current_w, 0, keep_h - current_h), mode="replicate")
    return F.avg_pool2d(value, factor)

def _match(value, reference):
    return value if value.dtype == reference.dtype else value.to(reference.dtype)

def _local_statistics(value):
    mean = F.avg_pool2d(F.pad(value, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    second = F.avg_pool2d(F.pad(value * value, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    return mean, (second - mean * mean).clamp_min(0.0).sqrt()

class _ResidualBlock(nn.Module):

    def __init__(self, width, dilation=1, condition_channels=0):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.mod = nn.Conv2d(condition_channels, 2 * width, 1) if condition_channels else None

    def forward(self, value, condition=None):
        hidden = F.gelu(self.conv1(value))
        if self.mod is not None:
            gate, shift = self.mod(condition).chunk(2, dim=1)
            hidden = hidden * (1.0 + 0.5 * torch.tanh(gate)) + shift
        return value + F.gelu(self.conv2(hidden))

class _ChannelMixer(nn.Module):

    def __init__(self, width, ratio=6.0):
        super().__init__()
        hidden = int(round(width * ratio))
        self.norm = nn.GroupNorm(1, width)
        self.expand = nn.Conv2d(width, 2 * hidden, 1)
        self.project = nn.Conv2d(hidden, width, 1)

    def forward(self, value, condition=None):
        gate, content = self.expand(self.norm(value)).chunk(2, dim=1)
        return value + self.project(F.gelu(gate) * content)

class _PriorField(nn.Module):

    def __init__(self, in_channels, width, blocks, dilations=[1, 2, 4], out_width=16,
                 global_width=384, global_blocks=6, global_dilations=[2, 4], mixer_ratio=6.0):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, width, 3, padding=1)
        self.global_stem = nn.Conv2d(width, global_width, 3, padding=1)
        self.global_blocks = nn.ModuleList([
            (_ResidualBlock(global_width, int(global_dilations[(index // 2) % len(global_dilations)]))
             if index % 2 == 0 else _ChannelMixer(global_width, mixer_ratio))
            for index in range(int(global_blocks))])
        self.blocks = nn.ModuleList([
            (_ResidualBlock(width, int(dilations[(index // 2) % len(dilations)]), global_width)
             if index % 2 == 0 else _ChannelMixer(width, mixer_ratio))
            for index in range(int(blocks))])
        self.proj = nn.Conv2d(width, out_width, 1)

    def forward(self, value):
        field = self.stem(value)
        coarse = self.global_stem(_area(field, 2))
        for block in self.global_blocks:
            coarse = block(coarse)
        condition = _match(_resize(coarse, *field.shape[-2:]), field)
        for block in self.blocks:
            field = block(field, condition)
        return field, self.proj(field)

class _ObservationOperator(nn.Module):

    def __init__(self, size=5, stride=2, channels=1):
        super().__init__()
        self.size = int(size)
        self.stride = int(stride)
        self.channels = int(channels)
        self.padding = self.size // 2
        self.logits = nn.Parameter(torch.full((self.size, self.size), -12.0))
        with torch.no_grad():
            center = (self.size - 1) // 2
            self.logits[center:center + 2, center:center + 2] = -1.386

    def kernel(self):
        return torch.softmax(self.logits.reshape(-1), dim=0).reshape(self.size, self.size)

    def _weight(self, reference):
        weight = self.kernel().reshape(1, 1, self.size, self.size).to(reference.dtype)
        return weight.expand(self.channels, 1, self.size, self.size)

    def forward(self, state):
        image = state[:, :self.channels]
        return F.conv2d(image, self._weight(state), stride=self.stride, padding=self.padding,
                        groups=self.channels)

    def adjoint(self, residual, height, width):
        weight = self._weight(residual)
        out = F.conv_transpose2d(residual, weight, stride=self.stride, padding=self.padding,
                                 output_padding=self.stride - 1, groups=self.channels)

        if out.shape[-2] != height or out.shape[-1] != width:
            out = F.pad(out, (0, max(0, width - out.shape[-1]), 0, max(0, height - out.shape[-2])))
            out = out[..., :height, :width]
        return out

class _Iteration(nn.Module):

    def __init__(self, state_channels, hidden, observation_channels, prior_channels,
                 condition_dim, image_channels=1):
        super().__init__()
        self.reduce = nn.Conv2d(state_channels + image_channels + observation_channels
                                + prior_channels, hidden, 3, padding=1)
        self.expand = nn.Conv2d(hidden, state_channels, 3, padding=1)
        self.modulation = nn.Linear(condition_dim, 2 * hidden)
        self.step = nn.Parameter(torch.full((image_channels,), -2.0))
        self.momentum = nn.Parameter(torch.full((image_channels,), -2.0))
        nn.init.normal_(self.expand.weight, std=0.02)
        nn.init.zeros_(self.expand.bias)

    def forward(self, state, condition, statistics):
        gate, shift = self.modulation(statistics).chunk(2, dim=1)
        hidden = F.gelu(self.reduce(torch.cat([state, condition], dim=1)))
        hidden = hidden * (1.0 + torch.tanh(gate)[:, :, None, None]) + shift[:, :, None, None]
        return state + self.expand(F.gelu(hidden))

class G5_3(nn.Module):

    def __init__(self, task, scale, in_channels, out_channels,
                 state_channels=48, iterations=6, hidden=128,
                 encoder_width=128, encoder_blocks=3,
                 prior_width=320, prior_blocks=7, prior_dilations=[1, 2, 4], prior_channels=16,
                 global_width=384, global_blocks=6, global_dilations=[2, 4], mixer_ratio=6.0,
                 operator_size=5, head_width=64, stat_dim=16):
        super().__init__()
        if task not in ("denoise", "sr"):
            raise ValueError(f"G5_3 supports task='denoise' or 'sr'; got {task!r}")
        if task == "denoise" and scale != 1:
            raise ValueError(f"G5_3 denoise requires scale=1; got scale={scale}")
        if task == "sr" and scale != 2:
            raise ValueError(f"G5_3 sr supports scale=2 only; got scale={scale}")
        if in_channels != out_channels or in_channels < 1:
            raise ValueError("G5_3 requires equal, positive input/output channels")
        for name, value in (("state_channels", state_channels), ("iterations", iterations),
                            ("hidden", hidden), ("encoder_width", encoder_width),
                            ("encoder_blocks", encoder_blocks), ("prior_width", prior_width),
                            ("prior_blocks", prior_blocks), ("prior_channels", prior_channels),
                            ("global_width", global_width), ("global_blocks", global_blocks),
                            ("mixer_ratio", mixer_ratio),
                            ("head_width", head_width), ("stat_dim", stat_dim),
                            ("operator_size", operator_size)):
            if int(value) < 1:
                raise ValueError(f"{name} must be positive; got {value}")
        if int(operator_size) % 2 == 0:
            raise ValueError("operator_size must be odd so that the operator is centered")
        self.task = task
        self.scale = int(scale)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.state_channels = int(state_channels)
        self.iterations = int(iterations)
        self.prior_channels = int(prior_channels)
        self.stat_dim = int(stat_dim)
        self.stem_channels = 3 * self.in_channels
        encoder_layers = []
        for index in range(int(encoder_blocks)):
            encoder_layers += [nn.Conv2d(self.stem_channels if index == 0 else encoder_width,
                                         encoder_width, 3, padding=1), nn.GELU()]
        self.encoder = nn.Sequential(*encoder_layers)
        self.reliability = nn.Sequential(nn.Conv2d(self.stem_channels, 32, 3, padding=1), nn.GELU(),
                                         nn.Conv2d(32, 1, 1))
        self.prior = _PriorField(self.stem_channels, prior_width, prior_blocks, prior_dilations,
                                 out_width=self.prior_channels, global_width=global_width,
                                 global_blocks=global_blocks, global_dilations=global_dilations,
                                 mixer_ratio=mixer_ratio)
        self.observation_summary = nn.Sequential(nn.Linear(6 * self.in_channels, stat_dim),
                                                 nn.GELU(), nn.Linear(stat_dim, stat_dim))
        self.residual_summary = nn.Sequential(nn.Linear(4 * self.in_channels, stat_dim), nn.GELU(),
                                              nn.Linear(stat_dim, stat_dim))
        self.steps = nn.ModuleList([
            _Iteration(self.state_channels, hidden, encoder_width, self.prior_channels,
                       2 * stat_dim, image_channels=self.in_channels)
            for _ in range(self.iterations)])
        self.head = nn.Sequential(nn.Conv2d(self.state_channels, head_width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(head_width, self.in_channels, 3, padding=1))
        nn.init.normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)
        if self.scale > 1:
            self.operator = _ObservationOperator(operator_size, channels=self.in_channels)
            self.sr_init = nn.Conv2d(encoder_width + self.prior_channels,
                                     self.state_channels * self.scale * self.scale, 1)
        else:
            self.operator = None
            self.denoise_init = nn.Conv2d(self.stem_channels, self.state_channels, 3, padding=1)

    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != self.in_channels:
            raise ValueError(f"G5_3 expects [B, {self.in_channels}, H, W]; got {tuple(lq.shape)}")
        height, width = lq.shape[-2:]
        if height < 1 or width < 1:
            raise ValueError(f"G5_3 requires non-empty spatial dimensions; got {tuple(lq.shape)}")
        out_height, out_width = height * self.scale, width * self.scale
        observed = lq.float()
        mean, deviation = _local_statistics(observed)

        scale = (observed.mean(dim=(2, 3), keepdim=True).abs()
                 + observed.std(dim=(2, 3), keepdim=True, unbiased=False)).detach().clamp_min(1e-6)
        stem = torch.cat([observed / scale, mean / scale, deviation / scale], dim=1)
        observation = self.encoder(_match(stem, self.encoder[0].weight))
        weight = torch.sigmoid(self.reliability(_match(stem, self.reliability[0].weight)))
        _, prior_low = self.prior(_match(_area(stem, 4), self.prior.stem.weight))
        summary = self.observation_summary(torch.cat([stem.mean(dim=(2, 3)),
                                                      stem.std(dim=(2, 3), unbiased=False)], dim=1))

        observation_full = _resize(observation, out_height, out_width)
        prior_full = _resize(_match(prior_low, observation), out_height, out_width)

        normalized = observed / scale

        if self.operator is None:
            state = self.denoise_init(_match(stem, self.denoise_init.weight))
            base = normalized
        else:
            stacked = torch.cat(
                [observation, _resize(_match(prior_low, observation), height, width)], dim=1)
            state = F.pixel_shuffle(self.sr_init(_match(stacked, self.sr_init.weight)), self.scale)
            base = _resize(normalized, out_height, out_width)
        channels = self.in_channels
        state = torch.cat([_match(base, state) + 0.02 * state[:, :channels], state[:, channels:]],
                          dim=1)
        previous_image = state[:, :channels]
        for step in self.steps:
            if self.operator is None:
                residual = state[:, :channels] - normalized
            else:
                residual = self.operator(state) - normalized

            residual = residual * weight
            gradient = (residual if self.operator is None
                        else self.operator.adjoint(residual, state.shape[-2], state.shape[-1]))
            image = state[:, :channels] - F.softplus(step.step).reshape(1, -1, 1, 1) * gradient
            image = image + torch.sigmoid(step.momentum).reshape(1, -1, 1, 1) * (image - previous_image)
            previous_image = state[:, :channels]
            state = torch.cat([image, state[:, channels:]], dim=1)
            lifted = _resize(_match(residual, state), out_height, out_width)
            statistics = torch.cat([summary, self.residual_summary(
                torch.cat([residual.mean(dim=(2, 3)), residual.std(dim=(2, 3), unbiased=False),
                           residual.abs().mean(dim=(2, 3)),
                           (residual * residual).mean(dim=(2, 3))], dim=1))], dim=1)
            condition = torch.cat([lifted, _match(observation_full, state),
                                   _match(prior_full, state)], dim=1)
            state = step(state, condition, statistics)
        return (state[:, :channels] + self.head(state)) * scale
