import torch
from torch import nn as nn
from torch.nn import functional as F
import numpy as np

from basicsr.models.losses.loss_util import weighted_loss

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


# @weighted_loss
# def charbonnier_loss(pred, target, eps=1e-12):
#     return torch.sqrt((pred - target)**2 + eps)


class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * l1_loss(
            pred, target, weight, reduction=self.reduction)

class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * mse_loss(
            pred, target, weight, reduction=self.reduction)

class PSNRLoss(nn.Module):

    def __init__(self, loss_weight=1.0, reduction='mean', toY=False):
        super(PSNRLoss, self).__init__()
        assert reduction == 'mean'
        self.loss_weight = loss_weight
        self.scale = 10 / np.log(10)
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True

    def forward(self, pred, target):
        assert len(pred.size()) == 4
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False

            pred = (pred * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.

            pred, target = pred / 255., target / 255.
            pass
        assert len(pred.size()) == 4

        return self.loss_weight * self.scale * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-8).mean()

class MultiHeadPSNRLoss(nn.Module):

    def __init__(self, loss_weight=1.0, reduction='mean', toY=False):
        super(MultiHeadPSNRLoss, self).__init__()
        assert reduction == 'mean'
        self.loss_weight = loss_weight
        self.scale = 10 / np.log(10)
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True
        self.step = 0

    def forward(self, pred, target):
        assert len(pred.size()) == 5
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False

            pred = (pred * self.coef).sum(dim=2).unsqueeze(dim=2) + 16.
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.

            pred, target = pred / 255., target / 255.
            pass
        assert len(pred.size()) == 5

        l2 = ((pred - target.unsqueeze(1)) ** 2).mean(dim=(2,3,4)) # N, H
        l2 = l2.min(dim=1)[0]
        return self.loss_weight * self.scale * torch.log(l2 + 1e-8).mean()




class CoBiPerceptualLoss(nn.Module):
    def __init__(self, loss_weight=1.0, ws=0.1, layer='5-4', reduction='mean'):
        super(CoBiPerceptualLoss, self).__init__()
        if reduction not in _reduction_modes:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')
        self.loss_weight = loss_weight
        self.ws = float(ws)
        self.reduction = reduction
        self.extractor = VGG19FeatureExtractor(layer)

    def forward(self, pred, target, **kwargs):
        p = self.extractor(pred)
        with torch.no_grad():
            q = self.extractor(target.detach())
        b, c, h, w = p.shape
        p = F.normalize(p.flatten(2).transpose(1, 2), dim=-1, eps=1e-8)
        q = F.normalize(q.flatten(2).transpose(1, 2), dim=-1, eps=1e-8)
        n = p.shape[1]
        m = q.shape[1]

        ys, xs = torch.meshgrid(
            torch.arange(h, device=p.device, dtype=p.dtype),
            torch.arange(w, device=p.device, dtype=p.dtype), indexing='ij')
        coords = torch.stack([ys, xs], -1).reshape(-1, 2)
        d_sp = torch.cdist(coords, coords) * self.ws

        qt = q.transpose(1, 2)
        chunk = max(128, 16_000_000 // max(m, 1))
        total = p.new_zeros(())
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            cost = 1.0 - p[:, s:e] @ qt
            cost = cost + d_sp[None, s:e, :]
            total = total + cost.min(dim=-1).values.sum()
        if self.reduction == 'mean':
            return self.loss_weight * total / (b * n)
        return self.loss_weight * total


class L1L2CoBiLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean', l1_weight=0.5,
                 l2_weight=0.5, cobi_weight=0.1, ws=0.1, layer='5-4'):
        super(L1L2CoBiLoss, self).__init__()
        if reduction not in _reduction_modes:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.l1_weight = float(l1_weight)
        self.l2_weight = float(l2_weight)
        self.cobi_weight = float(cobi_weight)
        self.cobi = CoBiPerceptualLoss(loss_weight=1.0, ws=ws, layer=layer,
                                       reduction=reduction)

    def forward(self, pred, target, weight=None, current_iter=None, **kwargs):
        if self.reduction == 'mean':
            l1 = F.l1_loss(pred, target)
            l2 = F.mse_loss(pred, target)
        else:
            l1 = F.l1_loss(pred, target, reduction='sum')
            l2 = F.mse_loss(pred, target, reduction='sum')
        loss = self.l1_weight * l1 + self.l2_weight * l2
        cobi = None
        if self.cobi_weight > 0:
            cobi = self.cobi(pred, target)
            loss = loss + self.cobi_weight * cobi
        self.last_components = {'l_l1': l1.detach(),
                                'l_l2': l2.detach()}
        if cobi is not None:
            self.last_components['l_cobi'] = cobi.detach()
        return self.loss_weight * loss



_VGG19_SLICES = {'1-2': 3, '2-2': 8, '3-4': 18, '4-4': 27, '5-4': 36}
class VGG19FeatureExtractor(nn.Module):
    def __init__(self, layer='5-4'):
        super(VGG19FeatureExtractor, self).__init__()
        if layer not in _VGG19_SLICES:
            raise ValueError(f'layer must be one of {sorted(_VGG19_SLICES)}, '
                             f'got {layer!r}')
        import torchvision.models as tvm
        try:
            vgg = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1)
        except AttributeError:
            vgg = tvm.vgg19(pretrained=True)
        self.vgg = nn.Sequential(*list(vgg.features.children())
                                 [:_VGG19_SLICES[layer]])
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer('mean',
                             torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',
                             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.vgg(x)



class LFFLPerceptualLoss(nn.Module):
    def __init__(self, loss_weight=1.0, layer='2-2'):
        super(LFFLPerceptualLoss, self).__init__()
        self.loss_weight = float(loss_weight)
        self.extractor = VGG19FeatureExtractor(layer)

    def forward(self, pred, target, **kwargs):
        p = self.extractor(pred.float())
        with torch.no_grad():
            q = self.extractor(target.detach().float())
        return self.loss_weight * F.l1_loss(p, q)


class LogFocalFrequencyLoss(nn.Module):

    def __init__(self, loss_weight=1.0, alpha=1.0, epsilon=1e-8,
                 reduction='sum', zero_dc=True, input_domain='image'):
        super(LogFocalFrequencyLoss, self).__init__()
        if reduction not in ('mean', 'sum'):
            raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction}")
        if input_domain not in ('image', 'vgg'):
            raise ValueError(f"input_domain must be 'image' or 'vgg', got {input_domain}")
        self.loss_weight = float(loss_weight)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.reduction = reduction
        self.zero_dc = bool(zero_dc)
        self.input_domain = input_domain
        self.extractor = VGG19FeatureExtractor('1-2') if input_domain == 'vgg' else None

    def forward(self, pred, target, **kwargs):
        if self.extractor is not None:
            pred = self.extractor(pred.float())
            with torch.no_grad():
                target = self.extractor(target.detach().float())

        pred = pred.type(torch.float32)
        target = target.type(torch.float32)

        fft_pred = torch.fft.fftshift(
            torch.fft.fft2(pred, norm='ortho'), dim=(-2, -1))
        fft_target = torch.fft.fftshift(
            torch.fft.fft2(target, norm='ortho'), dim=(-2, -1))

        h, w = fft_pred.shape[-2:]
        dc_mask = torch.ones((h, w), device=fft_pred.device, dtype=torch.float32)
        if self.zero_dc:
            dc_mask[h // 2, w // 2] = 0.0

        delta_real = torch.log(torch.abs(fft_pred.real) + self.epsilon) \
            - torch.log(torch.abs(fft_target.real) + self.epsilon)
        delta_imag = torch.log(torch.abs(fft_pred.imag) + self.epsilon) \
            - torch.log(torch.abs(fft_target.imag) + self.epsilon)
        w_rel = torch.sqrt(delta_real ** 2 + delta_imag ** 2 + self.epsilon)
        w_focal = ((w_rel ** self.alpha) * dc_mask).detach()

        complex_diff = fft_pred - fft_target
        magnitude = torch.sqrt(
            complex_diff.real ** 2 + complex_diff.imag ** 2 + self.epsilon)
        d_log = torch.log(magnitude + 1.0)

        loss_per_sample = (w_focal * d_log).mean(dim=(-2, -1))  # (B, C)
        if self.reduction == 'sum':
            loss = loss_per_sample.sum()
        else:
            loss = loss_per_sample.mean()
        self.last_components = {'lffl_dlog': d_log.detach().mean()}
        return self.loss_weight * loss


class L1LFFLLoss(nn.Module):
    def __init__(self, loss_weight=1.0, l1_weight=1.0, lffl_weight=1.4142136,
                 alpha=2.0, epsilon=1e-8, reduction='sum', zero_dc=True,
                 input_domain='image'):
        super(L1LFFLLoss, self).__init__()
        if reduction not in _reduction_modes:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')
        self.loss_weight = float(loss_weight)
        self.l1_weight = float(l1_weight)
        self.lffl_weight = float(lffl_weight)
        self.reduction = reduction
        self.lffl = LogFocalFrequencyLoss(loss_weight=1.0, alpha=alpha,
                                          epsilon=epsilon, reduction=reduction,
                                          zero_dc=zero_dc,
                                          input_domain=input_domain)

    def forward(self, pred, target, weight=None, current_iter=None, **kwargs):
        if self.reduction == 'mean':
            l1 = F.l1_loss(pred, target)
        else:
            l1 = F.l1_loss(pred, target, reduction='sum')
        lffl = self.lffl(pred, target)
        self.last_components = {'l_l1': l1.detach(),
                                'l_lffl': lffl.detach()}
        return self.loss_weight * (self.l1_weight * l1
                                   + self.lffl_weight * lffl)
