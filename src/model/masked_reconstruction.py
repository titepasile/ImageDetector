"""Temporary local-encoder decoder; no parameters transfer into the detector."""

import torch
from torch import nn


class ReconstructionDecoder(nn.Module):
    def __init__(self, feature_dim, stages, channels=32):
        super().__init__()
        layers = [nn.Conv2d(feature_dim, channels, 3, padding=1), nn.ReLU()]
        for _ in range(stages):
            layers += [
                nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1),
                nn.ReLU(),
            ]
        layers.append(nn.Conv2d(channels, 3, 3, padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, features):
        return self.layers(features)


def mask_patches(patches, block, ratio, seed):
    """Exactly mask the same number of whole blocks in every patch, using own RNG."""
    n, _, height, width = patches.shape
    if height % block or width % block or not 0 < ratio < 1:
        raise ValueError("Mask blocks must divide the patch; ratio must be in (0, 1)")
    rows, cols = height // block, width // block
    count = round(rows * cols * ratio)
    if not 0 < count < rows * cols:
        raise ValueError("Mask must contain both visible and hidden blocks")
    generator = torch.Generator().manual_seed(seed)
    order = torch.rand(n, rows * cols, generator=generator).argsort(dim=1)
    mask = torch.zeros(n, rows * cols, dtype=torch.bool)
    mask.scatter_(1, order[:, :count], True)
    mask = mask.reshape(n, 1, rows, cols)
    mask = mask.repeat_interleave(block, 2).repeat_interleave(block, 3)
    mask = mask.to(patches.device)
    fill = patches.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    return torch.where(mask, fill, patches), mask


def reconstruction_losses(prediction, target, mask):
    """Per-patch masked RGB L1 and full-patch log-Fourier-magnitude L1."""
    if prediction.shape != target.shape:
        raise ValueError("Decoder output must match the native patch shape")
    spatial = ((prediction - target).abs() * mask).sum(dim=(1, 2, 3))
    spatial = spatial / (3 * mask.sum(dim=(1, 2, 3))).clamp_min(1)
    predicted_fft = torch.fft.rfft2(prediction, norm="ortho").abs().log1p()
    target_fft = torch.fft.rfft2(target, norm="ortho").abs().log1p()
    spectral = (predicted_fft - target_fft).abs().mean(dim=(1, 2, 3))
    return spatial, spectral
