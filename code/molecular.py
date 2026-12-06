"""The shared Gaussian molecular predictor used in supervision and policy updates."""

import torch
from torch import nn


class MolecularPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("input_mean", torch.zeros(2368))
        self.register_buffer("input_scale", torch.ones(2368))
        layers = []
        for incoming, outgoing in ((2368, 512), (512, 256), (256, 128)):
            layers.extend([nn.Linear(incoming, outgoing), nn.GELU(), nn.Dropout(0.1)])
        self.trunk = nn.Sequential(*layers)
        self.mean_head = nn.Linear(128, 1)
        self.scale_head = nn.Linear(128, 1)

    def forward(self, features):
        hidden = self.trunk((features - self.input_mean) / self.input_scale)
        mean = self.mean_head(hidden).squeeze(-1)
        scale = 0.05 + 0.75 * self.scale_head(hidden).squeeze(-1).sigmoid()
        return mean, scale


def gaussian_nll(mean, scale, targets):
    return (0.5 * ((targets - mean) / scale).square() + scale.log()).mean()


def gaussian_kl(mean, scale, reference_mean, reference_scale):
    return ((reference_scale / scale).log()
            + (scale.square() + (mean - reference_mean).square())
            / (2 * reference_scale.square()) - 0.5).mean()
