"""DCGAN generator / critic (matches Fig. 1 of the paper).

Generator : z(100) -> 4x4x1024 -> 8x8x512 -> 16x16x256 -> 32x32x128 -> 64x64x3 (Tanh)
Critic    : 64x64x3 -> 32x32x64 -> 16x16x128 -> 8x8x256 -> 4x4x512 -> scalar (NO sigmoid)
The critic normalisation is configurable: 'ln' (GroupNorm(1), valid with gradient penalty),
'bn', 'none'; spectral norm is optional (sn=True).
"""
import torch.nn as nn
from torch.nn.utils import spectral_norm


def _norm(kind, c):
    if kind == "bn":
        return nn.BatchNorm2d(c)
    if kind == "ln":
        return nn.GroupNorm(1, c)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind}")


def _conv(cin, cout, k, s, p, sn, bias=False):
    m = nn.Conv2d(cin, cout, k, s, p, bias=bias)
    nn.init.normal_(m.weight, 0.0, 0.02)
    if bias:
        nn.init.zeros_(m.bias)
    return spectral_norm(m) if sn else m


def _convt(cin, cout, k, s, p, bias=False):
    m = nn.ConvTranspose2d(cin, cout, k, s, p, bias=bias)
    nn.init.normal_(m.weight, 0.0, 0.02)
    if bias:
        nn.init.zeros_(m.bias)
    return m


class Generator(nn.Module):
    def __init__(self, nz=100, ngf=128):
        super().__init__()
        c = [ngf * 8, ngf * 4, ngf * 2, ngf]  # 1024, 512, 256, 128 for ngf=128
        layers = [_convt(nz, c[0], 4, 1, 0), nn.BatchNorm2d(c[0]), nn.ReLU(True)]
        for i in range(3):
            layers += [_convt(c[i], c[i + 1], 4, 2, 1), nn.BatchNorm2d(c[i + 1]), nn.ReLU(True)]
        layers += [_convt(c[3], 3, 4, 2, 1, bias=True), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)
        self.nz = nz

    def forward(self, z):
        return self.net(z.view(z.size(0), self.nz, 1, 1))


class Critic(nn.Module):
    def __init__(self, ndf=64, norm="ln", sn=False):
        super().__init__()
        layers = [_conv(3, ndf, 4, 2, 1, sn, bias=True), nn.LeakyReLU(0.2, True)]
        c = ndf
        for _ in range(3):
            layers += [_conv(c, c * 2, 4, 2, 1, sn), _norm(norm, c * 2), nn.LeakyReLU(0.2, True)]
            c *= 2
        layers += [_conv(c, 1, 4, 1, 0, sn, bias=True)]
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).view(-1)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
