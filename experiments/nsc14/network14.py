"""Two heads, an optional shared grid, and a private high-frequency appearance plane."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

MODES = ("sep", "split2", "stop", "joint", "coupled", "balanced")
CONTROLS = ("flat", "disp8", "full")
SHARED = ("stop", "joint", "coupled", "balanced")


def quant(x):
    # Signed 8-bit STE. Apply to fetched texels BEFORE interpolation.
    x = x.clamp(-1, 1)
    return x + ((x*127).round()/127 - x).detach()


def lookup(table, uv, group):
    # Periodic bilinear lookup. group=-1 means an auxiliary passthrough slot.
    r = table.shape[1]
    xy = uv*r - .5
    floor = torch.floor(xy)
    x, y = floor.long().unbind(-1)
    u, v = (xy-floor).unbind(-1)
    i = group.clamp_min(0)
    ix = torch.stack([x, x+1, x, x+1]).remainder(r)
    iy = torch.stack([y, y, y+1, y+1]).remainder(r)
    q00, q10, q01, q11 = quant(table[i[None, :], iy, ix]).unbind(0)
    a = torch.lerp(q00, q10, u[:, None])
    b = torch.lerp(q01, q11, u[:, None])
    return torch.lerp(a, b, v[:, None]) * (group >= 0)[:, None]


class Surface(nn.Module):
    def __init__(self, mode, groups, coarse, fine, width):
        super().__init__()
        self.mode = mode
        self.mat_gain = 1.
        c = 2 if mode == "split2" else 4
        def grid(r, d):
            return nn.Parameter(torch.randn(groups, r, r, d)*.04)
        # Keep all heads at identical input width even for the equal-grid-byte split.
        # Draw four channels in every arm, keeping the head and detail initialization paired.
        initial = torch.randn(groups, coarse, coarse, 4)*.04
        self.low = nn.Parameter(initial[..., :c].contiguous())
        self.detail = grid(fine, 4)
        self.mat = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, 8))
        if mode not in CONTROLS:
            if mode not in SHARED:
                # Equal initial values, disjoint storage and optimizers' moment buffers.
                self.geo_low = nn.Parameter(self.low.detach().clone())
            self.geo = nn.Sequential(nn.Linear(23+4, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
            nn.init.zeros_(self.geo[-1].bias)
            with torch.no_grad():
                self.geo[-1].weight.mul_(.05)

    def low_features(self, uv, g, geometry):
        plane = getattr(self, "geo_low", self.low) if geometry else self.low
        if not geometry and self.mode == "stop":
            plane = plane.detach()
        out = lookup(plane, uv, g)
        if self.mode == "balanced" and not geometry and self.training:
            out = out.detach() + self.mat_gain*(out-out.detach())
        return nn.functional.pad(out, (0, 4-out.shape[-1]))

    def displacement(self, uv, g, feat):
        z = self.low_features(uv, g, True)
        return torch.tanh(self.geo(torch.cat([feat, z], 1)))

    def material(self, uv, g):
        z = self.low_features(uv, g, False)
        high = lookup(self.detail, uv, g)
        return torch.sigmoid(self.mat(torch.cat([z, high], 1)))

    def packed(self, controls=False):
        result = {}
        for k, v in self.state_dict().items():
            if controls and k.startswith("geo"):
                continue
            x = v.detach().cpu().numpy()
            if "." in k:
                result[k] = x.astype("<f2")
            else:
                result[k] = np.rint(np.clip(x, -1, 1)*127).astype("i1")
        return result

    @classmethod
    def restore(cls, config, weights, device):
        net = cls(**config)
        state = {}
        for k, v in weights.items():
            x = torch.from_numpy(v.astype("f4"))
            state[k] = x/127 if v.dtype == np.int8 else x
        net.load_state_dict(state, strict=True)
        return net.eval().to(device)


@torch.inference_mode()
def bake(net, group, r, device, block=65536):
    out = np.empty((r*r, 8), np.uint8)
    for a in range(0, r*r, block):
        t = torch.arange(a, min(a+block, r*r), device=device)
        uv = (torch.stack((t % r, t // r), dim=1).float()+.5) / r
        x = net.material(uv, torch.full_like(t, group))
        out[a:a+len(t)] = (x*255).round().byte().cpu().numpy()
    return out.reshape(r, r, 8)
