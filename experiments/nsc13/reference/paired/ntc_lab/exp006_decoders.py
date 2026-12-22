"""EXP-006 Task 6: Lightweight Decoder Expressiveness vs ASTC Compressibility (Track A & Track B)."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codecs.astc_aware import (
    _normalize_and_clamp_cw4,
    apply_latent_basis_transform,
    build_astc_candidate_configs,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
    sample_latent_from_grids,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import analyze_rgba_astc_compressibility, extract_astc_block_payloads
from .data.pbr import MaterialSet, load_pbr_material
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCQuantSpec,
    apply_fntc_activation,
    enforce_wrap_boundary_inplace,
    feature_to_uint8_np,
    make_texel_center_uvs,
    qat_noise_multiplier,
    quantize_feature_ste,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


TRACK_A_VARIANTS = ("A_affine", "A_leaky_relu", "A_hard_swish", "A_hard_gelu", "A_poly2_swish")
TRACK_B_VARIANTS = (
    "B1_cross_interact",
    "B2_feat_square",
    "B3_lowrank_r4",
    "B4_mlp_8_8_C",
    "B4_mlp_8_12_C",
    "B4_mlp_8_16_C",
)


class FlexibleDecoder(nn.Module):
    """Unified Track A & Track B lightweight FNTC decoder with exact complexity accounting."""

    def __init__(self, out_dim: int, variant: str = "A_hard_swish", seed: int = 0) -> None:
        super().__init__()
        self.in_dim = 8
        self.out_dim = int(out_dim)
        self.variant = str(variant)
        self.activation = self.variant
        self.extra_const_one = False
        torch.manual_seed(int(seed))

        if variant in TRACK_A_VARIANTS:
            self.linear = nn.Linear(8, self.out_dim, bias=True)
            self.net = None
        elif variant == "B1_cross_interact":
            # [a, b, a * b] -> 12 dims -> C + hard_swish
            self.linear = nn.Linear(12, self.out_dim, bias=True)
            self.net = None
        elif variant == "B2_feat_square":
            # [z, z^2] -> 16 dims -> C + hard_swish
            self.linear = nn.Linear(16, self.out_dim, bias=True)
            self.net = None
        elif variant == "B3_lowrank_r4":
            # Wz + V((Uz) * (Pz)) + b, rank r=4
            self.rank = 4
            self.linear = nn.Linear(8, self.out_dim, bias=True)
            self.U = nn.Linear(8, self.rank, bias=False)
            self.P = nn.Linear(8, self.rank, bias=False)
            self.V = nn.Linear(self.rank, self.out_dim, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.V.weight, std=0.05)
            self.net = None
        elif variant.startswith("B4_mlp_8_"):
            hid = int(variant.split("_")[3])
            self.mlp_hidden = hid
            self.linear = None
            self.net = nn.Sequential(
                nn.Linear(8, hid, bias=True),
                nn.ReLU(inplace=False),
                nn.Linear(hid, self.out_dim, bias=True),
            )
        else:
            raise ValueError(f"Unknown decoder variant {variant!r}")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.variant in ("A_affine", "A_leaky_relu", "A_hard_swish", "A_hard_gelu"):
            assert self.linear is not None
            act = self.variant[2:]
            return apply_fntc_activation(self.linear(z), act)
        if self.variant == "A_poly2_swish":
            assert self.linear is not None
            h = self.linear(z)
            # Lightweight degree-2 piecewise smooth gate: x * clamp(0.2*x + 0.5, 0, 1)
            return h * torch.clamp(0.2 * h + 0.5, min=0.0, max=1.0)
        if self.variant == "B1_cross_interact":
            assert self.linear is not None
            a, b = z[:, :4], z[:, 4:]
            h = torch.cat([a, b, a * b], dim=-1)
            return apply_fntc_activation(self.linear(h), "hard_swish")
        if self.variant == "B2_feat_square":
            assert self.linear is not None
            h = torch.cat([z, z * z], dim=-1)
            return apply_fntc_activation(self.linear(h), "hard_swish")
        if self.variant == "B3_lowrank_r4":
            assert self.linear is not None
            y = self.linear(z) + self.V(self.U(z) * self.P(z))
            return apply_fntc_activation(y, "hard_swish")
        assert self.net is not None
        return apply_fntc_activation(self.net(z), "hard_swish")

    def complexity_stats(self) -> Dict[str, Any]:
        params = int(sum(p.numel() for p in self.parameters()))
        c = self.out_dim
        if self.variant in TRACK_A_VARIANTS:
            macs = 8 * c
            bias_adds = c
            extra_mul = 0
            act_map = {"A_affine": 0, "A_leaky_relu": 2 * c, "A_hard_swish": 4 * c, "A_hard_gelu": 4 * c, "A_poly2_swish": 4 * c}
            act_ops = act_map[self.variant]
            track = "Track_A"
        elif self.variant == "B1_cross_interact":
            macs = 12 * c
            bias_adds = c
            extra_mul = 4  # a * b
            act_ops = 4 * c
            track = "Track_B"
        elif self.variant == "B2_feat_square":
            macs = 16 * c
            bias_adds = c
            extra_mul = 8  # z * z
            act_ops = 4 * c
            track = "Track_B"
        elif self.variant == "B3_lowrank_r4":
            r = self.rank
            macs = 8 * c + 2 * (8 * r) + r * c
            bias_adds = c
            extra_mul = r  # U z * P z
            act_ops = 4 * c
            track = "Track_B"
        else:
            hid = self.mlp_hidden
            macs = 8 * hid + hid * c
            bias_adds = hid + c
            extra_mul = 0
            act_ops = hid + 4 * c  # hidden ReLU + output hard_swish
            track = "Track_B"

        return {
            "track": track,
            "decoder_params": params,
            "decoder_bytes_fp32": params * 4,
            "decoder_bytes_fp16": params * 2,
            "decoder_macs_per_texel": int(macs),
            "decoder_bias_adds_per_texel": int(bias_adds),
            "decoder_extra_scalar_ops": int(extra_mul),
            "decoder_act_ops_per_texel": int(act_ops),
            "decoder_flops_per_texel": int(2 * macs + bias_adds + extra_mul + act_ops),
        }


class FlexibleDecoderFNTCModel(nn.Module):
    """Standard Performance `(R, R/2)` FNTC model wrapping `FlexibleDecoder`."""

    def __init__(
        self,
        height: int,
        width: int,
        out_channels: int,
        variant: str = "A_hard_swish",
        *,
        preset: str = "performance",
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.out_channels = int(out_channels)
        self.variant = str(variant)
        self.preset = str(preset)
        self.quant_spec = FNTCQuantSpec(quantize_bits=8)
        self.qat_enable = True
        self.qat_warmup_frac = 0.1
        self.qat_mult_start = 1.0
        self.qat_mult_end = 0.25
        self.wrap_interval = 16
        self.wrap_strength = 1.0
        self.output_clamp = "ste_01"
        self.use_grid_sample = True
        self.current_iter = 0
        self.max_iter = 1

        res0 = (self.height, self.width)
        res1 = (self.height, self.width) if preset == "quality" else (self.height // 2, self.width // 2)
        gen = torch.Generator().manual_seed(int(seed))
        self.grids = nn.ParameterList([
            nn.Parameter((torch.rand(res0[0], res0[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
            nn.Parameter((torch.rand(res1[0], res1[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
        ])
        self.decoder = FlexibleDecoder(out_dim=self.out_channels, variant=variant, seed=seed)

    def _effective_grids(self) -> List[torch.Tensor]:
        if not (self.qat_enable and self.training):
            return [self.grids[0], self.grids[1]]
        step = self.quant_spec.step
        mult = qat_noise_multiplier(
            self.current_iter, self.max_iter, schedule="cosine",
            warmup_frac=self.qat_warmup_frac, mult_start=self.qat_mult_start, mult_end=self.qat_mult_end,
        )
        out = []
        for g in self.grids:
            noisy = g + (torch.rand_like(g) - 0.5) * (step * mult) if mult > 0.0 else g
            out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        g0, g1 = self._effective_grids()
        use_gs = self.use_grid_sample and g0.is_cuda
        z = torch.cat([
            sample_bilinear_repeat(g0, uv, use_grid_sample=use_gs),
            sample_bilinear_repeat(g1, uv, use_grid_sample=use_gs),
        ], dim=-1)
        out = self.decoder(z)
        b = out.clamp(0.0, 1.0)
        return out + (b - out).detach() if self.training else b

    @torch.no_grad()
    def post_step_clamp(self, step_idx: int) -> None:
        for g in self.grids:
            g.clamp_(self.quant_spec.quant_min, self.quant_spec.quant_max)
            if step_idx % self.wrap_interval == 0:
                enforce_wrap_boundary_inplace(g, strength=self.wrap_strength)
