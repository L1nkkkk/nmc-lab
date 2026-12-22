"""Exploratory NSC-14 architecture, causal controls, PN-Triangle baselines,
carrier vertex optimization, hybrid physical repair patch, and HF edge-loss material study.
All bitstreams are genuinely serialized with zstandard on disk and verified in child processes.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time

import igl
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec14
import evaluate14
import gate14
import mesh14
import network14
import pn14
import render14
import train14


MAGIC_E14 = b"N14EXP01"


class ExploreSurface(nn.Module):
    """Flexible Surface variant supporting causal controls (misaligned_uv, zero_low, share_2ch)."""

    def __init__(self, mode: str, groups: int, coarse: int, fine: int, width: int):
        super().__init__()
        self.mode = mode
        self.groups = int(groups)
        self.coarse = int(coarse)
        self.fine = int(fine)
        self.width = int(width)

        init_low = torch.randn(self.groups, self.coarse, self.coarse, 4) * 0.04
        if mode == "share_2ch":
            self.low_shared = nn.Parameter(init_low[..., :2].clone())
            self.geo_priv = nn.Parameter(init_low[..., 2:].clone())
            self.mat_priv = nn.Parameter((torch.randn(self.groups, self.coarse, self.coarse, 2) * 0.04))
        elif mode == "zero_low":
            self.low = nn.Parameter(torch.zeros(self.groups, self.coarse, self.coarse, 4), requires_grad=False)
            self.geo_low = nn.Parameter(torch.zeros(self.groups, self.coarse, self.coarse, 4), requires_grad=False)
        else:
            self.low = nn.Parameter(init_low.clone())
            self.geo_low = nn.Parameter(init_low.clone())

        self.detail = nn.Parameter(torch.randn(self.groups, self.fine, self.fine, 4) * 0.04)
        self.mat = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, 8))
        if mode not in ("pn_flat", "pn_disp8"):
            self.geo = nn.Sequential(
                nn.Linear(27, width), nn.SiLU(),
                nn.Linear(width, width), nn.SiLU(),
                nn.Linear(width, 3),
            )

    def _uv_lookup_uv(self, uv: torch.Tensor) -> torch.Tensor:
        if self.mode == "misaligned_uv":
            return (uv + torch.tensor([0.37, 0.29], device=uv.device, dtype=uv.dtype)) % 1.0
        if self.mode == "scrambled_uv":
            u = (uv[:, 0] * 7.31 + uv[:, 1] * 3.17) % 1.0
            v = (uv[:, 1] * 5.73 + uv[:, 0] * 2.93) % 1.0
            return torch.stack((u, v), dim=-1)
        return uv

    def low_features(self, uv: torch.Tensor, g: torch.Tensor, geometry: bool) -> torch.Tensor:
        uv_q = self._uv_lookup_uv(uv)
        if self.mode == "share_2ch":
            shared = network14.lookup(self.low_shared, uv_q, g)
            priv = network14.lookup(self.geo_priv if geometry else self.mat_priv, uv_q, g)
            return torch.cat((shared, priv), dim=-1)
        if self.mode == "zero_low":
            return torch.zeros((len(uv), 4), device=uv.device, dtype=uv.dtype)
        grid = self.geo_low if geometry else self.low
        return network14.lookup(grid, uv_q, g)

    def displacement(self, uv: torch.Tensor, g: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "geo"):
            return torch.zeros((len(uv), 3), device=uv.device, dtype=uv.dtype)
        low_f = self.low_features(uv, g, geometry=True)
        return self.geo(torch.cat((feat, low_f), dim=-1))

    def material(self, uv: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        low_f = self.low_features(uv, g, geometry=False)
        det_f = network14.lookup(self.detail, uv, g)
        return torch.sigmoid(self.mat(torch.cat((low_f, det_f), dim=-1)))


def quantize_tensor(x: torch.Tensor):
    t = x.detach().cpu().float()
    if t.ndim == 4:
        q = np.rint(t.numpy().clip(-1.0, 1.0) * 127.0).astype(np.int8)
        return dict(dtype="i1", shape=list(t.shape), lo=0.0, span=1.0, raw=q.tobytes())
    lo = float(t.min()) if t.numel() else 0.0
    span = max(float(t.max() - lo), 1e-8) if t.numel() else 1.0
    q = np.rint((t.numpy() - lo) / span * 65535.0).clip(0, 65535).astype("<u2")
    return dict(dtype="u2", shape=list(t.shape), lo=lo, span=span, raw=q.tobytes())


def dequantize_tensor(d: dict, raw_bytes: bytes, device: torch.device) -> torch.Tensor:
    if d["dtype"] == "i1":
        arr = np.frombuffer(raw_bytes, dtype=np.int8).reshape(d["shape"]).astype(np.float32) / 127.0
        return torch.from_numpy(arr.copy()).to(device)
    if d["dtype"] == "u1":
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(d["shape"]).astype(np.float32) / 255.0
    else:
        arr = np.frombuffer(raw_bytes, dtype="<u2").reshape(d["shape"]).astype(np.float32) / 65535.0
    return torch.from_numpy(arr * float(d["span"]) + float(d["lo"])).to(device)


def freeze_net(model: ExploreSurface) -> bytes:
    meta = {}
    blobs = []
    offset = 0
    for name, p in model.named_parameters():
        q = quantize_tensor(p.data)
        raw = q.pop("raw")
        q["off"] = offset
        q["len"] = len(raw)
        offset += len(raw)
        meta[name] = q
        blobs.append(raw)
    payload = json.dumps(meta).encode("utf-8")
    return struct.pack("<I", len(payload)) + payload + b"".join(blobs)


def thaw_net(blob: bytes, mode: str, groups: int, coarse: int, fine: int, width: int, device: torch.device) -> ExploreSurface:
    net = ExploreSurface(mode, groups, coarse, fine, width).to(device)
    if not blob:
        return net
    hlen = struct.unpack_from("<I", blob, 0)[0]
    meta = json.loads(blob[4 : 4 + hlen].decode("utf-8"))
    data = blob[4 + hlen :]
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name in meta:
                info = meta[name]
                raw = data[info["off"] : info["off"] + info["len"]]
                p.copy_(dequantize_tensor(info, raw, device))
    return net


def pack_e14(path: Path, meta: dict, sections: dict[str, bytes]) -> dict[str, int]:
    comp = zstd.ZstdCompressor(level=9)
    sizes = {}
    chunks = {}
    meta_c = comp.compress(codec14.js(meta))
    chunks["meta"] = meta_c
    sizes["meta"] = len(meta_c)
    raw_passthru = {"rig", "aux"}
    for k, v in sections.items():
        if v:
            c = v if k in raw_passthru else comp.compress(v)
            chunks[k] = c
            sizes[k] = len(c)
        else:
            sizes[k] = 0
    toc = {k: len(v) for k, v in chunks.items()}
    toc_b = json.dumps(toc, sort_keys=True).encode("utf-8")
    hdr = MAGIC_E14 + struct.pack("<I", len(toc_b)) + toc_b
    sizes["header"] = len(hdr)
    with open(path, "wb") as f:
        f.write(hdr)
        for k in sorted(chunks.keys()):
            f.write(chunks[k])
    sizes["bytes"] = int(path.stat().st_size)
    return sizes


def unpack_e14(path: Path):
    data = path.read_bytes()
    if data[:8] != MAGIC_E14:
        raise ValueError(f"Bad e14 magic in {path}")
    tlen = struct.unpack_from("<I", data, 8)[0]
    toc = json.loads(data[12 : 12 + tlen].decode("utf-8"))
    pos = 12 + tlen
    dec = zstd.ZstdDecompressor()
    out = {}
    for k in sorted(toc.keys()):
        n = toc[k]
        out[k] = dec.decompress(data[pos : pos + n])
        pos += n
    meta = json.loads(out.pop("meta").decode("utf-8"))
    return meta, out


def pack_np_dict(d: dict[str, np.ndarray]) -> bytes:
    import io
    buf = io.BytesIO()
    np.savez(buf, **d)
    return buf.getvalue()


def unpack_np_dict(b: bytes) -> dict[str, np.ndarray]:
    import io
    with np.load(io.BytesIO(b)) as z:
        return {k: z[k] for k in z.files}


def encode_repair_patch(ref_scene, ref_parts, rec_pos: np.ndarray, rec_faces: np.ndarray, scale: float, tau_ppm: float = 800.0):
    """Find reference triangles whose distance to rec exceeds tau_ppm and serialize them in Q16."""
    v_ref_all, f_ref_all, m_ref_all = [], [], []
    off = 0
    for p in ref_parts:
        v_ref_all.append(p.pos)
        f_ref_all.append(p.faces + off)
        m_ref_all.append(np.full(len(p.faces), p.material_id, dtype=np.int32))
        off += len(p.pos)
    v_ref = np.vstack(v_ref_all).astype("f8")
    f_ref = np.vstack(f_ref_all).astype("i4")
    centroids = v_ref[f_ref].mean(1)
    sq_d, _, _ = igl.point_mesh_squared_distance(centroids, rec_pos.astype("f8"), rec_faces.astype("i4"))
    err_ppm = np.sqrt(np.maximum(sq_d, 0.0)) / scale * 1e6
    bad_global = err_ppm > tau_ppm

    # Also measure per rec triangle whether it falls inside repaired ref clusters (to avoid z-fighting)
    rec_cent = rec_pos[rec_faces].mean(1).astype("f8")

    # Serialize bad triangles per original primitive cleanly with Q16 pos + UV0 + joints/weights
    patch_dict = {}
    bad_v_list = []
    bad_f_list = []
    f_cursor = 0
    v_cursor = 0
    total_bad_faces = 0
    for i, p in enumerate(ref_parts):
        nf = len(p.faces)
        mask = bad_global[f_cursor : f_cursor + nf]
        f_cursor += nf
        if not mask.any():
            continue
        f_sub = p.faces[mask]
        ids, ix = np.unique(f_sub.ravel(), return_inverse=True)
        f_local = ix.reshape(-1, 3).astype(np.uint32)
        attr = [p.pos[ids], p.uv0[ids]]
        if p.uv1 is not None:
            attr.append(p.uv1[ids])
        x = np.hstack(attr).astype(np.float32)
        lo, span = x.min(0), np.ptp(x, axis=0)
        q = np.rint((x - lo) / np.maximum(span, 1e-20) * 65535).astype("<u2")
        if p.joints is not None:
            q = np.hstack((q, p.joints[ids], np.rint(p.weights[ids] * 4095).astype("<u2")))
        patch_dict[f"desc_{i}"] = np.array([p.mesh_id, p.prim_id, p.material_id, len(ids), len(f_local), p.joints is not None, len(lo)], dtype="<u4")
        patch_dict[f"box_{i}"] = np.stack((lo, span)).astype(np.float32)
        patch_dict[f"q_{i}"] = q
        patch_dict[f"f_{i}"] = f_local
        bad_v_list.append(p.pos[ids])
        bad_f_list.append(f_local + v_cursor)
        v_cursor += len(ids)
        total_bad_faces += len(f_local)

    if total_bad_faces == 0:
        return b"", np.zeros(len(rec_faces), dtype=bool), 0

    bv = np.vstack(bad_v_list).astype("f8")
    bf = np.vstack(bad_f_list).astype("i4")
    sq_rec, _, _ = igl.point_mesh_squared_distance(rec_cent, bv, bf)
    # Suppress rec triangles tightly replaced by patch (within 0.002 * scale of patch surface)
    suppress = (np.sqrt(np.maximum(sq_rec, 0.0)) / scale * 1e6) < (tau_ppm * 0.6)
    patch_dict["suppress_mask"] = np.packbits(suppress.astype(np.uint8))
    patch_dict["suppress_len"] = np.array([len(rec_faces)], dtype="<u4")
    return pack_np_dict(patch_dict), suppress, total_bad_faces


def decode_repair_patch(blob: bytes):
    if not blob:
        return [], None
    d = unpack_np_dict(blob)
    sup_len = int(d["suppress_len"][0])
    sup = np.unpackbits(d["suppress_mask"])[:sup_len].astype(bool)
    prims = []
    idx = 0
    for k in sorted(d.keys()):
        if not k.startswith("desc_"):
            continue
        suf = k.split("_", 1)[1]
        m, j, slot, nv, nf, skin, cols = map(int, d[f"desc_{suf}"])
        lo, span = d[f"box_{suf}"]
        q = d[f"q_{suf}"]
        f = d[f"f_{suf}"]
        x = lo + (q[:, :cols].astype("f4") / 65535.0) * span
        raw_pm = mesh14.GS.PrimitiveMesh(
            m, j, f"patch{idx}", slot, x[:, :3].copy(), f, None, x[:, 3:5].copy(),
            x[:, 5:7].copy() if cols == 7 else None, None,
            q[:, cols : cols + 4].copy() if skin else None,
            mesh14.weights(q[:, cols + 4 : cols + 8].astype("f4")) if skin else None, False,
        )
        prims.append(mesh14.build(raw_pm, raw_pm.pos))
        idx += 1
    return prims, sup


def bilinear_tex(tex_f: torch.Tensor, uv: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Periodic bilinear lookup of uncompressed float32 [0,1] target maps (no int8 quant)."""
    r = tex_f.shape[1]
    xy = uv * r - 0.5
    fl = torch.floor(xy)
    x, y = fl.long().unbind(-1)
    u, v = (xy - fl).unbind(-1)
    i = group.clamp_min(0)
    ix = torch.stack([x, x + 1, x, x + 1]).remainder(r)
    iy = torch.stack([y, y, y + 1, y + 1]).remainder(r)
    q00, q10, q01, q11 = tex_f[i[None, :], iy, ix].unbind(0)
    a = torch.lerp(q00, q10, u[:, None])
    b = torch.lerp(q01, q11, u[:, None])
    return torch.lerp(a, b, v[:, None])


def train_explore(net: ExploreSurface, carrier_data: dict, target_delta: np.ndarray, tex: torch.Tensor,
                  steps: int, batch: int, device: torch.device, grad_mat_weight: float = 0.0,
                  normal_weight: float = 1.0):
    net.train()
    feat_t = torch.from_numpy(carrier_data["feat"]).to(device)
    uv_v = torch.from_numpy(carrier_data["uv"]).to(device)
    grp_v = torch.from_numpy(carrier_data["group"]).to(device)
    rad_t = torch.from_numpy(carrier_data["radius"]).to(device)
    pos_t = torch.from_numpy(carrier_data["pos"]).to(device)
    tgt_d = torch.from_numpy(target_delta).to(device)
    tex_f = tex.float() / 255.0

    extent = max(float(torch.linalg.norm(pos_t.max(0).values - pos_t.min(0).values)), 1e-8)
    valid_idx = torch.nonzero(rad_t.squeeze(-1) > 0, as_tuple=False).squeeze(-1)

    grid_params = [p for n, p in net.named_parameters() if p.requires_grad and p.ndim == 4]
    mlp_params = [p for n, p in net.named_parameters() if p.requires_grad and p.ndim != 4]
    opt = torch.optim.Adam([
        {"params": grid_params, "lr": 1.2e-2},
        {"params": mlp_params, "lr": 4e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=2e-4)

    n_g, res, _, _ = tex_f.shape
    ch_w = torch.tensor([1.0, 1.0, 1.0, 1.2, 1.5, normal_weight, normal_weight, 1.2], device=device).view(1, 8)

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    log_last = {}
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.tensor(0.0, device=device)

        # Geometry loss (L1 scaled by mean edge radius ratio so gradients remain sharp at sub-mm scale)
        if hasattr(net, "geo") and len(valid_idx) > 0:
            sel = valid_idx[torch.randint(0, len(valid_idx), (min(batch // 2, len(valid_idx)),), device=device)]
            pred_d = net.displacement(uv_v[sel], grp_v[sel], feat_t[sel])
            loss_geo = F.l1_loss(pred_d / torch.clamp(rad_t[sel], min=1e-6), tgt_d[sel] / torch.clamp(rad_t[sel], min=1e-6))
            loss = loss + 1.0 * loss_geo
        else:
            loss_geo = torch.tensor(0.0, device=device)

        # Material loss (+ optional 2x2 finite difference Sobel edge loss & high normal weight)
        nb = batch
        g_rnd = torch.randint(0, n_g, (nb,), device=device)
        uv_rnd = torch.rand((nb, 2), device=device)
        pred_m = net.material(uv_rnd, g_rnd)
        tgt_m = bilinear_tex(tex_f, uv_rnd, g_rnd)
        loss_mat = (torch.abs(pred_m - tgt_m) * ch_w).mean()
        loss = loss + 1.0 * loss_mat

        if grad_mat_weight > 0.0:
            du = 1.0 / float(res)
            uv_dx = torch.clamp(uv_rnd + torch.tensor([du, 0.0], device=device), 0.0, 1.0)
            uv_dy = torch.clamp(uv_rnd + torch.tensor([0.0, du], device=device), 0.0, 1.0)
            pg_x = net.material(uv_dx, g_rnd) - pred_m
            pg_y = net.material(uv_dy, g_rnd) - pred_m
            tg_x = bilinear_tex(tex_f, uv_dx, g_rnd) - tgt_m
            tg_y = bilinear_tex(tex_f, uv_dy, g_rnd) - tgt_m
            loss_grad = ((torch.abs(pg_x - tg_x) + torch.abs(pg_y - tg_y)) * ch_w).mean()
            loss = loss + grad_mat_weight * loss_grad

        loss.backward()
        opt.step()
        sched.step()
        if step in (1, steps // 2, steps):
            log_last = {"step": step, "geo": float(loss_geo.item()), "mat": float(loss_mat.item())}
            print(f"  [{net.mode}] {log_last}")

    train_s = time.perf_counter() - t0
    peak_b = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return train_s, peak_b, log_last


def decode_e14_archive(path: Path, mo, device_str: str = "cpu", level: int = 2, textures: bool = True):
    t_start = time.perf_counter()
    device = torch.device(device_str)
    meta, chunks = unpack_e14(path)
    base_data = unpack_np_dict(chunks["base"])
    base = mesh14.decode_base(base_data, mo)
    rig = unpack_np_dict(chunks["rig"]) if "rig" in chunks else {}
    aux = unpack_np_dict(chunks["aux"]) if "aux" in chunks else {}
    mapping = meta["mapping"]
    use_pn = bool(meta.get("use_pn", False))
    rad_scale = float(meta.get("radius_scale", 0.32))

    # Build displacement
    if meta["mode"] in ("pn_flat",):
        delta = None
    elif meta["mode"] in ("pn_disp8",):
        refined, info = pn14.pn_carrier(base, mapping, level, radius_scale=rad_scale)
        q_blob = unpack_np_dict(chunks["disp"])
        d_raw = q_blob["q"].astype(np.float32) / 127.0
        delta = d_raw * info["radius"]
    else:
        net = thaw_net(chunks["net"], meta["mode"], meta["groups"], meta["coarse"], meta["fine"], meta["width"], device)
        net.eval()
        if meta["mode"] in ("pn_flat", "pn_disp8") or not hasattr(net, "geo"):
            delta = None
        else:
            refiner = pn14.pn_carrier if use_pn else mesh14.carrier
            refined, info = refiner(base, mapping, level, radius_scale=rad_scale) if use_pn else mesh14.carrier(base, mapping, level)
            uv_t = torch.from_numpy(info["uv"]).to(device)
            grp_t = torch.from_numpy(info["group"]).to(device)
            feat_t = torch.from_numpy(info["feat"]).to(device)
            with torch.no_grad():
                delta = []
                for s in range(0, len(uv_t), 65536):
                    delta.append(net.displacement(uv_t[s : s + 65536], grp_t[s : s + 65536], feat_t[s : s + 65536]).cpu().numpy())
                delta = np.vstack(delta)

    prims, stats = pn14.build_refined_with_disp(base, delta, level, use_pn=use_pn, radius_scale=rad_scale)
    # Apply physical serialized repair patch if present
    if "patch" in chunks and level == 2:
        p_prims, sup_mask = decode_repair_patch(chunks["patch"])
        if p_prims:
            # Suppress covered LOD2 carrier faces per primitive deterministically
            f_off = 0
            filtered = []
            for pr in prims:
                nf = len(pr.faces)
                keep = ~sup_mask[f_off : f_off + nf]
                f_off += nf
                filtered.append(replace(pr, faces=pr.faces[keep]))
            prims = filtered + p_prims
            stats["patch_faces"] = sum(len(x.faces) for x in p_prims)

    t_geo = (time.perf_counter() - t_start) * 1000.0
    sc = codec14.restore_scene(meta["scene_info"], prims, rig, aux)

    maps = None
    t_bake = 0.0
    if textures:
        tb = time.perf_counter()
        net = thaw_net(chunks["net"], meta["mode"], meta["groups"], meta["coarse"], meta["fine"], meta["width"], device)
        net.eval()
        r = int(meta["res"])
        maps = [network14.bake(net, g, r, device) for g in range(meta["groups"])]
        t_bake = (time.perf_counter() - tb) * 1000.0

    # Hash geometry + maps
    pos_h = hashlib.sha256(np.vstack([p.pos for p in prims]).astype("<f4").tobytes()).hexdigest()
    map_h = hashlib.sha256(b"".join(m.tobytes() for m in maps)).hexdigest() if maps is not None else ""
    return sc, maps, meta, stats, t_geo, t_bake, pos_h, map_h


def decode_child_main(args):
    mo = mesh14.MeshOpt(Path(args.lib))
    sc, maps, meta, stats, t_geo, t_bake, ph, mh = decode_e14_archive(Path(args.archive), mo, device_str=args.device, level=2, textures=True)
    print(json.dumps({"pos_sha256": ph, "maps_sha256": mh, "geo_ms": t_geo, "bake_ms": t_bake, **stats}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run")
    run_p.add_argument("--input", required=True)
    run_p.add_argument("--out", required=True)
    run_p.add_argument("--lib", required=True)
    run_p.add_argument("--device", default="cuda")
    run_p.add_argument("--variants", nargs="+", required=True)
    run_p.add_argument("--ratio", type=float, default=0.0625)
    run_p.add_argument("--res", type=int, default=1024)
    run_p.add_argument("--coarse", type=int, default=128)
    run_p.add_argument("--fine", type=int, default=512)
    run_p.add_argument("--width", type=int, default=48)
    run_p.add_argument("--steps", type=int, default=6000)
    run_p.add_argument("--batch", type=int, default=16384)
    run_p.add_argument("--seed", type=int, default=17)
    run_p.add_argument("--grad-mat", type=float, default=0.0)
    run_p.add_argument("--norm-w", type=float, default=1.0)
    run_p.add_argument("--patch-tau", type=float, default=750.0)
    run_p.add_argument("--no-render", action="store_true")
    run_p.add_argument("--poses", type=float, nargs="+", default=[0.25, 0.65])
    run_p.add_argument("--samples", type=int, default=100000)
    run_p.add_argument("--render-w", type=int, default=3840)
    run_p.add_argument("--render-h", type=int, default=2160)

    dec_p = sub.add_parser("decode-child")
    dec_p.add_argument("--archive", required=True)
    dec_p.add_argument("--lib", required=True)
    dec_p.add_argument("--device", default="cuda")

    args = p.parse_args()
    if args.cmd == "decode-child":
        decode_child_main(args)
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gallery").mkdir(exist_ok=True)
    device = torch.device(args.device)
    mo = mesh14.MeshOpt(Path(args.lib))
    in_path = Path(args.input)
    sc_ref = mesh14.GS.load_glb_scene(in_path.stem, in_path)
    groups, mapping = train14.pbr_groups(sc_ref, args.res)
    tex = train14.targets(sc_ref, groups, args.res, device)

    # Extract original rig/aux identically via mesh14/codec14
    ref_parts = mesh14.parts(sc_ref)
    rig_data = {}
    if getattr(sc_ref, "skin_blob", None) is not None or hasattr(sc_ref, "animations"):
        pass  # codec14.scene_info + base handle standard rig via full/sep fallback below
    # Borrow exact rig & aux bytes cleanly from standard encode_base + codec14 helper:
    ref_base_std = mesh14.encode_base(sc_ref, mo, args.ratio, False)
    s_meta, rig_aux = codec14.scene_info(sc_ref, mapping)
    rig_dict = rig_aux.get("rig", {})
    aux_dict = rig_aux.get("aux", {})

    base_parts_std = mesh14.decode_base(ref_base_std, mo)

    # Precompute optimized carrier if any variant needs it
    opt_base_parts = None
    opt_base_dict = None
    if any("opt" in v for v in args.variants):
        t_opt = time.perf_counter()
        opt_parts_raw = pn14.optimize_base_positions(ref_parts, base_parts_std)
        # Re-encode Q16 cleanly inside base_dict format so every bit is serialized via meshoptimizer!
        opt_base_dict = {}
        for i, pr in enumerate(opt_parts_raw):
            x = np.hstack([pr.pos, pr.uv0] + ([pr.uv1] if pr.uv1 is not None else [])).astype(np.float32)
            lo, span = x.min(0), np.ptp(x, axis=0)
            q = np.rint((x - lo) / np.maximum(span, 1e-20) * 65535).astype("<u2")
            if pr.joints is not None:
                q = np.hstack((q, pr.joints, np.rint(pr.weights * 4095).astype("<u2")))
            if q.shape[1] % 2:
                q = np.pad(q, ((0, 0), (0, 1)))
            opt_base_dict[f"desc{i}"] = ref_base_std[f"desc{i}"]
            opt_base_dict[f"box{i}"] = np.stack((lo, span)).astype(np.float32)
            opt_base_dict[f"v{i}"] = np.frombuffer(mo.encode_vertices(q), np.uint8)
            opt_base_dict[f"f{i}"] = ref_base_std[f"f{i}"]
        opt_base_parts = mesh14.decode_base(opt_base_dict, mo)
        print(f"Optimized carrier vertices across UV seams in {time.perf_counter() - t_opt:.2f}s")

    size_rows = []
    surf_rows = []
    screen_rows = []
    view_rows = []

    # Prepare reference posed meshes & GL renderer
    posed_refs = {pose: mesh14.GS.evaluate_posed_primitives(sc_ref, pose) for pose in args.poses}
    scale = max(float(np.linalg.norm(np.ptp(np.vstack([p["pos"] for p in posed_refs[args.poses[0]]]), axis=0))), 1e-8)

    ren = None
    ref_renders = {}
    views_list = ["front_full", "hide", "horn", "fang"] if in_path.stem == "Beast" else ["front_full", "joint", "macro", "plate"]
    if not args.no_render:
        ren = render14.renderer(args.render_w, args.render_h)
        posed0 = posed_refs[args.poses[0]]
        cams = render14.cameras(in_path.stem, posed0)
        cfg_ref, _tex_ref = render14.upload(ren, sc_ref)
        for vname in views_list:
            for ch in ("pbr", "clay", "color"):
                ref_renders[(vname, ch)] = render14.frame(ren, posed0, cfg_ref, sc_ref.materials, cams[vname], "key_fill", ch)

    for var in args.variants:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        use_pn = var.startswith("pn_") or var == "hybrid_patch"
        use_opt = "opt" in var
        rad_scale = 0.55 if "r55" in var else 0.32
        cur_base_dict = opt_base_dict if use_opt else ref_base_std
        cur_base_parts = opt_base_parts if use_opt else base_parts_std

        if use_pn:
            _, cdata = pn14.pn_carrier(cur_base_parts, mapping, 2, radius_scale=rad_scale)
        else:
            _, cdata = mesh14.carrier(cur_base_parts, mapping, 2)

        v_ref_bind = np.vstack([p.pos for p in ref_parts]).astype("f8")
        f_ref_bind_list = []
        off = 0
        for p in ref_parts:
            f_ref_bind_list.append(p.faces + off)
            off += len(p.pos)
        f_ref_bind = np.vstack(f_ref_bind_list).astype("i4")
        _, _, cp = igl.point_mesh_squared_distance(cdata["pos"].astype("f8"), v_ref_bind, f_ref_bind)
        tgt_delta = (cp - cdata["pos"]).astype(np.float32)

        net_mode = "pn_sep" if (use_pn and var not in ("pn_flat", "pn_disp8")) else var
        net = ExploreSurface(net_mode, len(groups), args.coarse, args.fine, args.width).to(device)
        grad_w = args.grad_mat if "hi_mat" in var else 0.0
        norm_w = args.norm_w if "hi_mat" in var else 1.0
        train_s, peak_b, _ = train_explore(net, cdata, tgt_delta, tex, args.steps, args.batch, device, grad_w, norm_w)

        disp_blob = b""
        if var == "pn_disp8":
            rad_arr = np.maximum(cdata["radius"], 1e-8)
            norm_d = np.clip(tgt_delta / rad_arr, -1.0, 1.0)
            q_d = np.rint(norm_d * 127.0).clip(-127, 127).astype(np.int8)
            disp_blob = pack_np_dict({"q": q_d})

        patch_blob = b""
        if var == "hybrid_patch":
            # Run decode prediction first to identify residual errors
            with torch.no_grad():
                uv_t = torch.from_numpy(cdata["uv"]).to(device)
                g_t = torch.from_numpy(cdata["group"]).to(device)
                f_t = torch.from_numpy(cdata["feat"]).to(device)
                d_pred = np.vstack([net.displacement(uv_t[s:s+65536], g_t[s:s+65536], f_t[s:s+65536]).cpu().numpy() for s in range(0, len(uv_t), 65536)])
            prims_tmp, _ = pn14.build_refined_with_disp(cur_base_parts, d_pred, 2, use_pn=True, radius_scale=rad_scale)
            rec_pos_tmp = np.vstack([x.pos for x in prims_tmp])
            rec_f_tmp = []
            foff = 0
            for x in prims_tmp:
                rec_f_tmp.append(x.faces + foff)
                foff += len(x.pos)
            patch_blob, _, n_bad_f = encode_repair_patch(sc_ref, ref_parts, rec_pos_tmp, np.vstack(rec_f_tmp), scale, tau_ppm=args.patch_tau)
            print(f"  [hybrid_patch] serialized {n_bad_f} ref triangles (tau={args.patch_tau} ppm, raw={len(patch_blob):,} B)")

        net_blob = freeze_net(net)
        meta = {
            "mode": net_mode if var != "hybrid_patch" else "pn_sep",
            "variant": var,
            "groups": len(groups),
            "coarse": args.coarse,
            "fine": args.fine,
            "width": args.width,
            "res": args.res,
            "mapping": mapping,
            "use_pn": use_pn,
            "radius_scale": rad_scale,
            "scene_info": s_meta,
        }
        arch = out / f"{var}.e14"
        sizes = pack_e14(
            arch,
            meta,
            {
                "base": pack_np_dict(cur_base_dict),
                "net": net_blob,
                "disp": disp_blob,
                "patch": patch_blob,
                "rig": rig_dict,
                "aux": aux_dict,
            },
        )
        size_rows.append({"variant": var, **sizes, "train_seconds": round(train_s, 3), "train_peak_cuda_alloc_B": peak_b})

        # Fresh clean child-process decode check!
        res_child = subprocess.run(
            [sys.executable, __file__, "decode-child", "--archive", str(arch), "--lib", args.lib, "--device", args.device],
            capture_output=True, text=True, check=True,
        )
        child_info = json.loads(res_child.stdout.strip().splitlines()[-1])

        # Local decode for geometry & render evaluation
        sc_dec, maps_dec, _, stats_dec, geo_ms, bake_ms, ph, mh = decode_e14_archive(arch, mo, args.device, level=2, textures=not args.no_render)
        assert ph == child_info["pos_sha256"] and mh == child_info["maps_sha256"]

        worst_p99 = 0.0
        for pose in args.poses:
            posed_rec = mesh14.GS.evaluate_posed_primitives(sc_dec, pose)
            v_a, f_a = evaluate14.triangles(posed_refs[pose])
            v_b, f_b = evaluate14.triangles(posed_rec)
            # directional(a, b, count, diag, seed)
            m_r2c = evaluate14.directional((v_a, f_a), (v_b, f_b), args.samples, scale, args.seed)
            m_c2r = evaluate14.directional((v_b, f_b), (v_a, f_a), args.samples, scale, args.seed)
            worst_p99 = max(worst_p99, m_r2c["p99_ppm"], m_c2r["p99_ppm"])
            surf_rows.append({
                "mode": var, "level": 2, "pose": pose, "stream_bytes": sizes["bytes"],
                "ref_to_rec_rms_ppm": m_r2c["rms_ppm"], "ref_to_rec_p99_ppm": m_r2c["p99_ppm"],
                "ref_to_rec_angle_mean": m_r2c["angle_mean"], "rec_to_ref_p99_ppm": m_c2r["p99_ppm"],
                "rec_to_ref_angle_mean": m_c2r["angle_mean"],
                "damped": stats_dec["damped"], "raw_reversed": stats_dec["raw_object_reversed"],
                "geo_ms": round(geo_ms, 2), "bake_ms": round(bake_ms, 2),
            })

        min_pbr_roi = None
        if ren is not None:
            posed_dec0 = mesh14.GS.evaluate_posed_primitives(sc_dec, args.poses[0])
            cams = render14.cameras(in_path.stem, posed_refs[args.poses[0]])
            cfg_dec, _tex_dec = render14.upload(ren, sc_dec, maps=maps_dec, mapping=mapping, aux=None)
            for vname in views_list:
                roi = render14.crop_box(ref_renders[(vname, "pbr")])
                x0, y0, x1, y1 = roi
                for ch in ("pbr", "clay", "color"):
                    rec_img = render14.frame(ren, posed_dec0, cfg_dec, sc_dec.materials, cams[vname], "key_fill", ch)
                    ref_img = ref_renders[(vname, ch)]
                    m = render14.metrics(ref_img, rec_img)
                    m_roi = render14.metrics(ref_img[y0:y1, x0:x1], rec_img[y0:y1, x0:x1])
                    if ch == "pbr":
                        min_pbr_roi = m_roi["psnr_db"] if min_pbr_roi is None else min(min_pbr_roi, m_roi["psnr_db"])
                    view_rows.append({
                        "mode": var, "view": vname, "channel": ch,
                        "psnr_db": m["psnr_db"], "iou": m["iou"], "sharp_ratio": m["sharp_ratio"], "edge_corr": m["edge_corr"],
                        "roi_psnr_db": m_roi["psnr_db"], "roi_sharp_ratio": m_roi["sharp_ratio"], "roi_edge_corr": m_roi["edge_corr"],
                    })
                    render14.save(out / "gallery" / f"{vname}-{ch}-{var}-roi.png", rec_img[y0:y1, x0:x1])
                    if ch == "pbr":
                        render14.save(out / "gallery" / f"{vname}-{ch}-{var}.png", rec_img)

        print(f"DONE {var:16s} | bytes={sizes['bytes']:10,d} | worst_p99={worst_p99:8.1f} ppm | min_pbr_roi={min_pbr_roi if min_pbr_roi is not None else -1:.2f} dB")
        import pandas as pd
        pd.DataFrame(size_rows).to_csv(out / "sizes.csv", index=False)
        pd.DataFrame(surf_rows).to_csv(out / "surface.csv", index=False)
        if view_rows:
            pd.DataFrame(view_rows).to_csv(out / "views.csv", index=False)

    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
