"""Standalone NSC14 research bitstream reader/writer for trusted local experiment files."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import struct
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd
from PIL import Image

import mesh14 as M
from mesh14 import GS
from network14 import Surface, bake, CONTROLS

MAGIC = b"NSC14v1\n"


def js(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False,
                      default=lambda x: x.tolist(), allow_nan=False).encode()


def freeze(d):
    stream = io.BytesIO()
    if any(np.asarray(v).dtype.hasobject for v in d.values()):
        raise ValueError("Numeric arrays only")
    np.savez(stream, **d)
    return zstd.ZstdCompressor(level=7).compress(stream.getvalue())


def thaw(blob):
    raw = zstd.ZstdDecompressor().decompress(blob)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return dict(f)


def pack(path, meta, sections):
    chunks = {"meta": zstd.ZstdCompressor(level=7).compress(js(meta)), **sections}
    header = js([[k, len(b), hashlib.sha256(b).hexdigest()] for k, b in chunks.items()])
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(MAGIC + struct.pack("<I", len(header)) + header)
        for b in chunks.values():
            f.write(b)
    tmp.replace(path)
    sizes = {k: len(b) for k, b in chunks.items()}
    sizes["header"] = len(MAGIC)+4+len(header)
    assert sum(sizes.values()) == path.stat().st_size
    return sizes


def unpack(path):
    with path.open("rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError("Bad stream magic")
        n, = struct.unpack("<I", f.read(4))
        if n > 65536:
            raise ValueError("Oversized directory")
        chunks = {}
        for k, size, expected in json.loads(f.read(n)):
            if k in chunks or not 0 <= size <= path.stat().st_size:
                raise ValueError("Invalid directory")
            blob = f.read(size)
            if len(blob) != size or hashlib.sha256(blob).hexdigest() != expected:
                raise ValueError(f"Corrupt section {k}")
            chunks[k] = blob
        if f.read(1):
            raise ValueError("Trailing data")
    meta = json.loads(zstd.ZstdDecompressor().decompress(chunks.pop("meta")))
    return meta, {k: thaw(b) for k, b in chunks.items()}


def scene_info(sc, mapping):
    """Keep auxiliary textures and animation as actual, common charged bytes."""
    meta = dict(name=sc.name, nodes=sc.nodes, roots=sc.root_nodes,
                instances=[asdict(x) for x in sc.instances],
                materials=[asdict(x) for x in sc.materials],
                skins=[s.joints for s in sc.skins],
                samplers=[s.interpolation for s in sc.anim_samplers],
                channels=[asdict(x) for x in sc.anim_channels],
                duration=sc.anim_duration, mapping=mapping, nimages=len(sc.images))
    rig, aux = {}, {}
    for i, s in enumerate(sc.skins):
        rig[f"ibm{i}"] = s.inverse_bind_matrices.astype("f4")
    for i, s in enumerate(sc.anim_samplers):
        rig[f"time{i}"], rig[f"values{i}"] = s.times.astype("f4"), s.values.astype("f4")
    for m, group in zip(sc.materials, mapping):
        keep = [m.emissive_img, m.clearcoat_img]
        if group < 0:
            keep.extend([m.base_img, m.normal_img, m.mr_img, m.occ_img])
        elif m.alpha_mode != "OPAQUE":
            aux[f"alpha{group}"] = sc.decode_image_rgba(m.base_img)[..., 3].copy()
        for i in keep:
            if i is not None:
                aux[f"img{i}"] = np.frombuffer(sc.images[i].raw_bytes, np.uint8)
    return meta, {"rig": freeze(rig), "aux": freeze(aux)}


def restore_scene(meta, prims, rig, aux):
    images = [None]*meta["nimages"]
    for key, value in aux.items():
        if key.startswith("img"):
            i = int(key[3:])
            b = value.tobytes()
            with Image.open(io.BytesIO(b)) as im:
                images[i] = GS.ImageRecord(i, b, im.get_format_mimetype(), im.width, im.height,
                                           im.mode, hashlib.sha256(b).hexdigest())
    meshes = [[] for _ in range(max(p.mesh_id for p in prims)+1)]
    for p in prims:
        meshes[p.mesh_id].append(p)
    mats = []
    for row in meta["materials"]:
        d = row.copy()
        for k in ("base_color_factor", "emissive_factor"):
            d[k] = np.array(d[k], "f4")
        mats.append(GS.MaterialSlot(**d))
    instances = [GS.MeshInstance(**{**d, "world_matrix": np.array(d["world_matrix"])})
                 for d in meta["instances"]]
    skins = [GS.SkinData(j, rig[f"ibm{i}"].astype(float)) for i, j in enumerate(meta["skins"])]
    samplers = [GS.AnimSamplerData(rig[f"time{i}"].astype(float), rig[f"values{i}"].astype(float), k)
                for i, k in enumerate(meta["samplers"])]
    return GS.SceneAsset(meta["name"], Path(), 0, "", meta["nodes"], meta["roots"], meshes,
                         instances, mats, images, skins, samplers,
                         [GS.AnimChannel(**d) for d in meta["channels"]], meta["duration"])


def qdisp(base, refined, delta):
    off, d = 0, {}
    for i, (b, p) in enumerate(zip(base, refined)):
        d[str(i)] = np.rint(delta[off+len(b.pos):off+len(p.pos)]*127).astype("i1")
        off += len(p.pos)
    return freeze(d)


def explicit(base, refined, data):
    arrays = []
    for i, (b, p) in enumerate(zip(base, refined)):
        n = len(p.pos)-len(b.pos)
        q = data[str(i)][:n]
        if len(q) != n:
            raise ValueError("Missing explicit displacements")
        arrays.append(np.vstack([np.zeros_like(b.pos), q.astype("f4")/127]))
    return np.vstack(arrays)


@torch.inference_mode()
def decode(path, mo, device="cpu", level=2, disable_geometry=False, textures=True):
    t0 = time.perf_counter()
    meta, raw = unpack(path)
    mode = meta["net"]["mode"]
    if level not in (0, 1, 2):
        raise ValueError("Expected LOD 0/1/2")
    if mode == "full":
        level = 0
    base = M.decode_base(raw["base"], mo)
    refined, x = M.carrier(base, meta["mapping"], level)
    net = Surface.restore(meta["net"], raw["net"], device)
    pos = x["pos"].copy()
    if level and not disable_geometry:
        if mode == "disp8":
            pos += x["radius"]*explicit(base, refined, raw["disp"])
        elif mode not in CONTROLS:
            ids = np.flatnonzero(x["radius"][:, 0] > 0)
            for start in range(0, len(ids), 65536):
                k = ids[start:start+65536]
                inp = [torch.as_tensor(x[key][k], device=device) for key in ("uv", "group", "feat")]
                pos[k] += x["radius"][k]*net.displacement(*inp).cpu().numpy()
    raw_reversals, damped = 0, 0
    if level and not disable_geometry and mode != "flat":
        pos, raw_reversals, damped = M.limit_motion(x["pos"], pos, x["faces"])
    prims = M.deform(refined, pos)
    scene = restore_scene(meta, prims, raw["rig"], raw["aux"])
    t1 = time.perf_counter()
    maps = {}
    if textures:
        for i in range(meta["net"]["groups"]):
            maps[i] = bake(net, i, meta["resolution"], device)
    map_hash = hashlib.sha256()
    for array in maps.values():
        map_hash.update(memoryview(array))
    stats = dict(mode=mode, level=level, stream_bytes=path.stat().st_size,
                 carrier_faces=sum(len(p.faces) for p in base), faces=len(x["faces"]),
                 raw_object_reversed=raw_reversals, damped=damped, vertices=len(pos), moved=int(np.any(pos != x["pos"], axis=1).sum()),
                 geometry_and_load_ms=(t1-t0)*1000, bake_ms=(time.perf_counter()-t1)*1000,
                 position_sha256=hashlib.sha256(pos.tobytes()).hexdigest(),
                 maps_sha256=map_hash.hexdigest())
    if not np.isfinite(pos).all():
        raise ValueError("Non-finite geometry")
    return scene, maps, meta["mapping"], raw["aux"], stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stream", type=Path)
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--level", type=int, default=2, choices=(0, 1, 2))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--no-geo", action="store_true")
    parser.add_argument("--mesh-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sc, maps, _, _, stats = decode(args.stream, M.library(args.lib), args.device,
                                  args.level, args.no_geo, not args.mesh_only)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        posed = GS.evaluate_posed_primitives(sc, .25)
        with (args.out / "world.obj").open("w", encoding="utf8") as out:
            off = 1
            for i, p in enumerate(posed):
                out.write(f"o part{i}\n")
                np.savetxt(out, p["pos"], fmt="v %.9g %.9g %.9g")
                np.savetxt(out, p["faces"]+off, fmt="f %d %d %d")
                off += len(p["pos"])
        for i, a in maps.items():
            Image.fromarray(a[:, :, :3]).save(args.out / f"base{i}.png")
            np.save(args.out / f"pbr{i}.npy", a, allow_pickle=False)
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
