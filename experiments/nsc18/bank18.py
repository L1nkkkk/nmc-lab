"""Official ntc-cli and native BCn, with material groups and a common per-image ledger."""

from common18 import *
import subprocess, zipfile, shutil, gc
from PIL import Image
import tex_codecs as T
import match16 as U
import stage16 as P
import zstandard as zstd


def half(src, mo):
    # Small primitives and no-normal slots make NSC17's exact protection infeasible on WarriorGirl.
    if src.name != "WarriorGirl":
        high, lo, ids, parts = shape(src, mo, False, 0.50)
        return high, lo, ids, "nsc17-protected"
    best = None
    for r in (0.30, 0.32, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40):
        hi, d, ix, _, rows = P.protected(src, mo, r, 0)
        n = sum(q["base_F"] for q in rows)
        if n <= count(src) // 2 and (best is None or n > best[0]):
            best = (n, hi, A.raw_base(src, mo, d), ix, r)
    if best is None:
        raise ValueError("no protected WarriorGirl base below 50%")
    return (*best[1:4], "nsc16-protected-" + str(best[4]))


def base_files(src, mo, path):
    high, lo, ids, method = half(src, mo)
    raw, ix, _, _ = S.simplify(src, mo, 1.0, 0, False, False)
    full = A.raw_base(src, mo, raw)
    octets = {str(i): A.oct_encode(p.normals[k]) for i, (p, k) in enumerate(zip(M.parts(src), ix))}
    A.save_model(path / "full.n17", full, mo, {}, "full", base=raw, oct=octets)
    A.save_model(path / "half.n17", lo, mo, {}, "half")
    records = []
    for tag, sc in [("full", full), ("half", lo)]:
        f = path / (tag + ".n17")
        dec, _, _ = A.decode(f, mo)
        require(count(dec) == count(sc), "wrong baseline face count")
        if tag == "half":
            for p, q in zip(M.parts(lo), M.parts(dec)):
                require(np.array_equal(p.faces, q.faces), "base face order")
        records.append(
            dict(
                asset=src.name,
                kind=tag,
                method=method if tag == "half" else "Q16-oct8",
                source_F=count(src),
                draw_F=count(dec),
                mesh_B=f.stat().st_size,
                sha=sha(f),
            )
        )
    dump(path / "baseline.csv", records)


def make_rebake(src, mo, path, baseline, tools):
    high, lo, ids, _ = half(src, mo)
    dec = A.decode(baseline / "half.n17", mo)[0]
    srcs, bases, parts = map(M.parts, (high, lo, dec))
    require(len(srcs) == len(bases) == len(parts) == len(ids), "wrong primitive count")
    for p, q in zip(bases, parts):
        require(np.array_equal(p.faces, q.faces), "rebake endpoint mismatch")
    fn = U.compile_matcher(tools)
    scales = np.array([src.materials[p.material_id].normal_scale for p in srcs], "f4")
    rows = []
    for k in sorted({m.normal_img for m in src.materials if m.normal_img is not None}):
        selected = [i for i, p in enumerate(srcs) if src.materials[p.material_id].normal_img == k]
        require(selected and np.all(scales[selected] == 1), "normal scale or slot")
        vs, fs, _ = U.buffers(srcs, bases, parts, ids, [0] * len(parts), selected)
        xy = src.decode_image_rgba(k)[:, :, :2].copy()
        baked, _, stats, tot = U.match(fn, vs, fs, xy, scales, np.zeros(xy.shape[:2], "u1"))
        require(stats[:, 5].sum() > 0, "no matched texels")
        np.save(path / f"{k}.npy", baked, allow_pickle=False)
        rows.append(dict(asset=src.name, image=k, **tot, **dict(zip(U.STAT, map(int, stats.sum(0))))))
        src._img_cache.clear()
    dump(path / "coverage.csv", rows)


def groups(src):
    seen = set()
    out = []
    for mat in src.materials:
        bysize = {}
        for field in ("base_img", "normal_img", "mr_img", "occ_img", "emissive_img", "clearcoat_img"):
            k = getattr(mat, field)
            if k is None or k in seen:
                continue
            seen.add(k)
            im = src.images[k]
            channels = {
                "base_img": "RGBA" if mat.alpha_mode != "OPAQUE" else "RGB",
                "normal_img": "RG",
                "occ_img": "R",
                "clearcoat_img": "R",
                "mr_img": "RGB",
                "emissive_img": "RGB",
            }[field]
            bysize.setdefault((im.width, im.height), []).append(
                dict(
                    id=k,
                    w=im.width,
                    h=im.height,
                    role=field,
                    swizzle=channels,
                    srgb=field in ("base_img", "emissive_img"),
                )
            )
        for part in bysize.values():
            require(sum(len(m["swizzle"]) for m in part) <= 16, "too many NTC channels")
            out.append(part)
    for k, im in enumerate(src.images):
        if k not in seen:
            out.append([dict(id=k, w=im.width, h=im.height, role="unbound", swizzle="RGBA", srgb=False)])
            seen.add(k)
    require(seen == set(range(len(src.images))), "unaccounted texture images")
    return out


def call(cli, argv, log):
    t = time.perf_counter()
    with log.open("wb") as h:
        subprocess.run([str(cli), *map(str, argv)], check=True, stdout=h, stderr=subprocess.STDOUT)
    return time.perf_counter() - t


def test_cli(cli, folder):
    if not cli or not cli.is_file():
        raise FileNotFoundError("official ntc-cli.exe missing")
    log = folder / "ntc-help.log"
    call(cli, ["--help"], log)
    data = log.read_bytes()
    for k in [
        "loadManifest",
        "bitsPerPixel",
        "trainingSteps",
        "saveCompressed",
        "loadCompressed",
        "saveImages",
        "randomSeed",
    ]:
        require(k.encode() in data, "incompatible ntc-cli " + k)
    # Exercise the same I/O plus an actual new-process decode before using asset data.
    small = folder / "sanity"
    small.mkdir(exist_ok=True)
    items = []
    for i, ch in enumerate(["RGB", "RG", "R", "RGBA"]):
        im = np.zeros((256, 256, 4), "u1")
        im[:] = [55, 162, 215, 240]
        Image.fromarray(im).save(small / f"t{i}.png")
        items.append(dict(id=i, w=256, h=256, swizzle=ch, srgb=i == 0))
    saved, _, _, _ = ntc(cli, small, items, 4, 1024)
    rows = []
    for m in items:
        with Image.open(saved / f"t{m['id']}.png") as im:
            mode = im.mode
        img = read_png(saved, m)
        require(img.shape == (256, 256, 4), "ntc probe shape")
        # Check values as well as shape. Constant channels are deliberately distinct.
        for i, ch in enumerate(m["swizzle"]):
            target = (55, 162, 215, 240)[i]
            plane = img[:, :, i].astype("f4")
            rows.append(
                dict(
                    swizzle=m["swizzle"],
                    png_mode=mode,
                    channel=ch,
                    target=target,
                    mean=float(plane.mean()),
                    mae=float(np.abs(plane - target).mean()),
                )
            )
    dump(folder / "ntc_check.csv", rows)
    require(all(row["mae"] < 32 for row in rows), "NTC channel values disagree with probe, see ntc_check.csv")


def read_png(saved, m):
    with Image.open(saved / f"t{m['id']}.png") as im:
        require(im.size == (m["w"], m["h"]), "NTC shape")
        # NVIDIA RTXNTC 0.10.1b, tools/cli/Utils.cpp SavePNG. Two components
        # are GREY_ALPHA. LodePNG may losslessly optimize any of the four
        # layouts to indexed color, grayscale or a transparency key.
        ch = m["swizzle"]
        require(
            im.format == "PNG" and im.mode in ("1", "L", "LA", "P", "RGB", "RGBA"),
            "unexpected NTC image format",
        )
        require(ch in ("R", "RG", "RGB", "RGBA"), "unknown NTC swizzle")
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8, copy=True)
        if ch in ("R", "RG"):
            require(
                np.array_equal(rgba[..., 0], rgba[..., 1]) and np.array_equal(rgba[..., 0], rgba[..., 2]),
                "NTC expected grayscale",
            )
        if ch == "RG":
            rgba[..., 1] = rgba[..., 3]
            rgba[..., 2] = 255
        if ch != "RGBA":
            rgba[..., 3] = 255
        return rgba


def ntc(cli, folder, items, bpp, steps):
    manifest = folder / "inputs.json"
    save(
        manifest,
        dict(
            textures=[
                dict(
                    name="t" + str(m["id"]),
                    fileName=f"t{m['id']}.png",
                    isSRGB=m["srgb"],
                    channelSwizzle=m["swizzle"],
                )
                for m in items
            ]
        ),
    )
    bit = folder / "set.ntc"
    enc = call(
        cli,
        [
            "--loadManifest",
            manifest,
            "--compress",
            "--bitsPerPixel",
            bpp,
            "--trainingSteps",
            steps,
            "--randomSeed",
            1801,
            "--saveCompressed",
            bit,
        ],
        folder / "encode.log",
    )
    require(bit.stat().st_size > 0, "empty NTC")
    saved = folder / "decoded"
    saved.mkdir(exist_ok=True)
    for m in items:
        f = saved / f"t{m['id']}.png"
        if f.exists():
            f.unlink()
    dec = call(
        cli,
        [
            "--loadCompressed",
            bit,
            "--decompress",
            "--saveImages",
            saved,
            "--imageFormat",
            "png",
            "--bcFormat",
            "none",
        ],
        folder / "decode.log",
    )
    return saved, bit, enc, dec


def part(src, items, path, rb, bpp, steps, cli):
    # Endpoint files only. Caches and training inputs are never counted as delivered texture bytes.
    def original(m):
        k = m["id"]
        a = src.decode_image_rgba(k).copy()
        src._img_cache.clear()
        if rb and m["role"] == "normal_img":
            a[:, :, :2] = np.load(rb / f"{k}.npy", allow_pickle=False)
        return a

    enc = dec = 0.0
    payload = []
    quant = []
    if bpp:
        for m in items:
            Image.fromarray(original(m)).save(path / f"t{m['id']}.png", compress_level=1)
        saved, bit, enc, dec = ntc(cli, path, items, bpp, steps)
        payload = [bit]
        for m in items:
            (path / f"t{m['id']}.png").unlink()
    for m in items:
        k = m["id"]
        x = original(m)
        if bpp:
            y = read_png(saved, m)
        else:
            normal = m["role"] == "normal_img"
            start = time.perf_counter()
            raw = T.encode_bc5(x[:, :, :2].copy()) if normal else T.encode_bc7(x)
            bit = path / (str(k) + (".bc5" if normal else ".bc7"))
            bit.write_bytes(zstd.ZstdCompressor(level=9).compress(raw))
            enc += time.perf_counter() - start
            start = time.perf_counter()
            raw = zstd.ZstdDecompressor().decompress(bit.read_bytes())
            if normal:
                y = np.full_like(x, 255)
                y[:, :, :2] = T.decode_bc5(raw, m["w"], m["h"])
            else:
                y = T.decode_bc7(raw, m["w"], m["h"])
            dec += time.perf_counter() - start
            payload.append(bit)
            saved = path / "decoded"
            saved.mkdir(exist_ok=True)
            Image.fromarray(y).save(saved / f"t{k}.png", compress_level=1)
        mse = [
            float(np.mean(np.square(x[:, :, i].astype("f4") - y[:, :, i]), dtype="f8"))
            for i in range(len(m["swizzle"]))
        ]
        quant.append(
            dict(
                id=k,
                role=m["role"],
                channels=m["swizzle"],
                psnr=10 * np.log10(255**2 / max(1e-7, np.mean(mse))),
            )
        )
        del x, y
    return dict(
        B=sum(p.stat().st_size for p in payload),
        encode_s=enc,
        decode_s=dec,
        files=[p.name for p in payload],
        images=items,
        metrics=quant,
    )


def build_bank(src, root, bpp, steps, rb, cli, unit):
    index = []
    measurements = []
    mapping = {}
    for j, group in enumerate(groups(src)):
        sub = root / f"g{j:02}"
        r = unit(sub, lambda: part(src, group, sub, rb, bpp, steps, cli))
        index.append(dict(images=group, blobs=[sub.name + "/" + s for s in r["files"]]))
        n = group[0]["w"] * group[0]["h"]
        measurements.append(
            dict(
                asset=src.name,
                bank=root.name,
                group=j,
                num_images=len(group),
                texels=n,
                payload_B=r["B"],
                payload_bpp=8 * r["B"] / n,
                encode_s=r["encode_s"],
                decode_s=r["decode_s"],
            )
        )
        for m in group:
            mapping[m["id"]] = (sub, m)
    save(root / "layout.json", dict(codec="ntc" if bpp else "bc7-bc5-zstd", sets=index))
    dump(root / "sets.csv", measurements)
    rows = []
    for j, group in enumerate(groups(src)):
        r = read(root / f"g{j:02}" / "done.json")["value"]
        rows.extend(dict(asset=src.name, bank=root.name, group=j, **m) for m in r["metrics"])
    dump(root / "images.csv", rows)
    return dict(
        texture_B=(root / "layout.json").stat().st_size + sum(r["payload_B"] for r in measurements),
        groups=len(index),
        images=len(mapping),
        encode_s=sum(r["encode_s"] for r in measurements),
        decode_s=sum(r["decode_s"] for r in measurements),
    )


def attach(sc, root):
    d = read(root / "layout.json")
    lut = {m["id"]: (root / f"g{j:02}" / "decoded", m) for j, x in enumerate(d["sets"]) for m in x["images"]}
    require(len(lut) == len(sc.images), "wrong coverage")

    def decode(i):
        path, m = lut[i]
        if d["codec"] == "ntc":
            return read_png(path, m)
        with Image.open(path / f"t{i}.png") as im:
            return np.asarray(im.convert("RGBA"))

    sc.decode_image_rgba = decode
    return sc
