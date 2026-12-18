"""Reproduce the static layout and quantization audit. No GPU timing.
Requires Python 3.10+ and NumPy. Run on the 5 original, unmodified models
from https://github.com/iveevi/ngf/tree/1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc/resources/models
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

BLOBS = {
    "armadillo.bin": "d9abda2bad9e55c480a8ab2d095f94c4dca09a68",
    "buddha.bin": "e2df1cbd4fa8f66d0da238e6b406e46b53923eac",
    "dragon.bin": "dd0450757cde6c8e1546c9d8d40574b08e9f7d99",
    "ganesha.bin": "84cf5c1cda02668201fcfc7b2e18964dd22231a8",
    "nefertiti.bin": "2e51066e6c86cdfa9f21d4a37eefadbd3272aef3",
}
COMMIT = "1cfe0b8a8f2381b65d7ee354337e1b38d6a982dc"
K = 15


def read_model(path):
    data = path.read_bytes()
    digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if BLOBS[path.name] != digest:
        raise ValueError("Unexpected git blob for " + path.name)
    at = 0

    def block(dtype, *shape):
        nonlocal at
        v = np.frombuffer(data, dtype, int(np.prod(shape)), at).reshape(shape)
        at += v.nbytes
        return v

    def dims(n):
        return tuple(map(int, block("<i4", n)))

    p, v, f = dims(3)
    xyz = block("<f4", v, 3)
    features = block("<f4", v, f)
    faces = block("<i4", p, 4)
    weights = [block("<f4", *dims(2)) for _ in range(4)]
    biases = [block("<f4", *dims(1)) for _ in range(4)]
    assert at == len(data) and 0 <= faces.min() <= faces.max() < v
    assert [w.shape for w in weights] == [(64, f + 48), (64, 64), (64, 64), (3, 64)]
    assert all(len(b) == len(w) for b, w in zip(biases, weights))
    return xyz, features, faces, weights, biases, at


def interpolate_grid(k):
    u, v = np.meshgrid(np.linspace(0, 1, k, dtype="f"), np.linspace(0, 1, k, dtype="f"))
    return np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=-1).reshape(-1, 4)


def evaluate(xyz, feature, faces, weights, biases):
    # CPU reference, following source/ngf.py. Count each parametric sample once per patch.
    basis = interpolate_grid(K)
    values = []
    for j in range(0, len(faces), 48):
        idx = faces[j : j + 48]
        pos = (basis @ xyz[idx]).reshape(-1, 3)
        code = (basis @ feature[idx]).reshape(-1, feature.shape[1])
        parts = [code]
        for t in range(8):
            x = pos * (2**t)
            parts.extend([np.sin(x), np.cos(x)])
        a = np.concatenate(parts, axis=1)
        for i, (w, b) in enumerate(zip(weights, biases)):
            a = a @ w.T + b
            if i < 3:
                a = np.maximum(a, 0.01 * a)
        values.append(pos + a)
    return np.vstack(values).astype("d")


def angle_metrics(ref, test, diag):
    # Use the reference's shorter diagonal for both meshes. Each triangle gets one vote.
    tmp = np.arange(len(ref)).reshape(-1, K, K)[:, :-1, :-1].ravel()
    a, b, c, d = tmp, tmp + 1, tmp + K + 1, tmp + K
    lengths = lambda i, j: np.sum((ref[i] - ref[j]) ** 2, axis=1)
    use_ac = lengths(a, c) <= lengths(b, d)
    i = np.concatenate([a, np.where(use_ac, a, b)])
    j = np.concatenate([b, c])
    k = np.concatenate([np.where(use_ac, c, d), d])

    def normals(p):
        return np.cross(p[j] - p[i], p[k] - p[i])

    u, w = normals(ref), normals(test)
    threshold = 1e-14 * diag * diag
    good = np.linalg.norm(u, axis=1) > threshold
    collapsed = np.linalg.norm(w, axis=1) <= threshold
    theta = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), np.sum(u * w, axis=1)))
    theta[collapsed] = 180
    critical = good & (theta > 90)
    ar = np.linalg.norm(u, axis=1)
    return {
        "n_triangles": len(i),
        "skipped_reference": int((~good).sum()),
        "collapsed": int((collapsed & good).sum()),
        "normal_p95_deg": round(np.percentile(theta[good], 95), 6),
        "normal_p99_deg": round(np.percentile(theta[good], 99), 6),
        "normal_gt90": int(critical.sum()),
        "gt90_area_fraction": float(ar[critical].sum() / ar[good].sum()),
        "gt90_max_area_div_median": float(ar[critical].max(initial=0) / np.median(ar[good])),
    }


def audit(path):
    xyz, x, faces, weights, biases, n = read_model(path)
    p = len(faces)
    v, f = x.shape
    mac = sum(w.size for w in weights)
    # Packed vec4 biases. These are logical byte counts of image contents.
    fixed = 16 * (p + v) + 4 * mac + 16 * ((sum(b.size for b in biases) + 3) // 4)
    expanded = fixed + 16 * p * f
    shared = fixed + 4 * v * f
    info = {
        "model": path.stem,
        "blob": BLOBS[path.name],
        "patches": p,
        "control_v": v,
        "F": f,
        "file_B": n,
        "as_uploaded_B": expanded,
        "shared_f32_B": shared,
        "shared_f16_B": fixed + 2 * v * f,
        "shared_u8_B": fixed + v * f + 8 * f,
        "expanded_over_file": round(expanded / n, 5),
        "mac_per_sample": mac,
        "k15_samples": p * 225,
        "k15_shader_evals": p * 256,
        "k15_triangles": p * 392,
        "k15_total_mlp_mac": p * 256 * mac,
    }
    # All other weights and inputs remain FP32. UNORM8 uses two FP32 parameters per channel.
    lo = x.min(axis=0)
    span = np.ptp(x, axis=0)
    step = np.where(span > 0, span / 255, 1.0)
    x8 = np.rint((x - lo) / step).clip(0, 255).astype("u1").astype("f") * step + lo
    ref = evaluate(xyz, x, faces, weights, biases)
    diag = np.linalg.norm(np.ptp(ref, axis=0))
    rows = []
    for label, quant in [("f16", x.astype("f2").astype("f")), ("u8", x8)]:
        test = evaluate(xyz, quant, faces, weights, biases)
        d = np.linalg.norm(test - ref, axis=1) * 1e6 / diag
        assert np.all(np.isfinite(d))
        rows.append(
            dict(
                model=path.stem,
                quant=label,
                k=K,
                point_count=len(d),
                rms_ppm=round(np.sqrt(np.mean(d * d)), 5),
                p95_ppm=round(np.percentile(d, 95), 5),
                p99_ppm=round(np.percentile(d, 99), 5),
                max_ppm=round(d.max(), 5),
                **angle_metrics(ref, test, diag),
            )
        )
    return info, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="Path to ngf/resources/models")
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sizes, errors = [], []
    for name in sorted(BLOBS):
        row, err = audit(args.models / name)
        sizes.append(row)
        errors.extend(err)
        print(
            name,
            row["file_B"],
            row["as_uploaded_B"],
            [float(e["p99_ppm"]) for e in err],
            flush=True,
        )
    for fn, rows in [("storage.csv", sizes), ("positions.csv", errors)]:
        with (args.out / fn).open("w", encoding="utf-8", newline="") as sink:
            tab = csv.DictWriter(sink, fieldnames=list(rows[0]), lineterminator="\n")
            tab.writeheader()
            tab.writerows(rows)
