"""Lossless transport-only rate control for the same L stream. CPU float path validated locally.
Intentionally separate from random-access S10a. A mismatch fails the stored SHA-256 check.
"""

from format10 import *
import csv, hashlib, sys


def split(raw):
    rows = []
    k = 8
    while k < len(raw):
        row, k = read(raw, k)
        rows.append(row)
    return rows


def transform(raw, w, back, zig):
    tag, p, d, _ = parse(raw)
    assert tag == "L"
    parts = split(raw)
    vb, _ = anchor(d, p)
    a = 1 if p else 3
    val = np.zeros((len(vb), a + 8), "f")
    prev = np.empty(0, "i")
    for i, ind in enumerate(groups(d, p)):
        if i == 0:
            avg = np.zeros((len(ind), a + 8), "f")
            shift = avg
        else:
            avg, ctx = context(val, neigh(prev, ind, vb, p))
            shift = M(ctx, w, "h") if w else np.zeros_like(avg)
        sf = parts[i]["sf"]
        pred = np.rint(shift.astype("d") / sf).astype("int64")
        if "select" in w:
            pred[:, w["select"] == 0] = 0
        rec = []
        for k, key, sl in zip(
            d["depth"], ["geom", "mat"], [slice(0, a), slice(a, None)]
        ):
            k = int(k)
            top = (1 << (k - 1)) - 1
            bias = pred[:, sl]
            q = unbits(parts[i][key], k, bias.size).astype("int64").reshape(bias.shape)
            if back:
                if zig:
                    q = np.where(q % 2, (q + 1) // 2, -q // 2) + top
                q = (q + bias) % (1 << k)
                z = q
            else:
                z = (q - bias) % (1 << k)
                if zig:
                    # Map cyclic signed differences to zigzag with the extra positive code last.
                    z = z - top
                    z = np.where(z <= 0, -2 * z, 2 * z - 1)
            parts[i][key] = bits(z, k)
            rec.append(q - top)
        val[ind] = avg + np.hstack(rec).astype("f") * sf
        prev = np.r_[prev, ind]
    return stream(parts, tag, p)


def encode(raw, w, zig):
    alt = transform(raw, w, False, zig)
    return gzip.compress(
        b"RX10" + bytes([int(zig)]) + hashlib.sha256(raw).digest() + pack(w) + alt,
        6,
        mtime=0,
    )


def restore(b):
    x = gzip.decompress(b)
    assert x[:4] == b"RX10"
    w, end = read(x, 37)
    r = transform(x[end:], w, True, x[4])
    assert hashlib.sha256(r).digest() == x[5:37]
    return r


def run():
    out = csv.writer(open("raw/rewrap.csv", "w"))
    out.writerow(
        "asset rate seed mode zig file L_raw L_gzip weighted_gzip predictor_record bytes_before_outer exact".split()
    )
    for pp in sorted(Path("streams").glob("*-L-*.s10")):
        n, t, r, s = pp.stem.split("-")
        raw = pp.read_bytes()
        for seed in [17, 43]:
            for mode in ["L", "D", "DS"]:
                if mode == "L" and seed != 17:
                    continue
                dec_b = Path(f"streams/{n}-{mode}-{r}-{seed}.s10").read_bytes()
                dec_tag, p, d, _ = parse(dec_b)
                assert np.array_equal(d["scale"], parse(raw)[2]["scale"])
                w = {k: v for k, v in d.items() if k.startswith("h")}
                for zig in [0, 1]:
                    b = encode(raw, w, zig)
                    ref = restore(b)
                    assert ref == raw
                    f = Path(f"rewrap/{n}-{mode}-{r}-{seed}-{zig}.rx.gz")
                    f.write_bytes(b)
                    out.writerow(
                        [
                            n,
                            r,
                            seed,
                            mode,
                            zig,
                            f.name,
                            len(raw),
                            len(gzip.compress(raw, 6, mtime=0)),
                            len(b),
                            len(pack(w)),
                            len(gzip.decompress(b)),
                            True,
                        ]
                    )


def verify():
    for f in sorted(Path("rewrap").glob("*.gz")):
        n, mode, r, s, z = f.name.split("-")
        assert restore(f.read_bytes()) == Path(f"streams/{n}-L-{r}-17.s10").read_bytes()
    print("Verified", len(list(Path("rewrap").glob("*.gz"))), "lossless re-encodings")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif sys.argv[1] == "--verify":
        verify()
    else:
        Path(sys.argv[2]).write_bytes(restore(Path(sys.argv[1]).read_bytes()))
