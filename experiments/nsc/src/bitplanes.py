"""Reversible residual bit transpose. Test delivery reordering without changing the codec."""

from format10 import *
from pathlib import Path
from probes import store


def transpose(raw, back=False):
    tag, p, d, ends = parse(raw)
    n = 1 if p else 3
    ids = groups(d, p)
    result = bytearray(raw[:8])
    for j, start in enumerate([8] + ends[:-1]):
        block, i = read(raw, start)
        for name, c, k in zip(["geom", "mat"], [n, 8], d["depth"]):
            size = len(ids[j]) * c * int(k)
            u = np.unpackbits(block[name], bitorder="little")
            if back:
                bits = u[:size].reshape(c, int(k), -1).transpose(2, 0, 1)
            else:
                bits = u[:size].reshape(-1, c, int(k)).transpose(1, 2, 0)
            block[name] = np.packbits(bits.ravel(), bitorder="little")
        result += pack(block)
    return bytes(result)


def run():
    rows = []
    for pp in sorted(Path("streams").glob("*.s10")):
        name = pp.stem
        n, m, r, s = name.split("-")
        if m not in ["D", "L", "DS"]:
            continue
        raw = pp.read_bytes()
        alt = transpose(raw)
        z = gzip.compress(b"B" + alt, 6, mtime=0)
        assert len(raw) == len(alt) and transpose(gzip.decompress(z)[1:], True) == raw
        if r == "1" and s == "17" and n in ["rock", "plate"]:
            pp.with_suffix(".bp.gz").write_bytes(z)
        d = parse(raw)[2]
        residual = b"".join(
            d[k].tobytes() for k in sorted(d) if k.startswith(("geom", "mat"))
        )
        weights = b"".join(d[k].tobytes() for k in sorted(d) if k.startswith("h"))
        gz = lambda a: len(gzip.compress(a, 6, mtime=0))
        rows.append(
            dict(
                file=name,
                asset=n,
                method=m,
                rate=r,
                seed=s,
                raw=len(raw),
                gzip=gz(raw),
                plane_gzip=len(z),
                delta=len(z) - gz(raw),
                q_only=gz(residual),
                w_only=gz(weights) if weights else 0,
                exact=True,
            )
        )
    store("bitplanes", rows)


if __name__ == "__main__":
    run()
