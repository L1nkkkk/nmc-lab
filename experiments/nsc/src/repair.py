from learn import *


def blocks(b):
    result = []
    i = 8
    while i < len(b):
        row, i = read(b, i)
        result.append(row)
    return result


def output(n, tag, b):
    name = f"{n}-{tag}-1-17"
    Path("streams/" + name + ".s10").write_bytes(b)
    print(name, len(b), len(gzip.compress(b, 6, mtime=0)), flush=True)


def fix(n):
    data = dataset(n)
    v, fs, mat, em = data
    for tag in ["B", "D", "F"]:
        b = Path(f"streams/{n}-{tag}-1-17.s10").read_bytes()
        t, p, d, _ = parse(b)
        parts = blocks(b)
        vb, _ = anchor(d, p)
        q, s = quant(v[:, :3], 16)
        first, inv = np.unique(
            vb[:, :3], axis=0, return_index=True, return_inverse=True
        )[1:]
        alias = (v[first[inv.ravel()], :3] != v[:, :3]).any(1)
        ids = np.flatnonzero(np.bincount(inv.ravel(), weights=alias)[inv.ravel()] > 0)
        if len(ids):
            parts[0].update(dict(pinID=ids.astype("u2"), pinXYZ=q[ids], precise=s))
        # At 16 bits near-coincident source seam copies still use identical stored values.
        x = stream(parts, tag, p)
        output(n, tag + "P", x)
        if tag == "D":
            mask = decode(x)[2]
            parts[-1]["tail"] = fittex(u8(0.5 + (mat.astype("f") - mask) / 510), 5, 4)
            output(n, "DPX", stream(parts, tag, p))
    for rate in [1, 2]:
        for fp in [(4, 4), (10, 6), (6, 5), (10, 4), (5, 5), (8, 8)]:
            if fp == (4, 4) and rate == 2:
                continue
            write(n, "T", rate, foot=fp)


if __name__ == "__main__":
    for n in ["rock", "foil", "Corset"]:
        fix(n)
