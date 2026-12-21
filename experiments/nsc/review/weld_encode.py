"""Optional collision identifiers in an unstructured mesh. Only the ordinal within a coarse group is coded."""

from hybrid_decode import *
from rewrap import split
from cross import report

root = Path("weld")
root.mkdir(exist_ok=True)
info = []
for n in ["rock", "foil", "BoomBox", "Corset"]:
    v = dataset(n)[0]
    src = v[:, :3]
    _, j, t = np.unique(src, axis=0, return_index=True, return_inverse=True)
    target = j[t.ravel()]
    base = Path("hybrid") / (n + "-HL-7-17.s10")
    coarse = anchor(parse(base.read_bytes())[2], False)[0][:, :3]
    r, order, rem, start, width, rep = layout(coarse)
    diff = int((target != rep).sum())
    offset = np.argsort(order)[target[rem]] - start[r[rem]]
    w = np.packbits(
        np.concatenate([(i >> np.arange(k)) & 1 for i, k in zip(offset, width)]).astype("u1"),
        bitorder="little",
    )
    assert np.array_equal(weld_map(coarse, w), target)
    size = 0
    count = 0
    if diff:
        for path in sorted(Path("hybrid").glob(f"{n}-H*.s10")):
            buf = path.read_bytes()
            alg, _, d, _ = parse(buf)
            assert np.array_equal(coarse, anchor(d, False)[0][:, :3])
            items = split(buf)
            items[0]["weld"] = w
            b = stream(items, alg, False)
            (root / path.name).write_bytes(b)
            size = len(b) - len(buf)
            count += 1
    info.append(
        dict(
            asset=n,
            vertices=len(v),
            coarse_groups=len(np.unique(r)),
            source_groups=len(j),
            merged=len(j) - len(np.unique(r)),
            wrong_ids=diff,
            raw_record=size,
            streams=count,
        )
    )
report("weld_budget", info)
