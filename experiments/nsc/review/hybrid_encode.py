"""Keep both ASTC maps identical. Vary position representations and predictors."""

from experiment import BASE
from hybrid_decode import *
from rewrap import split
from learn import tt, t, net, fit, weights, stats
from cross import get

folder = Path("hybrid")
folder.mkdir(exist_ok=True)


def stripped(z, astc):
    tag, p, d, _ = parse(z)
    rows = split(z)
    a = rows[0]
    assert not p and tag in ["DS", "L"]
    a["astc"] = astc
    a["scale"] = a["scale"][:, :3]
    a["depth"] = a["depth"][:1]
    for item in rows:
        item.pop("mat")
        item["sf"] = item["sf"][:3]
    if tag == "DS":
        pick = np.r_[0:3, 11:14]
        assert np.all(a["h2"][6:, :3] == 0) and np.all(np.delete(a["h0"][:, :6], pick, axis=0) == 0)
        a["h0"] = a["h0"][pick, :6]
        a["h1"] = a["h1"][:6]
        a["h2"] = a["h2"][:6, :3]
        a["h3"] = a["h3"][:3]
    return stream(rows, "HS" if tag == "DS" else "HL", p)


def condition(v, source, astc, tag, seed):
    # HG = geometry input only; HJ = add decoded ASTC. Both train exclusively for xyz.
    t.manual_seed(seed)
    np.random.seed(seed)
    rows = split(source)
    for part in rows:
        for key in ("mat", "geom", "sf"):
            part.pop(key)
    a = rows[0]
    a["astc"] = astc
    d = merge(rows)
    vb, _ = anchor(d, False)
    target = v[:, :3] - vb[:, :3]
    mm = sample(tex(astc, 128).astype("f") / 255, vb[:, 10:12])
    tar = np.c_[target, mm]
    scale = stats(tar)
    a["scale"] = scale if tag == "HJ" else scale[:, :3]
    y = (tar[:, : a["scale"].shape[1]] - a["scale"][0]) / a["scale"][1]
    ids = groups(d, False)
    data = []
    for i in [1, 2]:
        avg, x = context(y, neigh(np.concatenate(ids[:i]), ids[i], vb, False))
        data.append((x, y[ids[i], :3] - avg[:, :3]))
    x, q = [tt(np.vstack(s)) for s in zip(*data)]
    h = net(x.shape[1], 3, BASE["width"])
    fit([h], [], lambda step: (h(x) - q).square().mean(), BASE["steps"])
    a.update(weights(h))
    for k in BASE["residual_bits"]:
        a["depth"] = np.array([k], "u1")
        vals = y.copy()
        vals[:, :3] = 0
        prev = np.empty(0, "i")
        top = (1 << (k - 1)) - 1
        for i, idx in enumerate(ids):
            pr = predict(vals, prev, idx, vb, tag, a)
            delta = y[idx, :3] - pr
            sf = np.maximum(np.abs(delta).max(0), 1e-7) / top
            quantized = np.rint(delta / sf).clip(-top, top)
            rows[i]["sf"] = sf
            rows[i]["geom"] = bits((quantized + top).astype("u2"), k)
            vals[idx, :3] = pr + quantized * sf
            prev = np.r_[prev, idx]
        yield k, stream(rows, tag, False)


for n in ["rock", "foil", "BoomBox", "Corset"]:
    v, fs, m, e = dataset(n)
    label = "Tx" + "x".join(map(str, BASE["astc_blocks"]))
    reference = get(n, label, 2)
    orig = split(reference)[0]
    astc = orig["astc"]

    def save(tag, k, s, b):
        (folder / f"{n}-{tag}-{k}-{s}.s10").write_bytes(b)

    for k in BASE["position_bits"]:
        z = base(v, fs, False, k, "T")
        if "glow" in orig:
            z[0]["glow"] = orig["glow"]
        z[0]["astc"] = astc
        b = stream(z, "T", False)
        if k in [12, 16]:
            assert b == get(n, label, 1 if k == 12 else 2)
        save("T", k, 17, b)
    for r, k in enumerate(BASE["residual_bits"]):
        for source, seed in [("L", 17), ("DS", 17), ("DS", 43)]:
            z = get(n, source, r, seed)
            b = stripped(z, astc)
            save("HL" if source == "L" else "HS", k, seed, b)
    for tag in ["HG", "HJ"]:
        for s in BASE["seeds"]:
            for k, b in condition(v, get(n, "L", 1), astc, tag, s):
                save(tag, k, s, b)
    print(n, "done", flush=True)
