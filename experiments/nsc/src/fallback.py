from format10 import *

for n in ["Corset", "BoomBox"]:
    v, fs, m, em = dataset(n)
    parts = base(v, fs, False, 16, "T")
    pre = 0
    for j, o in enumerate(parts):
        nv = int(o["nm"][0])
        q = dec(o["vb"], True, nv)
        q[:, :3] = 0
        o["vb"] = enc(q, True, nv)
        o["prec" + str(j)] = enc(v[pre : pre + nv, :3].copy(), True, nv)
        pre += nv
    if em is not None:
        parts[0]["glow"] = astc(rgbaxyz(em), 6)
    for key, d in [
        ("TP4", {"astc": fittex(m, 4, 4)}),
        ("TPR", dict(rgb=astc(m[:, :, :4], 6), foot=bytes([6]), detail=m[:, :, 4:])),
    ]:
        b = stream([dict(parts[0], **d)] + parts[1:], "T", False)
        assert np.array_equal(decode(b)[0][:, :3], v[:, :3])
        Path("streams/" + n + "-" + key + "-2-17.s10").write_bytes(b)
