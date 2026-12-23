"""Procedural contracts only: no dataset, fitting, or optimizer steps."""

from protocol19 import P, check_plan, need
import argparse, tempfile, io
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from cage19 import G, M, GS, C, Cage, morph, fresh
from train19 import pack, full, sample_truth, probe, diagnostic
from screen19 import Raster, Batch, losses
from shift19 import slots, Shift, Truth, PAIR, inputs
from judge19 import renderer, parity, upload, decode, R


def fixture():
    x, y = np.meshgrid(np.linspace(-1, 1, 10), np.linspace(-1, 1, 10))
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack((np.c_[a, a + 1, a + 11], np.c_[a + 11, a + 10, a])).astype("u4")
    p = np.stack([x, y, 0.2 * np.cos(x * 3) * np.cos(y * 2)], -1).reshape(-1, 3).astype("f4")
    t = GS.PrimitiveMesh(0, 0, "toy", 0, p, f, None, p[:, :2] * 0.49 + 0.5, None, None, None, None, False)
    t = M.build(t, p)
    im = []
    for i in range(3):
        buf = io.BytesIO()
        Image.fromarray(np.random.default_rng(i).integers(60, 200, (64, 64, 3), dtype="u1")).save(
            buf, format="PNG"
        )
        im.append(GS.ImageRecord(i, buf.getvalue(), "image/png", 64, 64, "RGB", ""))
    m = GS.MaterialSlot(
        0,
        "toy",
        "OPAQUE",
        0.5,
        True,
        np.ones(4, "f4"),
        0.7,
        0.8,
        np.zeros(3, "f4"),
        1.0,
        1.0,
        0.0,
        0.0,
        0,
        1,
        2,
        2,
        None,
        None,
        True,
    )
    return GS.SceneAsset(
        "toy",
        Path(),
        0,
        "",
        [{}],
        [0],
        [[t]],
        [GS.MeshInstance(0, 0, None, np.eye(4))],
        [m],
        im,
        [],
        [],
        [],
        0.0,
    )


def test(lib, device):
    torch.manual_seed(33)
    need(PAIR == ((0, 1), (0, 1), (2, 1), (2, 3), (4, 3), (4, 5)), "XR2 mapping")
    need(check_plan()["pairs"] == 11, "pair count")
    src = fixture()
    mo = M.library(lib)
    keys, mapping = slots(src)
    truth = Truth(inputs(src, keys), device)
    s = Shift(truth.dims, True, device)
    s.init(truth)
    with torch.no_grad():
        s.head["correction"].uniform_(-0.01, 0.01)
    meta, raw = full(src, mo)
    b = fresh(meta, raw, mo)
    raw.pop("oct")
    p = M.parts(b)[0]
    pairs = np.zeros((0, 2), "u4")
    op = G.Op(p, pairs, "pn")
    raw["flags"] = {"p0": pairs, "f0": op.flags}
    cage = Cage(b, raw["flags"], raw["base"], device)
    x, z, _ = cage()
    need(torch.isfinite(cage.targets(src)).all(), "teacher")
    need(np.allclose(z.detach().cpu().numpy(), op.points(op.V)[op.reindex], atol=3e-6), "PN discrepancy")
    raster = Raster(device, 128)
    for arm in "DEF":
        batch = Batch(cage, src, truth, mapping, raster, P["train_poses"], arm == "F")
        x, z, _ = cage()
        batch.refresh(x, z, 123)
        gen = torch.Generator(device=device).manual_seed(13)
        q, t, n = sample_truth(truth, 512, gen)
        queries, o, guard, cont = batch.build(x, z, 256, gen, arm == "D")
        qs = [q] + queries
        pred = s(*(torch.cat(v) for v in zip(*qs))).split([len(v[0]) for v in qs])
        photo, tail, aux, tm, ok = losses(pred[1:], o)
        vis = photo + tail + aux + tm + cont
        grads = probe(vis, s, cage)
        need(
            grads[0] > 0 and all((g > 0) == (arm != "D") for g in grads[1:]),
            "bad gradient path " + arm + str(grads),
        )
        need(np.isfinite(grads).all() and float(ok) > 0.8, "bad sample")
        total = (pred[0] - t).square().mean() + vis + guard
        grad = torch.autograd.grad(total, [s.grid, cage.delta])
        need(all(torch.isfinite(k).all() for k in grad), "nonfinite gradients")
    raster.close()
    raw["base"], raw["predictor"] = cage.export(raw["base"], mo)
    blocks = s.encode()
    need(len(diagnostic(s, truth, "blocks", device)) == 11, "lod probes")
    data = s.export(blocks)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "toy.n19"
        sizes = pack(path, meta, raw, src, mapping, truth.dims, "E", [data])
        need(sizes["heads_B"] == 1060, "paid fp16")
        info, payload, a, b, _ = decode(path, mo, device)
        rec = Shift.restore(truth.dims, payload["material"], device)
        with torch.no_grad():
            need(torch.max(torch.abs(s(*q) - rec(*q))).item() < 0.005, "head roundtrip")
        r = renderer(128, 128, device)
        for two in (False, True):
            if two:
                payload["second"] = payload["material"]
            opts, owned, groups = upload(r, a, info, payload)
            parity(r, groups, info, payload)
            posed = morph(GS.evaluate_posed_primitives(a, 0.0), GS.evaluate_posed_primitives(b, 0.0), 0.5)
            pic = R.frame(
                r,
                posed,
                opts,
                b.materials,
                (np.array([0, 0, 3], "f4"), np.zeros(3, "f4"), 45.0),
                "key_fill",
                "pbr",
            )
            need((pic[:, :, 3] > 0).sum() > 100, "shader blank")
            for x in owned:
                x.release()
        r.release()
        r.ctx.release()
        old = path.read_bytes()
        path.write_bytes(old[:-3])
        try:
            C.unpack(path)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted truncated stream")
    print("Synthetic contracts PASS", device, check_plan())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = p.parse_args()
    test(args.lib, args.device)
