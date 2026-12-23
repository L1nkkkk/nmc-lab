"""Exercise the real student, separate gradient paths and a split/resume run on an existing stage."""

import sys, tempfile, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asset17 import M, S, TRAIN, count, decode, image_samples, np, read, require, split_check, torch
from learn17 import Bank, Batch, Engine, Model, contract, evaluate
from pipeline17 import validated
from run17 import exclusive
import csv


def check(root, lib, dev):
    split_check()
    require(abs(0.125 - 0.137) < 0.03 and 0.125 not in TRAIN and 0.75 not in TRAIN, "time window")
    torch.set_num_threads(1)
    stage = root / "stage"
    which = read(stage / "selected.json")["tag"]
    folder = stage / which
    ini = read(root / "environment.json")
    cfg = ini["cfg"]
    require(S.sha(lib) == ini["lib"], "library drift")
    mo = M.library(lib)
    validated(folder / "prepared.json", root)
    scene, _, _ = decode(folder / "surface.n17", mo)
    require(
        count(scene)
        <= int(
            sum(int(r["source"]) for r in csv.DictReader((folder / "parts.csv").read_text().splitlines()))
            * 0.25
        ),
        "bad budget",
    )
    with np.load(folder / "samples.npz", allow_pickle=False) as z:
        data = dict(z)
    b = Bank(scene, data, dev)
    contract(b, cfg)
    e = Model(b, "E1", cfg, 17)
    u = Model(b, "E1uv", cfg, 17)
    s = Batch(b, 2048)
    s.sample(torch.Generator(device=dev).manual_seed(44))
    a = evaluate(e, s)
    c = evaluate(u, s)
    require(torch.allclose(a, c, rtol=0.001, atol=1e-6), "UV probe changed forward")
    ga = torch.autograd.grad(a[2], e.delta)[0]
    gc = torch.autograd.grad(c[2], u.delta)[0]
    require(torch.isfinite(gc).all() and (ga - gc).norm() > 1e-10, "UV path inactive")
    blob = root / "smoke/E1_17"
    teacher, _, _ = decode(blob / "surface.n17", mo)
    b.set_teacher(teacher, image_samples(blob / "optimized.textures", data)[0])
    graph = dev == "cuda" and cfg["graphs"]
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        temp = Path(scratch)
        broken = temp / "wrong.n17"
        p = bytearray((folder / "surface.n17").read_bytes())
        p[-1] ^= 1
        broken.write_bytes(p)
        try:
            decode(broken, mo)
        except ValueError:
            pass
        else:
            raise AssertionError("damaged stream decoded")
        token = ["resume", which, 17]
        for mode in ["V1", "KD2", "KD3"]:
            seq = Engine(b, mode, cfg, 17, 2048, graph)
            for _ in range(3):
                seq.go()
            ck = temp / "mid.pt"
            seq.snapshot(ck, 3, 0.25, token, [])
            for _ in range(4):
                seq.go()
            other = Engine(b, mode, cfg, 17, 2048, graph)
            try:
                other.resume(ck, token + ["mutated"])
            except ValueError:
                pass
            else:
                raise AssertionError("foreign checkpoint accepted")
            require(other.resume(ck, token) == (3, 0.25, []), "wrong step")
            for _ in range(4):
                other.go()
            require(torch.equal(seq.rng.get_state(), other.rng.get_state()), "sampler state")
            peak = max(
                float((x - y).detach().abs().max())
                for x, y in zip(seq.model.parameters(), other.model.parameters())
            )
            require(peak <= (0 if dev == "cpu" else 5e-4), "resume mismatch " + str(peak))
            print(mode, "3+4 versus 7 steps, max parameter difference", peak)
        with exclusive(temp):
            try:
                with exclusive(temp):
                    raise AssertionError("parallel writer allowed")
            except OSError:
                pass
    print("PASS gradient isolation, UV derivative, integrity, replay and writer lock")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--lib", required=True, type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    check(args.out, args.lib, args.device)
