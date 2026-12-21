"""Exact equal length test. Spend all spare bits on signed predictive position refinement."""

from format10 import *
from repair import blocks


def run():
    import csv

    out = csv.writer(open("raw/balanced_inputs.csv", "w"))
    out.writerow(["file", "before", "extra_payload_B", "length", "radius"])
    for n in ["plate", "rock", "wall", "wave", "leather", "foil", "Corset", "BoomBox"]:
        v = dataset(n)[0]
        a = 1 if sheet(n) else 3
        for r in [0, 1, 2]:
            plans = []
            for alg in ["F", "FS", "U"]:
                for seed in [17] if alg == "U" else [17, 43]:
                    src = Path(f"streams/{n}-{alg}-{r}-{seed}.s10").read_bytes()
                    tag, p, d, _ = parse(src)
                    vv, fs = anchor(d, p)
                    y = infer(tag, d, vv, p)
                    delta = (v[:, 3 - a : 3] - (vv[:, 3 - a : 3] + y[:, :a])).ravel()
                    parts = blocks(src)
                    radius = float(np.sqrt(np.mean(delta**2)) * 1.25)
                    parts[-1].update(radius=np.asarray([radius], "f"), extra=b"")
                    plans.append(
                        (
                            tag,
                            seed,
                            parts,
                            delta,
                            radius,
                            len(stream(parts, tag, p)),
                            len(src),
                        )
                    )
            size = max(x[-2] for x in plans) + (len(v) * a + 1) // 2
            for tag, seed, parts, delta, radius, header, original in plans:
                total = (size - header) * 8
                bits0 = []
                step = radius
                while total > 0:
                    sign = delta[:total] >= 0
                    bits0.append(sign)
                    delta[: len(sign)] -= step * (2 * sign.astype("f") - 1)
                    step *= 0.5
                    total -= len(sign)
                extra = np.packbits(np.concatenate(bits0), bitorder="little")
                parts[-1]["extra"] = extra
                name = f"{n}-{tag}Z-{r}-{seed}"
                b = stream(parts, tag, p)
                assert len(b) == size
                Path("streams/" + name + ".s10").write_bytes(b)
                out.writerow([name, original, len(extra), len(b), radius])


if __name__ == "__main__":
    run()
