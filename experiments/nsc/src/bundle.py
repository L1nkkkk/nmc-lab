"""F shared library: actual four-asset stream, check byte-exact unpack."""

from format10 import *


def names(r, s):
    return [f"plate-F-{r}-{s}"] + [
        f"{n}-FW-{r}-{s}" for n in ["wall", "leather", "wave"]
    ]


def encode(streams):
    common = None
    members = []
    for b in streams:
        d, end = read(b, 8)
        a = {k: v for k, v in d.items() if k.startswith(("book", "h"))}
        if common is None:
            common = pack(a)
        assert pack(a) == common and list(d)[-6:] == [
            "book0",
            "idx0",
            "h0",
            "h1",
            "h2",
            "h3",
        ]
        members.append(
            b[:8] + pack({k: v for k, v in d.items() if k not in a}) + b[end:]
        )
    return b"F10x" + common + pack({str(i): b for i, b in enumerate(members)})


def extract(b):
    assert b[:4] == b"F10x"
    c, i = read(b, 4)
    x, i = read(b, i)
    assert len(b) == i
    for a in x.values():
        b = a.tobytes()
        d, j = read(b, 8)
        z = d.pop("idx0")
        yield b[:8] + pack({**d, "book0": c["book0"], "idx0": z, **c}) + b[j:]


def run():
    import csv

    out = csv.writer(open("raw/library.csv", "w"))
    out.writerow(
        "rate seed shared_B first_B four_raw bundle_raw four_gz bundle_gz".split()
    )
    for r in range(3):
        for s in [17, 43]:
            items = [Path("streams/" + f + ".s10").read_bytes() for f in names(r, s)]
            b = encode(items)
            dest = Path(f"streams/library-{r}-{s}.s10x")
            dest.write_bytes(b)
            assert list(extract(dest.read_bytes())) == items
            gz = lambda a: len(gzip.compress(a, 6, mtime=0))
            out.writerow(
                [
                    r,
                    s,
                    read(b, 4)[1] - 4,
                    len(items[0]),
                    sum(map(len, items)),
                    len(b),
                    sum(map(gz, items)),
                    gz(b),
                ]
            )


if __name__ == "__main__":
    run()
