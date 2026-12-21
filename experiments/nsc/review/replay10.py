"""Regenerate a fixed subset from inputs. Call in the reproduction directory."""

from learn import *
from rewrap import encode, restore
import csv, hashlib
from experiment import BASE

raw = Path("reference")
files = Path("files")
files.mkdir(exist_ok=True)
res = Path("res")
res.mkdir(exist_ok=True)


def report(name, rows):
    with (res / (name + ".csv")).open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def h(b):
    return hashlib.sha256(b).hexdigest()


def gz(b):
    return len(gzip.compress(b, 6, mtime=0))


def main():
    regen = []
    wraps = []
    with (raw / "rebuilt.csv").open() as csv_file:
        reference = {
            row["file"]: dict(
                size=int(row["original_B"]), gz=int(row["original_gz"]), sha=row["original_sha"]
            )
            for row in csv.DictReader(csv_file)
        }
    pairs = {r["file"]: r for r in csv.DictReader((raw / "rewrap.csv").open())}
    inputs = [
        dict(path=str(i), size=i.stat().st_size, sha256=h(i.read_bytes()))
        for i in sorted(Path("inputs").rglob("*"))
        if i.is_file()
    ]
    report("inputs", inputs)
    for n in BASE["assets"]:
        a = dataset(n)
        for r in BASE["rates"]:
            for tag in ["L", "D", "DS", "T", "Tx5x4", "Tx6x4"] + (
                ["Tx10x6"] if n == "rock" and r == 2 else []
            ):
                foot = tuple(map(int, tag.split("x")[1:])) if tag.startswith("Tx") else None
                for seed in BASE["seeds"] if tag in ["D", "DS"] else [17]:
                    name = f"{n}-{tag}-{r}-{seed}"
                    log = reference[name]
                    b = compress(a, sheet(n), "T" if foot else tag, r, seed, foot=foot)
                    (files / (name + ".s10")).write_bytes(b)
                    rd = dict(
                        file=name,
                        method=tag,
                        original_B=log["size"],
                        rebuilt_B=len(b),
                        original_gz=log["gz"],
                        rebuilt_gz=gz(b),
                        delta=gz(b) - log["gz"],
                        sha_match=h(b) == log["sha"],
                        original_sha=log["sha"],
                        rebuilt_sha=h(b),
                    )
                    regen.append(rd)
                    if tag == "L":
                        L = b
                    if tag not in ["D", "DS", "L"]:
                        continue
                    w = {k: v for k, v in parse(b)[2].items() if k.startswith("h")}
                    for zig in [0, 1]:
                        key = f"{name}-{zig}.rx.gz"
                        z = encode(L, w, zig)
                        orig = int(pairs[key]["weighted_gzip"])
                        assert restore(z) == L
                        wraps.append(
                            dict(
                                file=key,
                                asset=n,
                                rate=r,
                                seed=seed,
                                mode=tag,
                                zig=zig,
                                L_gzip=gz(L),
                                original_B=orig,
                                rebuilt_B=len(z),
                                delta=len(z) - orig,
                                exact=True,
                            )
                        )
            report("rebuilt", regen)
            report("rewrapped", wraps)
            print(
                n,
                r,
                "checked",
                len(regen),
                "matched",
                sum(x["sha_match"] for x in regen),
                "max bytes diff",
                max(abs(x["delta"]) for x in regen),
                flush=True,
            )


if __name__ == "__main__":
    main()
