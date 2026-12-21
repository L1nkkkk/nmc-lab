"""Check the saved examples without training, renderer, glTFs or source data."""

from hybrid_decode import *
from rewrap import split
import csv, hashlib

checked = 0
for group in ["hybrid", "weld"]:
    rows = {r["name"]: r for r in csv.DictReader(open("res/" + group + ".csv"))}
    for p in sorted(Path(group).glob("*.s10")):
        b = p.read_bytes()
        assert hashlib.sha256(b).hexdigest() == rows[p.stem]["sha"]
        assert len(b) == int(rows[p.stem]["raw_B"])
        assert gzip.decompress(gzip.compress(b, 6, mtime=0)) == b
        if group == "weld":
            d = split(b)
            d[0].pop("weld")
            assert stream(d, parse(b)[0], 0) == (Path("hybrid") / p.name).read_bytes()
        v, f, m, e = unhybrid(b)
        assert np.isfinite(v).all() and f.max() < len(v) and m.shape == (128, 128, 8)
        checked += 1
print("Decoded and checked", checked, "streams")
assert checked == 167
