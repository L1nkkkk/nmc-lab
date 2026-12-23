"""Check control isolation, encode/decode and recovery without a GPU."""

from common18 import *
from run18 import configure, make_plan
from jobs18 import exclusive, unit
from tempfile import TemporaryDirectory
from stencils18 import Op
import rate18, bank18


def checks():
    a = configure(["plan"])
    plan = make_plan(a)
    assert len(plan) == 285
    assert sum(j["op"] == "render" for j in plan) == 117
    assert sum(j["op"] == "cage" for j in plan) == 48
    for name in a.assets:
        for b in (2, 4):
            rows = [
                next(j for j in plan if j["id"] == name + "/" + k + "-ntc" + str(b))
                for k in ("B2", "B3", "B4")
            ]
            assert rows[0]["bank"] == rows[1]["bank"] != rows[2]["bank"]
            assert rows[0]["mesh"] != rows[1]["mesh"] == rows[2]["mesh"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        p = root / "a"

        def run():
            (p / "v.csv").write_bytes(b"ok")
            return dict(measurement=1)

        with exclusive(root):
            r = unit(root, p, "test", [], run)
            assert r == unit(root, p, "test", [], lambda: 1 / 0)
            (p / "v.csv").write_bytes(b"xx")
            r = unit(root, p, "test", [], run)
            assert (p / "v.csv").read_bytes() == b"ok"
            assert r != unit(root, p, "test", ["new parent"], lambda: {"value": 2})
    v = np.asarray([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]], "f4")
    f = np.array([[0, 1, 2], [0, 3, 1], [2, 1, 3], [0, 2, 3]], "u4")
    p = GS.PrimitiveMesh(0, 0, "unit", 0, v, f, None, np.zeros((4, 2), "f4"), None, None, None, None, False)
    for kind in ["flat", "loop", "pn"]:
        op = Op(p, np.empty((0, 2), "i4"), kind)
        assert np.allclose(op.points(op.V + 1), op.points(op.V) + 1)
        assert len(op.child.faces) == 16
    print("PASS plan, bank pairing, cache reuse, corrupt output, dependency change, affine invariance")


if __name__ == "__main__":
    checks()
