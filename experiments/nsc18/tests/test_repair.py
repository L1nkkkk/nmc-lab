"""No CLI, CUDA, or private assets required. Run from the repair source checkout."""

from pathlib import Path
import copy, sys, unittest, tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bank18, repair18, run18, jobs18
from common18 import HERE, sha, save
from types import SimpleNamespace
import hashlib


class PngTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def image(self, im, swizzle, **options):
        im.save(self.root / "t1.png", **options)
        return bank18.read_png(self.root, dict(id=1, w=2, h=1, swizzle=swizzle))

    def test_palette_and_transparency(self):
        im = Image.frombytes("P", (2, 1), b"\x01\x00")
        im.putpalette([91, 92, 93, 10, 20, 30])
        np.testing.assert_array_equal(
            self.image(im, "RGBA", transparency=bytes([160, 7]))[0], [[10, 20, 30, 7], [91, 92, 93, 160]]
        )
        np.testing.assert_array_equal(self.image(im, "RGB")[0], [[10, 20, 30, 255], [91, 92, 93, 255]])
        im.putpalette([91, 91, 91, 10, 10, 10])
        np.testing.assert_array_equal(
            self.image(im, "RG", transparency=bytes([160, 7]))[0], [[10, 7, 255, 255], [91, 160, 255, 255]]
        )
        np.testing.assert_array_equal(self.image(im, "R")[0], [[10, 10, 10, 255], [91, 91, 91, 255]])

    def test_original_and_optimized_modes(self):
        for mode, sw, pix, expected in [
            ("1", "R", 1, [255, 255, 255, 255]),
            ("L", "RGB", 17, [17, 17, 17, 255]),
            ("L", "RG", 77, [77, 255, 255, 255]),
            ("LA", "RG", (25, 190), [25, 190, 255, 255]),
            ("RGB", "RGB", (99, 4, 2), [99, 4, 2, 255]),
            ("RGBA", "RGBA", (99, 4, 2, 0), [99, 4, 2, 0]),
        ]:
            np.testing.assert_array_equal(self.image(Image.new(mode, (2, 1), pix), sw)[0, 0], expected)
        with self.assertRaises(ValueError):
            self.image(Image.new("RGB", (2, 1), (14, 66, 32)), "RG")
        with self.assertRaises(ValueError):
            self.image(Image.new("L", (3, 2), 1), "R")

    def test_probe_requires_correct_values(self):
        def generate(cli, folder, items, rate, steps):
            for m in items:
                ch = m["swizzle"]
                im = Image.new("P", (256, 256), 0)
                im.putpalette([55, 55, 55] if len(ch) < 3 else [55, 162, 215])
                alpha = wrong if ch == "RG" else 240 if ch == "RGBA" else 255
                im.save(folder / ("t%d.png" % m["id"]), transparency=bytes([alpha]))
            return folder, None, 0, 0

        with (
            patch.object(
                bank18,
                "call",
                lambda cli, args, out: out.write_text(
                    "loadManifest bitsPerPixel trainingSteps saveCompressed loadCompressed saveImages randomSeed"
                ),
            ),
            patch.object(bank18, "ntc", generate),
        ):
            wrong = 162
            bank18.test_cli(Path(__file__), self.root)
            self.assertEqual(len((self.root / "ntc_check.csv").read_text().splitlines()), 11)
            wrong = 55
            with self.assertRaisesRegex(ValueError, "channel values"):
                bank18.test_cli(Path(__file__), self.root)


class ReuseTests(unittest.TestCase):
    def test_published_plan_and_environment(self):
        plan = run18.make_plan(run18.configure(["plan"]))
        old, done = repair18.pinned(plan)
        self.assertEqual(len(done), 210)
        remaining = [j for j in plan if j["id"] not in done]
        self.assertEqual(
            [sum(j["op"] == k for j in remaining) for k in ("ntc", "bank", "render")], [1, 20, 54]
        )
        new = copy.deepcopy(old["env"])
        files = new["files"] = {}
        for folder in sorted(HERE.parent.glob("nsc1[2-8]")):
            for p in sorted(folder.glob("*")):
                if p.suffix in (".py", ".cpp") or p.name == "profile.json":
                    files[folder.name + "/" + p.name] = hashlib.sha256(
                        p.read_bytes().replace(b"\r\n", b"\n")
                    ).hexdigest()
        new["code_sha"] = jobs18.digest(files)
        repair18.compatible(old, new)
        with self.assertRaises(ValueError):
            repair18.compatible(old, dict(new, cli="changed"))
        files["nsc18/geo18.py"] = "changed"
        new["code_sha"] = jobs18.digest(files)
        with self.assertRaises(ValueError):
            repair18.compatible(old, new)
        with self.assertRaises(ValueError):
            repair18.pinned(plan[1:])

    def test_two_roots_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "prior"
            out = Path(d) / "new"
            path = src / "base"

            def make():
                save(path / "data.json", dict(x=42))
                return dict(x=42)

            jobs18.unit(src, path, "key1", [], make)
            plan = [dict(id="base", deps=[], op="geometry"), dict(id="other", deps=["base"], op="geometry")]
            prev = repair18.Prior(src, "key1", {"base": sha(path / "done.json")})
            repair18.validate_prior(prev, plan)
            jobs18.unit(out, out / "other", "key2", [prev.hashes["base"]], lambda: dict(other=1))
            a = SimpleNamespace(out=out, prior=prev, smoke=True)
            save(out / "gate.json", dict(status="CPU_SMOKE"))
            save(out / "progress.json", dict(jobs={"base": "DONE", "other": "DONE"}))
            self.assertEqual(jobs18.verify(a, plan, {}, "key2"), 2)
            self.assertFalse((out / "base").exists())
            save(path / "data.json", dict(x=45))
            with self.assertRaises(ValueError):
                jobs18.verify(a, plan, {}, "key2")
            with self.assertRaises(ValueError):
                repair18.validate_prior(prev, plan)


if __name__ == "__main__":
    unittest.main(verbosity=2)
