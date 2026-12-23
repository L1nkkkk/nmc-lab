"""Synthetic evidence integrity and offline publisher tests. Does not execute training or push."""

import unittest, tempfile, subprocess
from pathlib import Path
import protocol19 as p
import publish19 as pub
import run19 as queue


class TestProtocol(unittest.TestCase):
    def test_resume_and_publication(self):
        self.assertEqual(p.check_plan()["pairs"], 11)
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            item = r / "model.n19"
            item.write_bytes(b"abc")
            p.put(r / "done.receipt.json", queue.receipt(r, [item.name], "id", "done"))
            self.assertTrue(queue.sealed(r, "id", "done"))
            self.assertRaises(ValueError, queue.sealed, r, "other", "done")
            item.write_bytes(b"stale")
            self.assertRaises(ValueError, queue.sealed, r, "id", "done")
            p.put(r / "manifest.json", {"test": True})
            root = r / "repo"

            def run(*a):
                return subprocess.check_output(["git", "-C", str(root), *a]).decode().strip()

            root.mkdir()
            run("init", "-q")
            run("config", "user.name", "offline test")
            run("config", "user.email", "test@example.invalid")
            run("commit", "-q", "--allow-empty", "-m", "root")
            tip = run("rev-parse", "HEAD")
            old = pub.ROOT, queue.ROOT
            try:
                pub.ROOT = queue.ROOT = root
                c = pub.new_commit(r, "nsc19-results-test", [r / "manifest.json"], tip)
                self.assertEqual(run("rev-parse", "HEAD"), tip)
                self.assertEqual(run("status", "--porcelain"), "")
                self.assertEqual(
                    run("diff", "--name-only", tip, c), "docs/records/nsc19/nsc19-results-test/manifest.json"
                )
            finally:
                pub.ROOT, queue.ROOT = old

    def test_plan(self):
        self.assertEqual(len(p.plan()), 59)
        self.assertEqual(len(set(x["key"] for x in p.pilot_plan())), 10)
        self.assertEqual(set(x["asset"] for x in p.plan()), set(p.P["assets"]))
        self.assertEqual(p.config()["warm"] + p.config()["steps"] + p.config()["refit"], 2624)
        for item in p.plan():
            self.assertIn("ref", queue.deps(item))
            if item["arm"] == "H":
                self.assertEqual(queue.deps(item), ["ref"])
            if item["arm"] == "S":
                self.assertTrue("high" in queue.deps(item))
            self.assertFalse(set(queue.training_files(item)) & set(queue.audit_files(item)))


if __name__ == "__main__":
    unittest.main()
