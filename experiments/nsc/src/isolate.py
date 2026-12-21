"""Stage only public decoder modules, native libs and the exact streams in a new cwd."""

import tempfile, shutil, sys, subprocess, os, json
from pathlib import Path

root = Path.cwd()
names = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    for key in ["in", "out", "bin"]:
        (p / key).mkdir()
    for m in ["common", "format10", "cluster", "decode"]:
        shutil.copy2("src/" + m + ".py", p)
    for m in ["libmeshoptimizer", "raster"]:
        shutil.copy2("bin/" + m + ".so", p / "bin")
    for file in sorted(Path("streams").glob("*.s10")):
        if not names or any(file.match(pat) for pat in names):
            shutil.copy2(file, p / "in")
    assert not (p / "inputs").exists()
    # Isolated interpreter, no project root on sys.path. Deny reads of the
    # experiment working tree even if it lives outside the original cloud host.
    runner = """import os,sys,runpy
forbidden=os.path.realpath(sys.argv.pop())+os.sep
def audit(event,args):
 if event=='open' and args and isinstance(args[0],(str,bytes)):
  name=os.path.realpath(os.fsdecode(args[0]))
  if name.startswith(forbidden):
   raise PermissionError(name)
sys.addaudithook(audit)
sys.path.insert(0,os.getcwd())
runpy.run_path('decode.py',run_name='__main__')
"""
    cmd = [sys.executable, "-I", "-c", runner, str(root)]
    print("isolated", len(list((p / "in").glob("*"))), "streams", flush=True)
    proc = subprocess.Popen(cmd, cwd=p, text=True, stdout=subprocess.PIPE)
    for line in proc.stdout:
        row = json.loads(line)
        (root / "raw" / "logs").mkdir(exist_ok=True)
        (root / "raw" / "logs" / (row["name"] + ".json")).write_text(line)
        for f in (p / "out").glob(row["name"] + ".*"):
            shutil.move(f, root / "models" / f.name)
        for f in (p / "in").glob(row["name"] + ".p*"):
            shutil.move(f, root / "streams" / f.name)
        print(row["name"], row["size"], row["gz"], flush=True)
    assert proc.wait() == 0
