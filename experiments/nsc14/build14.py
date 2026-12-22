"""Build only if the existing NSC 12/13 meshoptimizer library is unavailable."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from mesh14 import ROOT, library


def main():
    src = ROOT/"experiments"/"nsc"/"vendor"/"meshoptimizer"/"src"
    cpp = list(map(str, sorted(src.glob("*.cpp"))))
    out = ROOT/"runs"/"nsc14-local"/"build"
    out.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        lib = out/"meshoptimizer.dll"
        if not shutil.which("cl"):
            sys.exit("Run from x64 Native Tools Command Prompt for Visual Studio 2022 (MSVC C++).")
        cmd = ["cl", "/nologo", "/O2", "/DNDEBUG", "/EHsc", "/LD", "/std:c++17",
               "/DMESHOPTIMIZER_API=__declspec(dllexport)", *cpp, "/Fe:"+str(lib)]
    else:
        lib = out/"libmeshoptimizer.so"
        cmd = [os.environ.get("CXX", "c++"), "-O3", "-DNDEBUG", "-shared", "-fPIC",
               "-std=c++17", *cpp, "-o", str(lib)]
    if lib.exists():
        sys.exit("Existing library left untouched: "+str(lib))
    subprocess.run(cmd, cwd=out, check=True)
    getattr(library(lib).lib, "meshopt_simplifyWithAttributes")
    print(lib)


if __name__ == "__main__":
    main()
