"""Build local kernels on demand. C++ and CUDA use the same frame equations."""

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import fcntl
import mujoco


def library(name):
    base = Path(__file__).resolve().parent / "native"
    src = base / (name + ".cu")
    mj = Path(mujoco.__file__).resolve().parent
    if not src.exists():
        src = src.with_suffix(".cc")
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            str(src),
            "-I" + str(mj / "include"),
            str(next(mj.glob("libmujoco.so.*"))),
            "-Wl,-rpath," + str(mj),
        ]
    elif os.environ.get("T1_KERNEL") == "cuda":
        cmd = ["nvcc", "-std=c++17", "-O3", "-shared", "-Xcompiler", "-fPIC", str(src)]
    else:
        cmd = ["g++", "-x", "c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(src)]
    path = base.parents[1] / ".cache/native"
    path.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(
        str(cmd).encode() + src.read_bytes() + (base / "motion.cc").read_bytes()
    ).hexdigest()[:16]
    out = path / (name + "-" + tag + ".so")
    with (path / "build.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if not out.exists():
            with tempfile.TemporaryDirectory(dir=path) as td:
                tmp = Path(td) / out.name
                subprocess.run(cmd + ["-o", str(tmp)], check=True)
                tmp.replace(out)
    return ctypes.CDLL(str(out))
