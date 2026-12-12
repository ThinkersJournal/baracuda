#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Instantiate the kernel helper headers that no kernel includes (SA-29).

Compiles every .cu in crates/baracuda-kernels-sys/tests/helper_instantiation
with `nvcc -c` for sm_80 and sm_89. A file with a host `main` is also linked and
run (host code only, no GPU is touched). Needs nvcc; on Windows it loads the
MSVC environment with vswhere when cl.exe is not on PATH. Exit 0 only when every
header compiled.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CRATE = ROOT / "crates" / "baracuda-kernels-sys"
SOURCES = CRATE / "tests" / "helper_instantiation"
INCLUDE = CRATE / "kernels" / "include"
ARCHES = ("sm_80", "sm_89")


def msvc_env():
    env = dict(os.environ)
    if os.name != "nt" or shutil.which("cl"):
        return env
    vswhere = pathlib.Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    install = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    bat = pathlib.Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
    out = subprocess.run(
        f'call "{bat}" >nul && set', shell=True, check=True, capture_output=True, text=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line[1:])


def main():
    env = msvc_env()
    path = env.get("PATH") or env.get("Path")
    nvcc = shutil.which("nvcc", path=path)
    if nvcc is None and env.get("CUDA_PATH"):
        nvcc = shutil.which("nvcc", path=os.path.join(env["CUDA_PATH"], "bin"))
    if nvcc is None:
        print("nvcc not found", file=sys.stderr)
        return 1
    sources = sorted(SOURCES.glob("*.cu"))
    if not sources:
        print(f"no .cu files in {SOURCES}", file=sys.stderr)
        return 1
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        for src in sources:
            host_main = "int main()" in src.read_text(encoding="utf-8")
            for arch in ARCHES:
                out = pathlib.Path(tmp) / f"{src.stem}-{arch}{'.exe' if host_main else '.obj'}"
                cmd = [nvcc, f"-arch={arch}", "-std=c++17", "-I", str(INCLUDE), str(src), "-o", str(out)]
                if not host_main:
                    cmd.insert(1, "-c")
                ok = subprocess.run(cmd, env=env, cwd=tmp).returncode == 0
                if ok and host_main:
                    ok = subprocess.run([str(out)], env=env).returncode == 0
                print(f"{'ok  ' if ok else 'FAIL'} {src.name} {arch}", flush=True)
                if not ok:
                    failed.append(f"{src.name} {arch}")
    print(f"{len(sources) * len(ARCHES) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
