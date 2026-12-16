# SPDX-License-Identifier: MIT OR Apache-2.0
"""Find a usable Visual Studio C++ environment on Windows (shared by the CI helper scripts).

`vswhere -latest` skips an install it reports as incomplete (`isComplete: false`, as on the self-hosted runner) and then prints
nothing, so every instance is tried, newest last. Within an install, the default toolset can be the half-installed one of an
interrupted update (two `VC/Tools/MSVC/<version>` directories, only one with `bin/Hostx64/x64/cl.exe`), so a toolset whose
`cl.exe` is missing is skipped and the older ones are tried with `vcvars64.bat -vcvars_ver=<version>`.
"""
import os
import pathlib
import shutil
import subprocess


def _installs():
    vswhere = pathlib.Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    seen = []
    for query in (["-latest"], ["-all"]):
        found = subprocess.run(
            [str(vswhere), *query, "-products", "*", "-property", "installationPath"],
            check=True, capture_output=True, text=True,
        ).stdout.split("\n")
        for install in reversed([line.strip() for line in found if line.strip()]):
            if install not in seen:
                seen.append(install)
    return [pathlib.Path(i) for i in seen]


def _load(bat, version):
    arg = f" -vcvars_ver={version}" if version else ""
    out = subprocess.run(
        f'call "{bat}"{arg} >nul && set', shell=True, check=True, capture_output=True, text=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line[1:])


def _has_cl(env):
    path = next((v for k, v in env.items() if k.upper() == "PATH"), "")
    return shutil.which("cl", path=path) is not None


def msvc_env():
    """The environment of a shell with `cl.exe` on PATH (and INCLUDE, LIB set), or exit with the reason."""
    env = dict(os.environ)
    if os.name != "nt" or shutil.which("cl"):
        return env
    tried = []
    for install in _installs():
        bat = install / "VC/Auxiliary/Build/vcvars64.bat"
        if not bat.is_file():
            tried.append(f"{install}: no vcvars64.bat")
            continue
        tools = install / "VC/Tools/MSVC"
        versions = sorted((d.name for d in tools.iterdir() if d.is_dir()), reverse=True) if tools.is_dir() else []
        for version in [None, *versions]:
            loaded = _load(bat, version)
            if _has_cl(loaded):
                return loaded
            tried.append(f"{install} toolset {version or 'default'}: cl.exe not found")
    raise SystemExit("no Visual Studio C++ toolset with cl.exe (vswhere):\n  " + "\n  ".join(tried or ["no install found"]))
