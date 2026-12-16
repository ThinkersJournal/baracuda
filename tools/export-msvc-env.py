#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Make the Visual Studio C++ environment (cl.exe, INCLUDE, LIB, the MSVC linker) visible to the later steps of a GitHub Actions job.

nvcc needs `cl.exe` on PATH and the INCLUDE / LIB of the toolset, not PATH alone. Writes every variable the toolset changed to
`$GITHUB_ENV` and prints what it found. Exit 1 when no toolset with cl.exe exists, or when INCLUDE or LIB is empty.
"""
import os
import shutil
import sys

from msvc_env import msvc_env


def main():
    before = dict(os.environ)
    env = msvc_env()
    keys = {k.upper(): k for k in env}
    for need in ("INCLUDE", "LIB"):
        if not env.get(keys.get(need, need)):
            sys.exit(f"export-msvc-env: {need} is empty after loading the toolset")
    path = env[keys["PATH"]]
    cl = shutil.which("cl", path=path)
    if cl is None:
        sys.exit("export-msvc-env: cl.exe is not on the toolset PATH")
    # The runner's bash steps put Git's `usr\\bin` first on PATH, where a coreutils `link.exe` shadows the MSVC linker: rustc, finding
    # `cl.exe` on PATH, then runs plain `link.exe` and every Rust link fails. Name the MSVC linker (the first one on the toolset's own
    # PATH) for the msvc target, so the order of PATH no longer decides it.
    link = shutil.which("link", path=path)
    if link is None or "MSVC" not in link.upper():
        sys.exit(f"export-msvc-env: the toolset's link.exe is not an MSVC linker: {link}")
    env["CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER"] = link
    changed = {k: v for k, v in env.items() if before.get(k) != v and "\n" not in v and not k.startswith("=")}
    target = os.environ.get("GITHUB_ENV")
    if target:
        with open(target, "a", encoding="utf-8") as f:
            for k, v in changed.items():
                f.write(f"{k}={v}\n")
    print(f"cl: {cl}")
    print(f"linker: {link}")
    print(f"INCLUDE entries: {len(env[keys['INCLUDE']].split(';'))}, LIB entries: {len(env[keys['LIB']].split(';'))}")
    print(f"exported {len(changed)} variables to {'GITHUB_ENV' if target else '(GITHUB_ENV unset: nothing written)'}")


if __name__ == "__main__":
    main()
