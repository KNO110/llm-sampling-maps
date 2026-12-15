"""Build the pinned reference engine and install its adapter in the active Python environment."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "88405c1afe4557e6e90e078650d94d61a3a568aa"
UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"


def install(args):
    build = ROOT / "build" / "reference"
    src = args.source.resolve() if args.source else build / "llama.cpp"
    target = "cpu" if args.cuda is None else f"sm{args.cuda}"
    out = args.existing_build.resolve() if args.existing_build else build / target

    def execute(*args):
        command = list(map(str, args))
        print(
            "+",
            subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command),
            flush=True,
        )
        if not dry:
            subprocess.run(command, cwd=ROOT, check=True)

    def source_git(*args):
        return subprocess.check_output(["git", "-C", str(src), *args], text=True).strip()

    dry = not args.install
    if not dry and sys.prefix == sys.base_prefix and not os.getenv("CONDA_PREFIX"):
        raise ValueError("Activate a virtual environment before installing the adapter.")
    if not src.exists():
        if args.source:
            raise ValueError(f"No source checkout at {src}")
        if not dry:
            build.mkdir(parents=True, exist_ok=True)
        execute("git", "init", src)
        if os.name == "nt":
            # Some pinned upstream UI paths exceed MAX_PATH in a normal checkout.
            execute("git", "-C", src, "config", "--local", "core.longpaths", "true")
        execute("git", "-C", src, "fetch", "--depth=1", UPSTREAM, REVISION)
        execute("git", "-C", src, "checkout", "--detach", REVISION)
    if src.exists():
        if not (src / ".git").exists() or source_git("rev-parse", "HEAD") != REVISION:
            raise ValueError(f"Expected a llama.cpp checkout at {REVISION} in {src}")
        if source_git("status", "--porcelain", "--untracked-files=normal"):
            raise ValueError(
                "Use a clean reference source checkout. Keep CUDA experiments separate."
            )
    if args.existing_build:
        if not args.source or not (out / "CMakeCache.txt").is_file():
            raise ValueError("--existing-build needs --source and a compiled CMake build directory")
    else:
        flags = [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=ON",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_TOOLS=OFF",
            "-DLLAMA_BUILD_COMMON=OFF",
            "-DGGML_NATIVE=OFF",
            "-DGGML_BACKEND_DL=OFF",
        ]
        flags += (
            ["-DGGML_CUDA=OFF"]
            if not args.cuda
            else [
                "-DGGML_CUDA=ON",
                f"-DCMAKE_CUDA_ARCHITECTURES={args.cuda}",
                "-DGGML_CUDA_FA_ALL_QUANTS=ON",
            ]
        )
        execute("cmake", "-S", src, "-B", out, *flags)
        execute(
            "cmake",
            "--build",
            out,
            "--config",
            "Release",
            "--target",
            "llama",
            "--parallel",
            args.jobs,
        )
    lib = out / "bin"
    if (lib / "Release").is_dir():
        lib = lib / "Release"
    if not dry and not any(lib.glob("*llama*")):
        raise ValueError(f"No llama runtime in {lib}")
    if not args.headless:
        npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
        if not npm:
            raise ValueError("Install Node.js and npm for the viewer, or pass --headless.")
        execute(npm, "ci", "--prefix", "viewer")
        execute(npm, "run", "build", "--prefix", "viewer")
    # Keep a reference build independent of any previous laboratory configuration.
    execute(
        sys.executable,
        "-m",
        "pip",
        "install",
        "." + ("[gpu]" if args.cuda else ""),
        f"-Cbuild-dir={build / 'adapter' / target}",
        f"-Ccmake.define.LSM_LLAMA_SOURCE={src}",
        f"-Ccmake.define.LSM_LLAMA_BUILD={out}",
        "-Ccmake.define.LSM_CUDA_SHORTLIST=OFF",
        "-Ccmake.define.LSM_HYBRID_STREAMS=OFF",
        "-Ccmake.define.LSM_HYBRID_WIDE=OFF",
    )
    if not dry and args.managed:
        return
    if dry:
        print("\nPlan only. Add --install to build and install.")
    else:
        print("\nInstalled. Set the runtime directory in your terminal before GGUF runs.")
    if os.name == "nt":
        print("$env:LSM_LLAMA_LIB = '" + str(lib).replace("'", "''") + "'")
    else:
        print("export LSM_LLAMA_LIB=" + shlex.quote(str(lib)))
        print('export LD_LIBRARY_PATH="$LSM_LLAMA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"')
    print("lsm doctor")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--install", action="store_true", help="execute the printed plan (default is a dry run)"
    )
    parser.add_argument("--source", type=Path, help="reuse a clean checkout of the pinned commit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--cuda",
        type=int,
        metavar="SM",
        help="CUDA architecture, e.g. 89 for RTX 4090 (default CPU)",
    )
    group.add_argument(
        "--existing-build", type=Path, help="reuse the compiled shared libraries matching --source"
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="concurrent compilation jobs (default 4)"
    )
    parser.add_argument("--headless", action="store_true", help="skip rebuilding the viewer")
    args = parser.parse_args()
    if args.jobs < 1 or (args.cuda is not None and not 50 <= args.cuda <= 999):
        parser.error("Use a positive job count and a valid integer CUDA architecture.")
    try:
        install(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"Installation failed. {e}\n")


if __name__ == "__main__":
    main()
