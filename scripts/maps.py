"""Install the local GGUF toolchain once, then run lsm in its isolated environment."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "build" / "maps-env"
TARGET = ENV / "runtime.txt"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def runtime(target):
    if target != "cpu" and not (
        target.startswith("sm") and target[2:].isdigit() and 50 <= int(target[2:]) <= 999
    ):
        raise ValueError("Invalid runtime setting. Run setup again.")
    lib = ROOT / "build" / "reference" / target / "bin"
    if (lib / "Release").is_dir():
        lib = lib / "Release"
    if not any(lib.glob("*llama*")):
        raise ValueError(f"No llama.cpp runtime in {lib}. Run setup again.")
    env = os.environ.copy()
    env["LSM_LLAMA_LIB"] = str(lib)
    key = (
        "PATH"
        if os.name == "nt"
        else "DYLD_LIBRARY_PATH"
        if sys.platform == "darwin"
        else "LD_LIBRARY_PATH"
    )
    env[key] = os.pathsep.join(filter(None, (str(lib), env.get(key))))
    return env


def run(target, args):
    return subprocess.call([str(PYTHON), "-I", "-m", "sampling_maps", *args], env=runtime(target))


def setup(args):
    p = argparse.ArgumentParser(
        prog="python scripts/maps.py setup",
        description="Build llama.cpp and the viewer in this checkout.",
        allow_abbrev=False,
    )
    p.add_argument("--cuda", type=int, metavar="SM", help="CUDA architecture, e.g. 89 on RTX 4090")
    p.add_argument("--model", type=Path, help="also create study.toml for a local GGUF")
    p.add_argument("--jobs", type=int, default=4, help="parallel build jobs")
    a = p.parse_args(args)
    if a.jobs < 1 or (a.cuda is not None and not 50 <= a.cuda <= 999):
        p.error("Supply positive --jobs and a valid CUDA architecture.")
    if a.model is not None:
        if not a.model.is_file() or a.model.suffix.lower() != ".gguf":
            p.error("Choose an existing GGUF file with --model.")
        if Path("study.toml").exists():
            p.error("study.toml exists. Omit --model to keep this configuration.")
    tools = ["cmake", "git", "node", "npm.cmd" if os.name == "nt" else "npm"]
    if a.cuda:
        tools.append("nvcc")
    missing = [tool for tool in tools if not shutil.which(tool)]
    if missing:
        p.error("Missing build tools on PATH: " + ", ".join(missing))
    target = f"sm{a.cuda}" if a.cuda else "cpu"
    if not PYTHON.is_file():
        venv.create(ENV, with_pip=True)
    command = [
        PYTHON,
        ROOT / "scripts/install_llama.py",
        "--install",
        "--managed",
        "--jobs",
        str(a.jobs),
    ]
    if a.cuda:
        command.extend(["--cuda", str(a.cuda)])
    subprocess.run(command, cwd=ROOT, check=True)
    TARGET.unlink(missing_ok=True)
    # Check the native module with the same library paths the launcher will use.
    subprocess.run(
        [
            PYTHON,
            "-I",
            "-c",
            (
                "import os\n"
                "if os.name == 'nt':\n"
                "    dlls = os.add_dll_directory(os.environ['LSM_LLAMA_LIB'])\n"
                "from sampling_maps import _llama\n"
                "print('llama.cpp', _llama.revision)"
            ),
        ],
        env=runtime(target),
        check=True,
    )
    if run(target, ["doctor", "--text"]):
        raise ValueError("The installed CLI did not pass its startup check.")
    TARGET.write_text(target, encoding="ascii")
    if a.model:
        subprocess.run(
            [
                PYTHON,
                "-I",
                "-m",
                "sampling_maps",
                "init",
                "study.toml",
                "--model",
                str(a.model.resolve()),
                "--gpu-layers",
                "99" if a.cuda else "0",
                "--json",
            ],
            env=runtime(target),
            stdout=subprocess.DEVNULL,
            check=True,
        )
        print("Created study.toml. Review the prompt and checker, then run")
        print("  python scripts/maps.py build study.toml --progress")
        print("  python scripts/maps.py view out/study.lsmap")
    else:
        print("Ready. Try python scripts/maps.py view")
    return 0


def main(args):
    if not args or (args == ["--help"] and not TARGET.is_file()):
        print(
            "python scripts/maps.py setup [--model FILE.gguf] [--cuda 89]\n"
            "python scripts/maps.py COMMAND [OPTIONS]\n"
            "After setup, use the same commands as lsm. No activation required."
        )
        return 0
    if args[0] == "setup":
        return setup(args[1:])
    if not TARGET.is_file() or not PYTHON.is_file():
        raise ValueError("Run python scripts/maps.py setup first. Use setup --help for options.")
    return run(TARGET.read_text(encoding="ascii").strip(), args)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Setup or launch failed: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
