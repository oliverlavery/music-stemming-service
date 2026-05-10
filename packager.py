#!/usr/bin/env python3
"""packager.py — Build a self-contained deployment archive for VMs / Docker agents."""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path


def build_wheel() -> Path:
    """Build the pip wheel for demucs-mlx-client."""
    pkg = Path(__file__).resolve().parent / "pip-package"
    out = Path(__file__).resolve().parent / "wheel-output"
    out.mkdir(exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(pkg), "--no-deps", "-w", str(out)],
        check=True,
        capture_output=True,
    )
    wheels = list(out.glob("*.whl"))
    if not wheels:
        raise RuntimeError("Wheel build produced no output")
    return wheels[-1]


def create_archive(
    wheel: Path,
    dest: Path,
    extra_files: list[tuple[str, bytes]] | None = None,
) -> Path:
    """Create a tarball with the wheel, README, install script, and optional extras."""
    extra_files = extra_files or []
    now = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = dest / f"demucs-mlx-deploy-{now}.tar.gz"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "deploy"
        tmp.mkdir()

        # Wheel
        shutil.copy(wheel, tmp / wheel.name)

        # Install script
        install_script = (
            "#!/bin/sh\n"
            "set -e\n"
            f"pip install --no-deps {wheel.name}\n"
            'echo "demucs-mlx-client installed. Run: demucs-mlx-remote --help"\n'
        )
        (tmp / "install.sh").write_text(install_script)
        (tmp / "install.sh").chmod(0o755)

        # Extra files
        for name, data in extra_files:
            (tmp / name).write_bytes(data)

        with tarfile.open(archive, "w:gz") as tf:
            tf.add(tmp, arcname=tmp.name)

    print(f"Archive created: {archive}")
    return archive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package the Demucs-MLX client for VM deployment")
    parser.add_argument("-o", "--output", default=str(Path.cwd() / "deploy"), help="Output directory")
    args = parser.parse_args(argv)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building wheel…")
    wheel = build_wheel()
    print(f"Wheel: {wheel}")

    now = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = out_dir / f"demucs-mlx-deploy-{now}.tar.gz"

    print(f"Creating archive: {archive}")
    create_archive(wheel, out_dir)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
